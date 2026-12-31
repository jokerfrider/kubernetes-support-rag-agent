"""Run local BGE dense retrieval against the same chunks and pilot questions."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.local_embedder import LocalBGE  # noqa: E402


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def recall_at(
    retrieved_ids: list[str],
    gold_ids: set[str],
    k: int,
) -> float:
    if not gold_ids:
        return 0.0
    return len(set(retrieved_ids[:k]) & gold_ids) / len(gold_ids)


def reciprocal_rank(retrieved_ids: list[str], gold_ids: set[str]) -> float:
    for rank, item in enumerate(retrieved_ids, start=1):
        if item in gold_ids:
            return 1.0 / rank
    return 0.0


def excerpt(text: str, limit: int = 420) -> str:
    return " ".join(text.split())[:limit]


def percentile(values: list[float], percent: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(values, percent, method="higher"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "dense.yaml",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=PROJECT_ROOT / "eval" / "questions.mapped.jsonl",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=PROJECT_ROOT / "reports" / "dense_results.jsonl",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=PROJECT_ROOT / "reports" / "dense_summary.json",
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "processed"
        / "bge_small_zh_v1_5_embeddings.npy",
    )
    args = parser.parse_args()

    config_path = args.config.resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    chunks = read_jsonl(PROJECT_ROOT / "data" / "processed" / "chunks.jsonl")
    questions = read_jsonl(args.questions.resolve())
    max_k = int(config["max_k"])
    metric_ks = [int(value) for value in config["metrics_k"]]
    instruction = str(config["query_instruction"])

    started = time.perf_counter()
    embedder = LocalBGE(
        PROJECT_ROOT / config["model_path"],
        device=str(config.get("device", "cpu")),
        max_length=int(config.get("max_length", 512)),
        batch_size=int(config.get("batch_size", 16)),
    )
    model_load_seconds = time.perf_counter() - started

    started = time.perf_counter()
    document_embeddings = embedder.encode(
        chunk["search_text"] for chunk in chunks
    )
    corpus_embedding_seconds = time.perf_counter() - started
    embeddings_path = args.embeddings.resolve()
    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_path, document_embeddings)

    results: list[dict[str, Any]] = []
    per_k: dict[int, list[dict[str, float]]] = defaultdict(list)
    query_latencies_ms: list[float] = []

    for question in questions:
        gold_section_ids = set(question.get("gold_section_ids", []))
        gold_chunk_ids = set(question.get("gold_chunk_ids", []))
        if not gold_section_ids:
            results.append(
                {
                    "question_id": question["id"],
                    "question": question["question"],
                    "evaluated": False,
                    "reason": "no gold section evidence",
                    "retrieved": [],
                }
            )
            continue

        query_started = time.perf_counter()
        query_vector = embedder.encode([instruction + question["question"]])[0]
        scores = document_embeddings @ query_vector
        order = np.argsort(-scores, kind="stable")[:max_k]
        query_latencies_ms.append(
            (time.perf_counter() - query_started) * 1000.0
        )

        retrieved: list[dict[str, Any]] = []
        for rank, document_index in enumerate(order, start=1):
            index = int(document_index)
            chunk = chunks[index]
            retrieved.append(
                {
                    "rank": rank,
                    "score": round(float(scores[index]), 8),
                    "chunk_id": chunk["chunk_id"],
                    "section_id": chunk["section_id"],
                    "doc_id": chunk["doc_id"],
                    "heading_path": " > ".join(chunk["heading_path"]),
                    "text_excerpt": excerpt(chunk["text"]),
                }
            )

        retrieved_section_ids = [item["section_id"] for item in retrieved]
        retrieved_chunk_ids = [item["chunk_id"] for item in retrieved]
        question_metrics: dict[str, float] = {}

        for k in metric_ks:
            section_recall = recall_at(retrieved_section_ids, gold_section_ids, k)
            chunk_recall = recall_at(retrieved_chunk_ids, gold_chunk_ids, k)
            section_hit = float(
                bool(set(retrieved_section_ids[:k]) & gold_section_ids)
            )
            question_metrics[f"section_recall@{k}"] = section_recall
            question_metrics[f"section_hit@{k}"] = section_hit
            question_metrics[f"chunk_recall@{k}"] = chunk_recall
            per_k[k].append(
                {
                    "section_recall": section_recall,
                    "section_hit": section_hit,
                    "chunk_recall": chunk_recall,
                }
            )

        question_metrics["section_mrr"] = reciprocal_rank(
            retrieved_section_ids,
            gold_section_ids,
        )
        question_metrics["chunk_mrr"] = reciprocal_rank(
            retrieved_chunk_ids,
            gold_chunk_ids,
        )
        gold_heading_paths = sorted(
            {
                " > ".join(evidence.get("heading_path", []))
                if evidence.get("heading_path")
                else evidence["heading"]
                for evidence in question["gold_evidence"]
            }
        )
        results.append(
            {
                "question_id": question["id"],
                "question": question["question"],
                "category": question["category"],
                "evaluated": True,
                "gold_section_ids": sorted(gold_section_ids),
                "gold_chunk_ids": sorted(gold_chunk_ids),
                "gold_heading_paths": " | ".join(gold_heading_paths),
                "metrics": question_metrics,
                "query_latency_ms": round(query_latencies_ms[-1], 3),
                "retrieved": retrieved,
            }
        )

    summary: dict[str, Any] = {
        "baseline": "dense",
        "version": config["version"],
        "model": {
            "model_id": config["model_id"],
            "license": config["model_license"],
            "pooling": config["pooling"],
            "normalization": config["normalization"],
            "query_instruction": instruction,
        },
        "parameters": {
            "max_length": int(config["max_length"]),
            "batch_size": int(config["batch_size"]),
            "device": config.get("device", "cpu"),
            "max_k": max_k,
            "include_history": bool(config.get("include_history", False)),
        },
        "corpus_chunks": len(chunks),
        "embedding_dimension": int(document_embeddings.shape[1]),
        "questions_total": len(questions),
        "questions_evaluated": sum(1 for result in results if result["evaluated"]),
        "timing": {
            "model_load_seconds": round(model_load_seconds, 3),
            "corpus_embedding_seconds": round(corpus_embedding_seconds, 3),
            "query_embedding_p50_ms": round(
                statistics.median(query_latencies_ms),
                3,
            ),
            "query_embedding_p95_ms": round(
                percentile(query_latencies_ms, 95),
                3,
            ),
        },
        "metrics": {},
    }

    for k in metric_ks:
        values = per_k[k]
        summary["metrics"][f"@{k}"] = {
            "section_recall_macro": round(
                statistics.mean(item["section_recall"] for item in values),
                6,
            ),
            "section_hit_rate": round(
                statistics.mean(item["section_hit"] for item in values),
                6,
            ),
            "chunk_recall_macro": round(
                statistics.mean(item["chunk_recall"] for item in values),
                6,
            ),
        }

    evaluated = [result for result in results if result["evaluated"]]
    summary["metrics"]["ranking"] = {
        "section_mrr": round(
            statistics.mean(
                result["metrics"]["section_mrr"] for result in evaluated
            ),
            6,
        ),
        "chunk_mrr": round(
            statistics.mean(
                result["metrics"]["chunk_mrr"] for result in evaluated
            ),
            6,
        ),
    }

    results_path = args.results.resolve()
    summary_path = args.summary.resolve()
    write_jsonl(results_path, results)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"results={results_path}")
    print(f"embeddings={embeddings_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
