"""Fuse BM25 and BGE dense rankings with reciprocal-rank fusion."""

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

from src.bm25 import BM25Config, BM25Index  # noqa: E402
from src.local_embedder import LocalBGE  # noqa: E402
from src.rrf import reciprocal_rank_fusion  # noqa: E402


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
        default=PROJECT_ROOT / "config" / "hybrid_rrf.yaml",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=PROJECT_ROOT / "eval" / "questions.mapped.jsonl",
    )
    parser.add_argument(
        "--dense-config",
        type=Path,
        default=PROJECT_ROOT / "config" / "dense.yaml",
    )
    parser.add_argument(
        "--bm25-config",
        type=Path,
        default=PROJECT_ROOT / "config" / "bm25.yaml",
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "processed"
        / "bge_small_zh_v1_5_embeddings.npy",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=PROJECT_ROOT / "reports" / "hybrid_rrf_results.jsonl",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=PROJECT_ROOT / "reports" / "hybrid_rrf_summary.json",
    )
    args = parser.parse_args()

    with args.config.resolve().open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    with args.dense_config.resolve().open("r", encoding="utf-8") as handle:
        dense_config = yaml.safe_load(handle) or {}
    with args.bm25_config.resolve().open("r", encoding="utf-8") as handle:
        bm25_config = yaml.safe_load(handle) or {}

    chunks = read_jsonl(PROJECT_ROOT / "data" / "processed" / "chunks.jsonl")
    questions = read_jsonl(args.questions.resolve())
    document_embeddings = np.load(args.embeddings.resolve())
    if document_embeddings.shape[0] != len(chunks):
        raise ValueError(
            "embedding row count does not match the processed chunk count"
        )

    rrf_k = int(config["rrf_k"])
    component_top_k = int(config["component_top_k"])
    max_k = int(config["max_k"])
    metric_ks = [int(value) for value in config["metrics_k"]]
    weights = {key: float(value) for key, value in config["weights"].items()}

    bm25_index = BM25Index(
        (chunk["search_text"] for chunk in chunks),
        BM25Config(
            k1=float(bm25_config["k1"]),
            b=float(bm25_config["b"]),
        ),
    )

    load_started = time.perf_counter()
    embedder = LocalBGE(
        PROJECT_ROOT / dense_config["model_path"],
        device=str(dense_config.get("device", "cpu")),
        max_length=int(dense_config.get("max_length", 512)),
        batch_size=int(dense_config.get("batch_size", 16)),
    )
    model_load_seconds = time.perf_counter() - load_started
    instruction = str(dense_config["query_instruction"])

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
        bm25_raw = bm25_index.search(
            question["question"],
            top_k=component_top_k,
        )
        query_vector = embedder.encode(
            [instruction + question["question"]]
        )[0]
        dense_scores = document_embeddings @ query_vector
        dense_order = np.argsort(-dense_scores, kind="stable")[:component_top_k]
        query_latencies_ms.append(
            (time.perf_counter() - query_started) * 1000.0
        )

        bm25_ids = [chunks[index]["chunk_id"] for index, _ in bm25_raw]
        bm25_scores = {
            chunks[index]["chunk_id"]: float(score)
            for index, score in bm25_raw
        }
        dense_ids = [chunks[int(index)]["chunk_id"] for index in dense_order]
        dense_scores_by_id = {
            chunks[int(index)]["chunk_id"]: float(dense_scores[int(index)])
            for index in dense_order
        }
        fused = reciprocal_rank_fusion(
            {"bm25": bm25_ids, "dense": dense_ids},
            k=rrf_k,
            weights=weights,
        )[:max_k]

        chunk_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
        retrieved: list[dict[str, Any]] = []
        for rank, item in enumerate(fused, start=1):
            chunk = chunk_by_id[item.item_id]
            retrieved.append(
                {
                    "rank": rank,
                    "score": round(item.score, 8),
                    "chunk_id": item.item_id,
                    "section_id": chunk["section_id"],
                    "doc_id": chunk["doc_id"],
                    "heading_path": " > ".join(chunk["heading_path"]),
                    "text_excerpt": excerpt(chunk["text"]),
                    "component_ranks": item.component_ranks,
                    "bm25_score": bm25_scores.get(item.item_id),
                    "dense_score": dense_scores_by_id.get(item.item_id),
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
        "baseline": "hybrid_rrf",
        "version": config["version"],
        "fusion": {
            "method": config["fusion"],
            "rrf_k": rrf_k,
            "component_top_k": component_top_k,
            "weights": weights,
        },
        "corpus_chunks": len(chunks),
        "embedding_dimension": int(document_embeddings.shape[1]),
        "questions_total": len(questions),
        "questions_evaluated": sum(1 for result in results if result["evaluated"]),
        "timing": {
            "model_load_seconds": round(model_load_seconds, 3),
            "query_retrieval_p50_ms": round(
                statistics.median(query_latencies_ms),
                3,
            ),
            "query_retrieval_p95_ms": round(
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

