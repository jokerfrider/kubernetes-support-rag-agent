"""Compare deterministic context prefixes for BM25 on the v2 development split."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Callable

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bm25 import BM25Config, BM25Index  # noqa: E402
from src.retrieval_metrics import evaluate_retrieval  # noqa: E402
from src.retrieval_postprocess import deduplicate_sections  # noqa: E402


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def excerpt(text: str, limit: int = 420) -> str:
    return " ".join(text.split())[:limit]


def index_text(chunk: dict[str, Any], mode: str) -> str:
    body = chunk["text"]
    if mode == "body_only":
        return body

    heading_path = " > ".join(chunk["heading_path"])
    if mode == "section_path_body":
        return f"{heading_path}\n\n{body}"
    if mode == "title_section_path_body":
        return f"{chunk['document_title']}\n{heading_path}\n\n{body}"
    raise ValueError(f"unknown mode: {mode}")


def percentile(values: list[float], percent: float) -> float:
    return float(np.percentile(values, percent, method="higher"))


def paired_bootstrap(
    baseline: list[dict[str, Any]],
    method: list[dict[str, Any]],
    metric: str,
    *,
    iterations: int = 10_000,
    seed: int = 20261230,
) -> dict[str, Any]:
    baseline_by_id = {row["question_id"]: row for row in baseline}
    deltas = np.array(
        [
            row["metrics"][metric]
            - baseline_by_id[row["question_id"]]["metrics"][metric]
            for row in method
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0,
        len(deltas),
        size=(iterations, len(deltas)),
    )
    samples = deltas[indices].mean(axis=1)
    lower, upper = np.percentile(samples, [2.5, 97.5])
    return {
        "mean_delta": round(float(deltas.mean()), 6),
        "interval_95": [round(float(lower), 6), round(float(upper), 6)],
        "improved": int(np.sum(deltas > 0)),
        "regressed": int(np.sum(deltas < 0)),
        "unchanged": int(np.sum(deltas == 0)),
    }


def run_mode(
    mode: str,
    chunks: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    *,
    candidate_top_k: int,
    output_top_k: int,
    k1: float,
    b: float,
    metric_ks: tuple[int, ...],
) -> dict[str, Any]:
    index = BM25Index(
        (index_text(chunk, mode) for chunk in chunks),
        BM25Config(k1=k1, b=b),
    )
    rows: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    for question in questions:
        has_evidence = bool(
            question.get("gold_evidence")
            or question.get("gold_section_ids")
            or question.get("gold_chunk_ids")
        )
        if not has_evidence:
            rows.append(
                {
                    "question_id": question["id"],
                    "question": question["question"],
                    "category": question["category"],
                    "evaluated": False,
                    "retrieved": [],
                }
            )
            continue

        started = time.perf_counter()
        candidates = index.search(
            question["question"],
            top_k=candidate_top_k,
        )
        deduplicated = deduplicate_sections(candidates, chunks)[:output_top_k]
        latency_ms = (time.perf_counter() - started) * 1000.0
        latencies_ms.append(latency_ms)

        retrieved: list[dict[str, Any]] = []
        for rank, candidate in enumerate(deduplicated, start=1):
            chunk = chunks[candidate.document_index]
            retrieved.append(
                {
                    "rank": rank,
                    "score": round(candidate.score, 8),
                    "original_rank": candidate.original_rank,
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "section_id": chunk["section_id"],
                    "heading_path": " > ".join(chunk["heading_path"]),
                    "text_excerpt": excerpt(chunk["text"]),
                }
            )
        rows.append(
            {
                "question_id": question["id"],
                "question": question["question"],
                "category": question["category"],
                "evaluated": True,
                "query_latency_ms": round(latency_ms, 3),
                "retrieved": retrieved,
            }
        )

    evaluation = evaluate_retrieval(rows, questions, metric_ks=metric_ks)
    return {
        "mode": mode,
        "questions_evaluated": evaluation["summary"]["questions_evaluated"],
        "timing": {
            "query_p50_ms": round(statistics.median(latencies_ms), 3),
            "query_p95_ms": round(percentile(latencies_ms, 95), 3),
        },
        "metrics": evaluation["summary"]["metrics"],
        "per_question": evaluation["per_question"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT
        / "config"
        / "bm25_context_prefix_ablation.yaml",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=PROJECT_ROOT / "eval" / "questions_v2_reviewed.jsonl",
    )
    parser.add_argument(
        "--chunks",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "chunks_v2.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "reports"
        / "bm25_v2_development_context_prefix_ablation.json",
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8"))
    chunks = read_jsonl(args.chunks.resolve())
    questions = [
        question
        for question in read_jsonl(args.questions.resolve())
        if question.get("split") == "development"
    ]
    metric_ks = tuple(int(value) for value in config["metric_ks"])
    results: dict[str, Any] = {}
    for mode in config["modes"]:
        results[mode] = run_mode(
            mode,
            chunks,
            questions,
            candidate_top_k=int(config["candidate_top_k"]),
            output_top_k=int(config["output_top_k"]),
            k1=float(config["bm25_k1"]),
            b=float(config["bm25_b"]),
            metric_ks=metric_ks,
        )

    baseline = results["section_path_body"]
    comparison: dict[str, Any] = {}
    for mode, result in results.items():
        comparison[mode] = {
            "hit@5_delta_vs_current": round(
                result["metrics"]["@5"]["section_hit_rate"]
                - baseline["metrics"]["@5"]["section_hit_rate"],
                6,
            ),
            "recall@5_delta_vs_current": round(
                result["metrics"]["@5"]["section_recall_macro"]
                - baseline["metrics"]["@5"]["section_recall_macro"],
                6,
            ),
            "mrr_delta_vs_current": round(
                result["metrics"]["ranking"]["section_mrr"]
                - baseline["metrics"]["ranking"]["section_mrr"],
                6,
            ),
            "paired_bootstrap": {
                "hit@5": paired_bootstrap(
                    baseline["per_question"],
                    result["per_question"],
                    "section_hit@5",
                ),
                "recall@5": paired_bootstrap(
                    baseline["per_question"],
                    result["per_question"],
                    "section_recall@5",
                ),
                "mrr": paired_bootstrap(
                    baseline["per_question"],
                    result["per_question"],
                    "section_mrr",
                ),
            },
        }

    report = {
        "experiment_id": "contextual-prefix-ablation-v2-development",
        "created_at": "2026-12-30",
        "source_inspiration": "ai-agent-book chapter3/contextual-retrieval and skills/rag-pipeline",
        "evaluation": {
            "dataset": "enterprise-support-v2-independent",
            "version": "2.1.0-reviewed-ai",
            "split": "development",
            "locked_set_run": False,
        },
        "parameters": {
            "candidate_top_k": config["candidate_top_k"],
            "output_top_k": config["output_top_k"],
            "bm25_k1": config["bm25_k1"],
            "bm25_b": config["bm25_b"],
            "deduplication": "(doc_id, section_id)",
        },
        "results": results,
        "comparison_vs_current_section_path_body": comparison,
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(comparison, ensure_ascii=False, indent=2))
    print(f"output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
