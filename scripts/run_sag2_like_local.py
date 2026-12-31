"""Evaluate an offline SAG2-like lexical expansion approximation on v2 development."""

from __future__ import annotations

import argparse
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
from src.retrieval_metrics import evaluate_retrieval  # noqa: E402
from src.sag2_like import sag2_like_search  # noqa: E402


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def percentile(values: list[float], percent: float) -> float:
    return float(np.percentile(values, percent, method="higher"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "sag2_like_local.yaml",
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
        default=PROJECT_ROOT / "reports" / "sag2_like_v2_development.json",
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8"))
    chunks = read_jsonl(args.chunks.resolve())
    questions = [
        question
        for question in read_jsonl(args.questions.resolve())
        if question.get("split") == "development"
    ]
    index = BM25Index(
        (chunk["search_text"] for chunk in chunks),
        BM25Config(k1=1.5, b=0.75),
    )
    metric_ks = tuple(int(value) for value in config["metric_ks"])
    variants: dict[str, Any] = {}

    for max_hops in config["max_hops_variants"]:
        rows: list[dict[str, Any]] = []
        latencies: list[float] = []
        traces: list[dict[str, Any]] = []
        for question in questions:
            has_evidence = bool(question.get("gold_evidence"))
            if not has_evidence:
                rows.append(
                    {
                        "question_id": question["id"],
                        "category": question["category"],
                        "evaluated": False,
                        "retrieved": [],
                    }
                )
                continue
            started = time.perf_counter()
            result = sag2_like_search(
                index,
                chunks,
                question["question"],
                candidate_k=int(config["candidate_k"]),
                seed_k=int(config["seed_k"]),
                expansion_term_limit=int(config["expansion_term_limit"]),
                result_k=int(config["result_k"]),
                rrf_k=int(config["rrf_k"]),
                expansion_weight=float(config["expansion_weight"]),
                protection_top_k=int(config["protection_top_k"]),
                max_hops=int(max_hops),
            )
            latency = (time.perf_counter() - started) * 1000.0
            latencies.append(latency)
            retrieved = []
            for rank, (document_index, _) in enumerate(result["final"], start=1):
                chunk = chunks[document_index]
                retrieved.append(
                    {
                        "rank": rank,
                        "chunk_id": chunk["chunk_id"],
                        "doc_id": chunk["doc_id"],
                        "section_id": chunk["section_id"],
                        "heading_path": " > ".join(chunk["heading_path"]),
                        "original_bm25_rank": result["original_rank"].get(document_index),
                        "expansion_rank": result["expansion_rank"].get(document_index, [None])[0],
                    }
                )
            rows.append(
                {
                    "question_id": question["id"],
                    "question": question["question"],
                    "category": question["category"],
                    "evaluated": True,
                    "query_latency_ms": round(latency, 3),
                    "retrieved": retrieved,
                }
            )
            traces.append(
                {
                    "question_id": question["id"],
                    "trace": result["trace"],
                }
            )

        evaluation = evaluate_retrieval(rows, questions, metric_ks=metric_ks)
        variants[f"hops_{max_hops}"] = {
            "max_hops": max_hops,
            "questions_evaluated": evaluation["summary"]["questions_evaluated"],
            "timing": {
                "query_p50_ms": round(statistics.median(latencies), 3),
                "query_p95_ms": round(percentile(latencies, 95), 3),
            },
            "metrics": evaluation["summary"]["metrics"],
            "per_question": evaluation["per_question"],
            "traces": traces,
        }

    baseline = variants["hops_0"]
    comparisons: dict[str, Any] = {}
    for name, result in variants.items():
        comparisons[name] = {
            "hit@5_delta": round(
                result["metrics"]["@5"]["section_hit_rate"]
                - baseline["metrics"]["@5"]["section_hit_rate"],
                6,
            ),
            "recall@5_delta": round(
                result["metrics"]["@5"]["section_recall_macro"]
                - baseline["metrics"]["@5"]["section_recall_macro"],
                6,
            ),
            "mrr_delta": round(
                result["metrics"]["ranking"]["section_mrr"]
                - baseline["metrics"]["ranking"]["section_mrr"],
                6,
            ),
        }

    report = {
        "experiment_id": "sag2-like-local-no-jev-v2-development",
        "created_at": "2026-12-30",
        "status": "local-approximation; full SAG2 JEV not run",
        "source_inspiration": "Zleap-AI/SAG-Benchmark SAG2, MIT",
        "evaluation": {
            "dataset": "enterprise-support-v2-independent",
            "version": "2.1.0-reviewed-ai",
            "split": "development",
            "questions_with_evidence": 26,
            "locked_set_run": False,
        },
        "parameters": {
            key: value
            for key, value in config.items()
            if key
            not in {
                "experiment",
                "version",
                "max_hops_variants",
                "metric_ks",
            }
        },
        "variants": variants,
        "comparison_vs_zero_hops": comparisons,
    }
    output = args.output.resolve()
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(comparisons, ensure_ascii=False, indent=2))
    print(f"output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

