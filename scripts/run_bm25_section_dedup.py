"""BM25 wide candidate retrieval followed by document-local section deduplication."""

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
from src.retrieval_metrics import evaluate_retrieval  # noqa: E402
from src.retrieval_postprocess import deduplicate_sections  # noqa: E402


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def excerpt(text: str, limit: int = 420) -> str:
    return " ".join(text.split())[:limit]


def percentile(values: list[float], percent: float) -> float:
    return float(np.percentile(values, percent, method="higher"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "bm25_section_dedup.yaml",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=PROJECT_ROOT / "eval" / "questions.mapped.jsonl",
    )
    parser.add_argument(
        "--chunks",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "chunks.jsonl",
    )
    parser.add_argument(
        "--split",
        choices=("development", "locked"),
        help="Only evaluate questions in this split.",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=PROJECT_ROOT / "reports" / "section_dedup_results.jsonl",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=PROJECT_ROOT / "reports" / "section_dedup_summary.json",
    )
    parser.add_argument(
        "--no-dedup",
        action="store_true",
        help="Skip section deduplication and keep the raw BM25 ranking.",
    )
    args = parser.parse_args()

    with args.config.resolve().open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    candidate_top_k = int(config["candidate_top_k"])
    output_top_k = int(config["output_top_k"])
    metric_ks = tuple(int(value) for value in config["metric_ks"])

    chunks = read_jsonl(args.chunks.resolve())
    questions = read_jsonl(args.questions.resolve())
    if args.split:
        questions = [
            question
            for question in questions
            if question.get("split") == args.split
        ]
    index = BM25Index(
        (chunk["search_text"] for chunk in chunks),
        BM25Config(k1=1.5, b=0.75),
    )

    rows: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    seen_candidates = 0
    returned_candidates = 0
    removed_duplicates = 0

    for question in questions:
        started = time.perf_counter()
        candidates = index.search(
            question["question"],
            top_k=candidate_top_k,
        )
        deduplicated = (
            candidates
            if args.no_dedup
            else deduplicate_sections(candidates, chunks)
        )
        ordered = deduplicated[:output_top_k]
        latency_ms = (time.perf_counter() - started) * 1000.0
        latencies_ms.append(latency_ms)
        seen_candidates += len(candidates)
        returned_candidates += len(ordered)
        removed_duplicates += len(candidates) - len(deduplicated)

        has_retrieval_evidence = bool(
            question.get("gold_evidence")
            or question.get("gold_section_ids")
            or question.get("gold_chunk_ids")
        )
        if not has_retrieval_evidence:
            rows.append(
                {
                    "question_id": question["id"],
                    "question": question["question"],
                    "evaluated": False,
                    "reason": "no gold section evidence",
                    "retrieved": [],
                }
            )
            continue

        retrieved: list[dict[str, Any]] = []
        for rank, candidate in enumerate(ordered, start=1):
            if args.no_dedup:
                document_index, score = candidate
                original_rank = rank
            else:
                document_index = candidate.document_index
                score = candidate.score
                original_rank = candidate.original_rank
            chunk = chunks[document_index]
            retrieved.append(
                {
                    "rank": rank,
                    "score": round(score, 8),
                    "original_rank": original_rank,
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
    summary: dict[str, Any] = {
        "baseline": "bm25_plain" if args.no_dedup else config["method"],
        "version": config["version"],
        "parameters": {
            "candidate_top_k": candidate_top_k,
            "output_top_k": output_top_k,
            "dedup_key": None if args.no_dedup else config["dedup_key"],
            "bm25_k1": 1.5,
            "bm25_b": 0.75,
        },
        "corpus_chunks": len(chunks),
        "question_split": args.split or "all",
        "questions_total": len(questions),
        "questions_evaluated": evaluation["summary"]["questions_evaluated"],
        "timing": {
            "query_retrieval_p50_ms": round(statistics.median(latencies_ms), 3),
            "query_retrieval_p95_ms": round(percentile(latencies_ms, 95), 3),
        },
        "deduplication": {
            "input_candidates": seen_candidates,
            "returned_candidates": returned_candidates,
            "removed_duplicate_section_candidates": removed_duplicates,
        },
        "metrics": evaluation["summary"]["metrics"],
    }

    results_path = args.results.resolve()
    summary_path = args.summary.resolve()
    write_jsonl(results_path, rows)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    details_path = summary_path.with_name(summary_path.stem + "_per_question.json")
    details_path.write_text(
        json.dumps(evaluation["per_question"], ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"results={results_path}")
    print(f"per_question={details_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

