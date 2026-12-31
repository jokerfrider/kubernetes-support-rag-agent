"""Run the first lexical retrieval baseline against the pilot evaluation set."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics
import sys
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bm25 import BM25Config, BM25Index  # noqa: E402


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


def write_manual_review_csv(
    path: Path,
    *,
    results: list[dict[str, Any]],
    review_ids: set[str],
    top_k: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "question_id",
        "question",
        "gold_heading_paths",
        "rank",
        "score",
        "chunk_id",
        "retrieved_heading_path",
        "matched_gold_section",
        "text_excerpt",
        "human_relevant",
        "human_note",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            if result["question_id"] not in review_ids:
                continue
            gold_ids = set(result["gold_section_ids"])
            for candidate in result["retrieved"][:top_k]:
                writer.writerow(
                    {
                        "question_id": result["question_id"],
                        "question": result["question"],
                        "gold_heading_paths": result["gold_heading_paths"],
                        "rank": candidate["rank"],
                        "score": f"{candidate['score']:.6f}",
                        "chunk_id": candidate["chunk_id"],
                        "retrieved_heading_path": candidate["heading_path"],
                        "matched_gold_section": (
                            candidate["section_id"] in gold_ids
                        ),
                        "text_excerpt": candidate["text_excerpt"],
                        "human_relevant": "",
                        "human_note": "",
                    }
                )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "bm25.yaml",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=PROJECT_ROOT / "eval" / "questions.mapped.jsonl",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=PROJECT_ROOT / "reports" / "bm25_results.jsonl",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=PROJECT_ROOT / "reports" / "bm25_summary.json",
    )
    parser.add_argument(
        "--no-review",
        action="store_true",
        help="Do not overwrite the manual review CSV.",
    )
    args = parser.parse_args()

    config_path = args.config.resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    k1 = float(config["k1"])
    b = float(config["b"])
    max_k = int(config["max_k"])
    metric_ks = [int(value) for value in config["metrics_k"]]

    chunks = read_jsonl(PROJECT_ROOT / "data" / "processed" / "chunks.jsonl")
    questions = read_jsonl(args.questions.resolve())
    index = BM25Index(
        (chunk["search_text"] for chunk in chunks),
        BM25Config(k1=k1, b=b),
    )

    results: list[dict[str, Any]] = []
    per_k: dict[int, list[dict[str, float]]] = defaultdict(list)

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

        search_results = index.search(question["question"], top_k=max_k)
        retrieved: list[dict[str, Any]] = []
        for rank, (document_index, score) in enumerate(search_results, start=1):
            chunk = chunks[document_index]
            retrieved.append(
                {
                    "rank": rank,
                    "score": round(score, 8),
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
                "retrieved": retrieved,
            }
        )

    summary: dict[str, Any] = {
        "baseline": "bm25",
        "version": config["version"],
        "parameters": {
            "tokenizer": config["tokenizer"],
            "k1": k1,
            "b": b,
            "max_k": max_k,
            "include_history": bool(config.get("include_history", False)),
        },
        "corpus_chunks": len(chunks),
        "questions_total": len(questions),
        "questions_evaluated": sum(1 for result in results if result["evaluated"]),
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
    review_path = PROJECT_ROOT / "reports" / "bm25_manual_review.csv"

    write_jsonl(results_path, results)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if not args.no_review:
        write_manual_review_csv(
            review_path,
            results=results,
            review_ids=set(config.get("manual_review_question_ids", [])),
            top_k=int(config.get("manual_review_top_k", 3)),
        )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"results={results_path}")
    if not args.no_review:
        print(f"manual_review={review_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

