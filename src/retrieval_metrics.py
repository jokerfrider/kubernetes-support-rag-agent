"""Retrieval metrics keyed by globally stable (document, section) identities."""

from __future__ import annotations

from collections import defaultdict
import statistics
from typing import Any, Iterable


def document_section_key(doc_id: str, section_id: str) -> str:
    return f"{doc_id}::{section_id}"


def gold_section_keys(question: dict[str, Any]) -> set[str]:
    keys: set[str] = set()
    for evidence in question.get("gold_evidence", []):
        doc_id = evidence["doc_id"]
        section_ids = evidence.get("section_ids") or []
        if evidence.get("section_id"):
            section_ids = [evidence["section_id"], *section_ids]
        if not section_ids:
            raise ValueError(
                f"question {question['id']} has unmapped evidence: {evidence}"
            )
        for section_id in section_ids:
            keys.add(document_section_key(doc_id, section_id))
    return keys


def evaluate_retrieval(
    results: Iterable[dict[str, Any]],
    questions: Iterable[dict[str, Any]],
    *,
    metric_ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    question_by_id = {question["id"]: question for question in questions}
    per_question: list[dict[str, Any]] = []

    for result in results:
        if not result.get("evaluated", False):
            continue
        question_id = result["question_id"]
        if question_id not in question_by_id:
            raise ValueError(f"missing question: {question_id}")
        gold_keys = gold_section_keys(question_by_id[question_id])
        if not gold_keys:
            continue

        retrieved_keys = [
            document_section_key(item["doc_id"], item["section_id"])
            for item in result.get("retrieved", [])
        ]
        first_relevant_rank: int | None = None
        for rank, key in enumerate(retrieved_keys, start=1):
            if key in gold_keys:
                first_relevant_rank = rank
                break

        metrics: dict[str, float] = {}
        for k in metric_ks:
            top = set(retrieved_keys[:k])
            metrics[f"section_recall@{k}"] = len(top & gold_keys) / len(gold_keys)
            metrics[f"section_hit@{k}"] = float(bool(top & gold_keys))
        metrics["section_mrr"] = (
            1.0 / first_relevant_rank if first_relevant_rank else 0.0
        )
        per_question.append(
            {
                "question_id": question_id,
                "category": result.get("category"),
                "gold_section_keys": sorted(gold_keys),
                "first_relevant_rank": first_relevant_rank,
                "metrics": metrics,
            }
        )

    summary: dict[str, Any] = {
        "questions_evaluated": len(per_question),
        "identity": "(doc_id, section_id)",
        "metrics": {},
    }
    for k in metric_ks:
        summary["metrics"][f"@{k}"] = {
            "section_recall_macro": round(
                statistics.mean(
                    row["metrics"][f"section_recall@{k}"]
                    for row in per_question
                ),
                6,
            ),
            "section_hit_rate": round(
                statistics.mean(
                    row["metrics"][f"section_hit@{k}"]
                    for row in per_question
                ),
                6,
            ),
        }
    summary["metrics"]["ranking"] = {
        "section_mrr": round(
            statistics.mean(
                row["metrics"]["section_mrr"] for row in per_question
            ),
            6,
        )
    }
    return {
        "summary": summary,
        "per_question": per_question,
    }

