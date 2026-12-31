"""Create a blind-to-retrieval independent review packet for v2 draft questions."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REVIEW_IDS = [
    "V2-DEV-001",
    "V2-DEV-005",
    "V2-DEV-010",
    "V2-DEV-015",
    "V2-DEV-021",
    "V2-DEV-028",
    "V2-DEV-030",
    "V2-LOCKED-007",
    "V2-LOCKED-010",
    "V2-LOCKED-011",
    "V2-LOCKED-013",
    "V2-LOCKED-015",
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def excerpt(text: str, limit: int = 700) -> str:
    return " ".join(text.split())[:limit]


def main() -> int:
    questions = read_jsonl(PROJECT_ROOT / "eval" / "questions_v2_draft.jsonl")
    chunks = read_jsonl(PROJECT_ROOT / "data" / "processed" / "chunks_v2.jsonl")
    question_by_id = {question["id"]: question for question in questions}
    chunk_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    output = PROJECT_ROOT / "reports" / "eval_v2_independent_review.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "question_id",
        "split",
        "category",
        "question",
        "reference_answer",
        "evidence_chunk_ids",
        "evidence_excerpts",
        "reviewer_verdict",
        "reviewer_note",
    ]
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for question_id in REVIEW_IDS:
            question = question_by_id[question_id]
            evidence_text = "\n\n".join(
                f"[{chunk_id}] {excerpt(chunk_by_id[chunk_id]['text'])}"
                for chunk_id in question["gold_chunk_ids"]
            )
            writer.writerow(
                {
                    "question_id": question_id,
                    "split": question["split"],
                    "category": question["category"],
                    "question": question["question"],
                    "reference_answer": question["reference_answer"],
                    "evidence_chunk_ids": " | ".join(question["gold_chunk_ids"]),
                    "evidence_excerpts": evidence_text,
                    "reviewer_verdict": "",
                    "reviewer_note": "",
                }
            )

    print(f"rows={len(REVIEW_IDS)}")
    print(f"output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
