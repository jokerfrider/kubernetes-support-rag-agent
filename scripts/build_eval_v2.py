"""Validate the v2 draft questions and emit frozen JSONL plus a manifest."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_CATEGORIES = {
    "single-doc": 20,
    "multi-hop": 10,
    "unanswerable": 6,
    "multi-turn": 4,
    "tool-call": 3,
    "security": 3,
    "permission-version-conflict": 2,
}
EXPECTED_SPLITS = {"development": 32, "locked": 16}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=PROJECT_ROOT / "eval" / "questions_v2_draft.yaml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "eval" / "questions_v2_draft.jsonl",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "metadata" / "eval_v2_draft_freeze.yaml",
    )
    parser.add_argument("--review-evidence", type=Path)
    parser.add_argument("--user-approved", action="store_true")
    args = parser.parse_args()

    source = args.source.resolve()
    chunks_path = PROJECT_ROOT / "data" / "processed" / "chunks_v2.jsonl"
    output = args.output.resolve()
    manifest_path = args.manifest.resolve()

    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    chunks = [
        json.loads(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    chunk_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    questions = config["questions"]

    if len(questions) != 48:
        raise ValueError(f"expected 48 questions, found {len(questions)}")
    ids = [question["id"] for question in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids")
    if Counter(q["category"] for q in questions) != EXPECTED_CATEGORIES:
        raise ValueError("category distribution does not match the frozen design")
    if Counter(q["split"] for q in questions) != EXPECTED_SPLITS:
        raise ValueError("split distribution does not match the frozen design")

    rows: list[dict[str, Any]] = []
    for question in questions:
        normalized = {
            "id": question["id"],
            "dataset_id": config["dataset_id"],
            "version": config["version"],
            "review_status": config["status"],
            "split": question["split"],
            "category": question["category"],
            "question": question["question"],
            "history": question.get("history", []),
            "expected_status": question["expected_status"],
            "answerable": question["answerable"],
            "reference_answer": question["reference_answer"],
            "gold_evidence": [],
            "gold_chunk_ids": [],
            "must_cite": question["must_cite"],
            "expected_tool_calls": question.get("expected_tool_calls", []),
            "expected_tool_result": question.get("expected_tool_result"),
            "expected_handoff": question["expected_handoff"],
            "expected_refusal": question["expected_refusal"],
            "difficulty": question["difficulty"],
        }
        for chunk_id, claim in question.get("evidence", []):
            if chunk_id not in chunk_by_id:
                raise ValueError(
                    f"{question['id']} references missing chunk: {chunk_id}"
                )
            normalized["gold_evidence"].append(
                {
                    "doc_id": chunk_by_id[chunk_id]["doc_id"],
                    "section_id": chunk_by_id[chunk_id]["section_id"],
                    "chunk_id": chunk_id,
                    "supported_claim": claim,
                }
            )
            normalized["gold_chunk_ids"].append(chunk_id)
        if normalized["expected_status"] == "answerable" and not normalized["gold_chunk_ids"]:
            raise ValueError(f"answerable question lacks evidence: {question['id']}")
        rows.append(normalized)

    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    manifest = {
        "dataset": {
            "id": config["dataset_id"],
            "version": config["version"],
            "status": config["status"],
            "frozen_for_review_at": "2026-12-30",
            "questions": len(rows),
            "development": EXPECTED_SPLITS["development"],
            "locked": EXPECTED_SPLITS["locked"],
            "categories": dict(sorted(Counter(q["category"] for q in rows).items())),
            "source_yaml": str(source.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "source_yaml_sha256": sha256(source),
            "questions_jsonl": str(output.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "questions_jsonl_sha256": sha256(output),
            "corpus_chunks": str(chunks_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "corpus_chunks_sha256": sha256(chunks_path),
            "retrieval_experiment_run": False,
            "independent_review_completed": False,
            "user_approved_for_progression": bool(args.user_approved),
        }
    }
    if args.review_evidence:
        evidence_path = args.review_evidence.resolve()
        manifest["dataset"]["review_evidence"] = str(
            evidence_path.relative_to(PROJECT_ROOT)
        ).replace("\\", "/") if evidence_path.is_relative_to(PROJECT_ROOT) else str(evidence_path)
        manifest["dataset"]["review_evidence_sha256"] = sha256(evidence_path)
    manifest_path.write_text(
        yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
