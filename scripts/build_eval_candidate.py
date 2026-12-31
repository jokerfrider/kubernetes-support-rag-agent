"""Build a separate candidate evaluation set from audited label corrections."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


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


def evidence_key(evidence: dict[str, Any]) -> tuple[Any, ...]:
    return (
        evidence.get("doc_id"),
        evidence.get("heading"),
        evidence.get("anchor"),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corrections",
        type=Path,
        default=PROJECT_ROOT / "eval" / "corrections_v1.1.yaml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "eval" / "questions.v1.1-candidate.jsonl",
    )
    args = parser.parse_args()

    with args.corrections.open("r", encoding="utf-8") as handle:
        correction_config = yaml.safe_load(handle) or {}

    source_path = PROJECT_ROOT / correction_config["source_questions"]
    questions = read_jsonl(source_path)
    by_id = {question["id"]: question for question in questions}
    changed_ids: set[str] = set()

    for correction in correction_config.get("corrections", []):
        question_id = correction["question_id"]
        if question_id not in by_id:
            raise ValueError(f"unknown question id: {question_id}")
        if correction["action"] != "add":
            raise ValueError(f"unsupported action: {correction['action']}")

        question = by_id[question_id]
        evidence = copy.deepcopy(correction["evidence"])
        existing = {
            evidence_key(item)
            for item in question.get("gold_evidence", [])
        }
        if evidence_key(evidence) in existing:
            raise ValueError(
                f"duplicate evidence for {question_id}: {evidence}"
            )
        question.setdefault("gold_evidence", []).append(evidence)
        question["version"] = correction_config["candidate_version"]
        changed_ids.add(question_id)

    write_jsonl(args.output, questions)
    print(f"questions={len(questions)}")
    print(f"changed_questions={len(changed_ids)}")
    print(f"changed_ids={','.join(sorted(changed_ids))}")
    print(f"status={correction_config['status']}")
    print(f"output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
