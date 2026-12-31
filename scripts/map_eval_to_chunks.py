"""Map section-level evaluation evidence to generated chunk identifiers."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SECTION_NUMBER_RE = re.compile(r"^(?:\d+(?:\.\d+)*[.、）)]\s*|[A-Z][.、）)]\s*)")


def normalized_heading(value: str) -> str:
    return SECTION_NUMBER_RE.sub("", value, count=1).strip()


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
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--questions",
        type=Path,
        default=PROJECT_ROOT / "eval" / "questions.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "eval" / "questions.mapped.jsonl",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "reports" / "eval_mapping_report.json",
    )
    args = parser.parse_args()

    questions_path = args.questions.resolve()
    chunks_path = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
    output_path = args.output.resolve()
    report_path = args.report.resolve()

    questions = read_jsonl(questions_path)
    chunks = read_jsonl(chunks_path)

    by_section: dict[tuple[str, str], list[str]] = defaultdict(list)
    section_ids: dict[tuple[str, str], set[str]] = defaultdict(set)
    by_heading_path: dict[tuple[str, tuple[str, ...]], list[str]] = defaultdict(list)
    section_ids_by_path: dict[tuple[str, tuple[str, ...]], set[str]] = defaultdict(set)
    for chunk in chunks:
        key = (chunk["doc_id"], normalized_heading(chunk["heading"]))
        by_section[key].append(chunk["chunk_id"])
        section_ids[key].add(chunk["section_id"])
        path_key = (chunk["doc_id"], tuple(chunk["heading_path"]))
        by_heading_path[path_key].append(chunk["chunk_id"])
        section_ids_by_path[path_key].add(chunk["section_id"])

    mapped: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    ambiguous: list[dict[str, Any]] = []

    for question in questions:
        result = dict(question)
        gold_chunk_ids: list[str] = []
        gold_section_ids: list[str] = []
        updated_evidence: list[dict[str, Any]] = []

        for evidence in question.get("gold_evidence", []):
            key = (
                evidence["doc_id"],
                normalized_heading(evidence["heading"]),
            )
            if evidence.get("heading_path"):
                path_key = (evidence["doc_id"], tuple(evidence["heading_path"]))
                matched_chunks = by_heading_path.get(path_key, [])
                matched_sections = sorted(
                    section_ids_by_path.get(path_key, set())
                )
            else:
                matched_chunks = by_section.get(key, [])
                matched_sections = sorted(section_ids.get(key, set()))
                if len(matched_sections) > 1:
                    ambiguous.append(
                        {
                            "question_id": question["id"],
                            "doc_id": evidence["doc_id"],
                            "heading": evidence["heading"],
                            "section_ids": matched_sections,
                        }
                    )
            updated = dict(evidence)
            updated["section_ids"] = matched_sections
            updated["chunk_ids"] = matched_chunks
            updated_evidence.append(updated)

            if not matched_chunks:
                failures.append(
                    {
                        "question_id": question["id"],
                        "doc_id": evidence["doc_id"],
                        "heading": evidence["heading"],
                    }
                )
            for item in matched_chunks:
                if item not in gold_chunk_ids:
                    gold_chunk_ids.append(item)
            for item in matched_sections:
                if item not in gold_section_ids:
                    gold_section_ids.append(item)

        result["gold_evidence"] = updated_evidence
        result["gold_chunk_ids"] = gold_chunk_ids
        result["gold_section_ids"] = gold_section_ids
        result["gold_evidence_granularity"] = "section"
        mapped.append(result)

    if failures:
        details = "; ".join(
            f"{item['question_id']}:{item['doc_id']}:{item['heading']}"
            for item in failures
        )
        raise ValueError(f"unable to map evaluation evidence: {details}")

    write_jsonl(output_path, mapped)

    report = {
        "questions": len(mapped),
        "questions_with_gold_sections": sum(
            1 for item in mapped if item["gold_section_ids"]
        ),
        "questions_without_gold_sections": sum(
            1 for item in mapped if not item["gold_section_ids"]
        ),
        "gold_section_links": sum(
            len(item["gold_section_ids"]) for item in mapped
        ),
        "gold_chunk_links": sum(
            len(item["gold_chunk_ids"]) for item in mapped
        ),
        "ambiguous_evidence_mappings": ambiguous,
        "granularity": "section-level source labels mapped to all chunks in the section",
        "output": str(output_path.relative_to(PROJECT_ROOT)),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"questions={report['questions']}")
    print(f"gold_section_links={report['gold_section_links']}")
    print(f"gold_chunk_links={report['gold_chunk_links']}")
    print(f"ambiguous_mappings={len(ambiguous)}")
    print(f"output={output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

