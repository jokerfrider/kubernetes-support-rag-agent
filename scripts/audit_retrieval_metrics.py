"""Recalculate legacy result files with document-qualified section identities."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval_metrics import evaluate_retrieval  # noqa: E402


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports" / "corrected_metrics",
    )
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    questions = read_jsonl(PROJECT_ROOT / "eval" / "questions.mapped.jsonl")
    source_files = {
        "bm25": PROJECT_ROOT / "reports" / "bm25_results.jsonl",
        "dense": PROJECT_ROOT / "reports" / "dense_results.jsonl",
        "hybrid_rrf": PROJECT_ROOT / "reports" / "hybrid_rrf_results.jsonl",
    }
    comparison: dict[str, Any] = {
        "identity": "(doc_id, section_id)",
        "source_evaluation": "frozen 1.0.0",
        "methods": {},
    }

    for name, source_path in source_files.items():
        evaluation = evaluate_retrieval(
            read_jsonl(source_path),
            questions,
        )
        evaluation["source_file"] = str(source_path.relative_to(PROJECT_ROOT))
        target = output_dir / f"{name}_doc_section_metrics.json"
        target.write_text(
            json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        comparison["methods"][name] = evaluation["summary"]["metrics"]
        print(f"{name} {json.dumps(evaluation['summary']['metrics'])}")

    comparison_path = output_dir / "baseline_comparison.json"
    comparison_path.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"output={output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

