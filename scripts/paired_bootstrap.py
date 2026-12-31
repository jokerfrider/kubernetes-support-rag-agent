"""Paired question-level bootstrap for two document-qualified retriever results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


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


def paired_delta(
    baseline: list[dict[str, Any]],
    method: list[dict[str, Any]],
    *,
    metric: str,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    baseline_by_id = {row["question_id"]: row for row in baseline}
    method_by_id = {row["question_id"]: row for row in method}
    question_ids = sorted(set(baseline_by_id) & set(method_by_id))
    deltas = np.array(
        [
            method_by_id[question_id]["metrics"][metric]
            - baseline_by_id[question_id]["metrics"][metric]
            for question_id in question_ids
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
        "metric": metric,
        "mean_delta": round(float(deltas.mean()), 6),
        "bootstrap_95_percentile_interval": [
            round(float(lower), 6),
            round(float(upper), 6),
        ],
        "improved_questions": int(np.sum(deltas > 0)),
        "regressed_questions": int(np.sum(deltas < 0)),
        "unchanged_questions": int(np.sum(deltas == 0)),
        "per_question_deltas": {
            question_id: round(float(delta), 6)
            for question_id, delta in zip(question_ids, deltas, strict=True)
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--questions",
        type=Path,
        default=PROJECT_ROOT / "eval" / "questions.mapped.jsonl",
    )
    parser.add_argument(
        "--baseline-results",
        type=Path,
        default=PROJECT_ROOT / "reports" / "bm25_results.jsonl",
    )
    parser.add_argument(
        "--method-results",
        type=Path,
        default=PROJECT_ROOT / "reports" / "section_dedup_results.jsonl",
    )
    parser.add_argument(
        "--method-name",
        default="section_dedup",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "reports" / "section_dedup_paired_analysis.json",
    )
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261230)
    args = parser.parse_args()

    questions = read_jsonl(args.questions.resolve())
    baseline = evaluate_retrieval(
        read_jsonl(args.baseline_results.resolve()),
        questions,
    )["per_question"]
    method = evaluate_retrieval(
        read_jsonl(args.method_results.resolve()),
        questions,
    )["per_question"]

    report = {
        "baseline": "bm25-doc-section",
        "method": args.method_name,
        "questions": len(baseline),
        "iterations": args.iterations,
        "seed": args.seed,
        "metrics": {
            "section_hit@5": paired_delta(
                baseline,
                method,
                metric="section_hit@5",
                iterations=args.iterations,
                seed=args.seed,
            ),
            "section_mrr": paired_delta(
                baseline,
                method,
                metric="section_mrr",
                iterations=args.iterations,
                seed=args.seed,
            ),
        },
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
    print(f"output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
