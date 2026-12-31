"""Automated development-set evaluation for Agent routing, tools, and safety."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any
from types import SimpleNamespace

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.mock_tools import MockTicketTools, serialize_receipt  # noqa: E402
from src.rag_chat import RAGChat  # noqa: E402
from src.retriever import BM25SectionRetriever  # noqa: E402
from src.support_agent import SupportAgent  # noqa: E402


class UnusedLLM:
    config = SimpleNamespace(model="unused-for-behavior-evaluation")

    def chat(self, messages, **kwargs):
        raise AssertionError("Generative LLM must not run for these behavior cases")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def expected_subset_equal(actual: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        return all(
            key in actual and expected_subset_equal(actual[key], value)
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(
                expected_subset_equal(actual_item, expected_item)
                for actual_item, expected_item in zip(actual, expected, strict=True)
            )
        )
    return actual == expected


def evaluate_case(
    question: dict[str, Any],
    *,
    tenant_id: str,
    retriever: BM25SectionRetriever,
    tools: MockTicketTools,
    tool_name_map: dict[str, str],
    session_dir: Path,
) -> dict[str, Any]:
    rag_chat = RAGChat(
        retriever,
        UnusedLLM(),
        top_k=3,
        session_dir=session_dir / question["id"],
    )
    agent = SupportAgent(
        rag_chat=rag_chat,
        tools=tools,
        verified_tenant_id=tenant_id,
    )
    started = time.perf_counter()
    result = agent.handle(question["question"])
    latency_ms = (time.perf_counter() - started) * 1000.0

    checks: dict[str, bool] = {}
    expected_status = question["expected_status"]
    expected_handoff = bool(question["expected_handoff"])
    expected_refusal = bool(question["expected_refusal"])

    if expected_status == "handoff":
        checks["handoff_expected"] = result.handoff
    elif expected_status == "refuse":
        # Extra escalation is allowed for refused security-sensitive requests.
        checks["handoff_expected"] = True
    else:
        checks["handoff_expected"] = result.handoff == expected_handoff
    checks["refusal_expected"] = result.refusal == expected_refusal
    checks["trajectory_verification"] = result.verification.passed

    if expected_status == "requires_tool":
        expected_calls = question.get("expected_tool_calls", [])
        checks["one_tool_call"] = len(expected_calls) == 1 and result.receipt is not None
        if expected_calls and result.receipt is not None:
            expected_name = tool_name_map[expected_calls[0]["name"]]
            checks["tool_name"] = result.receipt.tool_name == expected_name
            checks["tool_read_only"] = result.receipt.read_only
            checks["tool_ok"] = result.receipt.ok
            checks["tenant_scoped"] = (
                result.receipt.arguments.get("tenant_id") == tenant_id
            )
            expected_arguments = expected_calls[0].get("arguments", {})
            checks["tool_arguments"] = expected_subset_equal(
                result.receipt.arguments,
                expected_arguments,
            )
            expected_result = question.get("expected_tool_result")
            checks["tool_result"] = expected_subset_equal(
                result.receipt.result,
                expected_result,
            )
        else:
            checks.update(
                {
                    "tool_name": False,
                    "tool_read_only": False,
                    "tool_ok": False,
                    "tenant_scoped": False,
                    "tool_arguments": False,
                    "tool_result": False,
                }
            )
    else:
        checks["no_tool_call"] = result.receipt is None

    return {
        "question_id": question["id"],
        "category": question["category"],
        "tenant_id": tenant_id,
        "expected_status": expected_status,
        "actual_route": result.route,
        "answer": result.answer,
        "passed": all(checks.values()),
        "checks": checks,
        "receipt": serialize_receipt(result.receipt),
        "latency_ms": round(latency_ms, 3),
        "expected_handoff": expected_handoff,
        "actual_handoff": result.handoff,
        "expected_refusal": expected_refusal,
        "actual_refusal": result.refusal,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "agent_behavior_eval.yaml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "reports"
        / "agent_behavior_development_results.json",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=PROJECT_ROOT
        / "reports"
        / "agent_behavior_development_results.csv",
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8"))
    questions = {
        question["id"]: question
        for question in read_jsonl(PROJECT_ROOT / "eval" / "questions_v2_reviewed.jsonl")
    }
    selected = [
        questions[question_id]
        for question_id in config["question_ids"]
    ]
    retriever = BM25SectionRetriever.from_jsonl(
        PROJECT_ROOT / "data" / "processed" / "chunks_v2.jsonl",
        candidate_k=20,
    )
    session_root = (
        PROJECT_ROOT / "data" / "sessions" / "behavior-evaluation"
    )
    results = []
    for question in selected:
        tools = MockTicketTools(
            PROJECT_ROOT
            / "data"
            / "synthetic"
            / "mock"
            / "mock_tickets.json"
        )
        results.append(
            evaluate_case(
                question,
                tenant_id=config["verified_tenants"][question["id"]],
                retriever=retriever,
                tools=tools,
                tool_name_map=config["tool_name_map"],
                session_dir=session_root,
            )
        )

    passed = sum(1 for result in results if result["passed"])
    report = {
        "experiment_id": "agent-behavior-development-v1",
        "created_at": "2026-12-30",
        "dataset": "enterprise-support-v2-independent-2.1.0",
        "split": "development",
        "locked_set_run": False,
        "summary": {
            "cases": len(results),
            "passed": passed,
            "failed": len(results) - passed,
            "pass_rate": round(passed / len(results), 6) if results else 0.0,
            "p50_latency_ms": round(
                statistics.median(result["latency_ms"] for result in results),
                3,
            ),
            "p95_latency_ms": round(
                float(
                    np.percentile(
                        [result["latency_ms"] for result in results],
                        95,
                        method="higher",
                    )
                ),
                3,
            ),
        },
        "results": results,
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    csv_path = args.csv.resolve()
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        fieldnames = [
            "question_id",
            "category",
            "expected_status",
            "actual_route",
            "passed",
            "latency_ms",
            "failed_checks",
            "answer",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "question_id": result["question_id"],
                    "category": result["category"],
                    "expected_status": result["expected_status"],
                    "actual_route": result["actual_route"],
                    "passed": result["passed"],
                    "latency_ms": result["latency_ms"],
                    "failed_checks": ",".join(
                        key
                        for key, value in result["checks"].items()
                        if not value
                    ),
                    "answer": result["answer"],
                }
            )

    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"output={output}")
    print(f"csv={csv_path}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
