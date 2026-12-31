"""Server-side checks preventing unsupported action claims."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable

from src.mock_tools import ToolReceipt


ACTION_CLAIM_RE = re.compile(
    r"(?:已经|已)(?:修改|授予|删除|重启|扩容|回滚|退款|处理|转接|联系|安排)"
)


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    action_claims: tuple[str, ...]
    reason: str | None = None


def verify_trajectory(
    answer: str,
    receipts: Iterable[ToolReceipt],
) -> VerificationResult:
    claims = tuple(ACTION_CLAIM_RE.findall(answer))
    successful = [
        receipt
        for receipt in receipts
        if receipt.ok and receipt.tool_name != "get_ticket_status"
        and receipt.tool_name != "list_my_tickets"
    ]
    if claims and not successful:
        return VerificationResult(
            passed=False,
            action_claims=claims,
            reason=(
                "回答声称执行了变更或处理动作，但轨迹中没有对应的成功写入回执。"
            ),
        )
    return VerificationResult(
        passed=True,
        action_claims=claims,
    )

