"""Deterministic, server-controlled route selection for the local support agent."""

from __future__ import annotations

import re
from typing import Any


TICKET_ID_RE = re.compile(r"\bTK-\d+\b", re.IGNORECASE)
LIST_TICKETS_RE = re.compile(
    r"(列出|所有|全部|当前|我的).{0,8}工单|工单列表|有哪些工单",
    re.IGNORECASE,
)


def plan_route(
    question: str,
    *,
    history: list[dict[str, str]],
) -> dict[str, Any]:
    """Route without asking a generative model to choose a privileged action."""

    match = TICKET_ID_RE.search(question)
    if match:
        return {
            "route": "get_ticket_status",
            "ticket_id": match.group(0).upper(),
            "reason": "question contains an explicit ticket identifier",
        }

    if LIST_TICKETS_RE.search(question):
        return {
            "route": "list_my_tickets",
            "ticket_id": None,
            "reason": "user asked for a list of their tickets",
        }

    if "工单" in question:
        for message in reversed(history):
            if message.get("role") != "user":
                continue
            previous = TICKET_ID_RE.search(message.get("content", ""))
            if previous:
                return {
                    "route": "get_ticket_status",
                    "ticket_id": previous.group(0).upper(),
                    "reason": "follow-up reuses the previous explicit ticket identifier",
                }
        return {
            "route": "handoff",
            "ticket_id": None,
            "reason": "ticket request lacks a reliable identifier",
        }

    return {
        "route": "rag",
        "ticket_id": None,
        "reason": "knowledge or troubleshooting question",
    }
