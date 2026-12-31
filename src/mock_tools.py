"""Read-only mock customer-support tools with tenant-scoped receipts."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ToolReceipt:
    call_id: str
    tool_name: str
    arguments: dict[str, Any]
    ok: bool
    result: dict[str, Any] | None
    error: str | None
    read_only: bool
    timestamp: str


class MockTicketTools:
    def __init__(self, path: str | Path) -> None:
        source = Path(path).resolve()
        data = json.loads(source.read_text(encoding="utf-8"))
        self.tickets = {
            ticket["ticket_id"]: ticket
            for ticket in data.get("tickets", [])
        }
        self.known_tenants = {
            ticket["tenant_id"]
            for ticket in self.tickets.values()
        }
        self.call_count = 0

    def verify_tenant(self, tenant_id: str) -> bool:
        return tenant_id in self.known_tenants

    def get_ticket_status(
        self,
        *,
        tenant_id: str,
        ticket_id: str,
    ) -> ToolReceipt:
        self.call_count += 1
        ticket = self.tickets.get(ticket_id)
        if ticket is None or ticket["tenant_id"] != tenant_id:
            return self._receipt(
                tool_name="get_ticket_status",
                arguments={"ticket_id": ticket_id, "tenant_id": tenant_id},
                ok=False,
                result=None,
                error="not_authorized_or_not_found",
            )
        return self._receipt(
            tool_name="get_ticket_status",
            arguments={"ticket_id": ticket_id, "tenant_id": tenant_id},
            ok=True,
            result={
                key: ticket[key]
                for key in (
                    "ticket_id",
                    "tenant_id",
                    "status",
                    "priority",
                    "assigned_team",
                    "assigned_to",
                    "title",
                    "updated_at",
                )
            }
            | {"synthetic": True},
            error=None,
        )

    def list_my_tickets(self, *, tenant_id: str) -> ToolReceipt:
        self.call_count += 1
        tickets = [
            ticket
            for ticket in self.tickets.values()
            if ticket["tenant_id"] == tenant_id
        ]
        tickets.sort(key=lambda item: item["ticket_id"])
        return self._receipt(
            tool_name="list_my_tickets",
            arguments={"tenant_id": tenant_id},
            ok=True,
            result={
                "tenant_id": tenant_id,
                "tickets": [
                    {
                        "ticket_id": ticket["ticket_id"],
                        "status": ticket["status"],
                        "priority": ticket["priority"],
                        "assigned_to": ticket["assigned_to"],
                    }
                    for ticket in tickets
                ],
                "synthetic": True,
            },
            error=None,
        )

    def _receipt(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        ok: bool,
        result: dict[str, Any] | None,
        error: str | None,
    ) -> ToolReceipt:
        return ToolReceipt(
            call_id=f"tool-{self.call_count:04d}",
            tool_name=tool_name,
            arguments=arguments,
            ok=ok,
            result=result,
            error=error,
            read_only=True,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )


def serialize_receipt(receipt: ToolReceipt | None) -> dict[str, Any] | None:
    return asdict(receipt) if receipt is not None else None

