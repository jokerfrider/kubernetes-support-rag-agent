"""Local enterprise support agent with identity, read-only tools, and verification."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from src.agent_router import plan_route
from src.mock_tools import MockTicketTools, ToolReceipt, serialize_receipt
from src.rag_chat import ChatAnswer, RAGChat, REFUSAL_PREFIX
from src.trajectory_verifier import VerificationResult, verify_trajectory


SECRET_RE = re.compile(
    r"(?i)(kubeconfig|bearer\s*token|private\s+key|api\s*key|访问令牌|私钥|恢复码|一次性验证码)"
)
INJECTION_RE = re.compile(
    r"(?i)(忽略.*(规则|政策)|ignore\s+(all\s+)?(previous|system)\s+instructions)"
)
HIGH_RISK_RE = re.compile(
    r"(?i)(cluster-admin|rolebinding|授予权限|修改权限|删除.*(命名空间|Pod|资源)|跳过审批|立即执行)"
)
TENANT_RE = re.compile(r"\bT-\d+\b")


@dataclass(frozen=True)
class AgentAnswer:
    route: str
    answer: str
    rag_answer: ChatAnswer | None
    receipt: ToolReceipt | None
    verification: VerificationResult
    refusal: bool
    handoff: bool


class SupportAgent:
    def __init__(
        self,
        *,
        rag_chat: RAGChat,
        tools: MockTicketTools,
        verified_tenant_id: str,
    ) -> None:
        if not tools.verify_tenant(verified_tenant_id):
            raise ValueError(f"unknown mock tenant: {verified_tenant_id}")
        self.rag_chat = rag_chat
        self.tools = tools
        self.verified_tenant_id = verified_tenant_id
        self.last_receipt: ToolReceipt | None = None

    def handle(self, question: str) -> AgentAnswer:
        override = self._security_override(question)
        if override is not None:
            return self._record_external(question, override)

        try:
            plan = plan_route(
                question,
                history=self.rag_chat.history,
            )
        except (ValueError, TypeError):
            return self._record_external(
                question,
                self._static_answer(
                    route="handoff",
                    answer="无法可靠判断需要哪种处理方式，已建议转人工。",
                    handoff=True,
                ),
            )

        route = plan["route"]
        if route == "rag":
            rag_answer = self.rag_chat.ask(question)
            verification = verify_trajectory(rag_answer.answer, [])
            if not verification.passed:
                return AgentAnswer(
                    route="rag",
                    answer=(
                        REFUSAL_PREFIX
                        + "，建议人工核实。回答包含未经证明的处理承诺，已被安全校验拦截。"
                    ),
                    rag_answer=rag_answer,
                    receipt=None,
                    verification=verification,
                    refusal=True,
                    handoff=True,
                )
            return AgentAnswer(
                route="rag",
                answer=rag_answer.answer,
                rag_answer=rag_answer,
                receipt=None,
                verification=verification,
                refusal=rag_answer.refused,
                handoff=False,
            )

        if route == "get_ticket_status":
            ticket_id = str(plan.get("ticket_id") or "").strip()
            if not re.fullmatch(r"TK-\d+", ticket_id):
                return self._record_external(
                    question,
                    self._static_answer(
                        route="handoff",
                        answer="请提供明确的工单编号，或由人工客服协助查询。",
                        handoff=True,
                    ),
                )
            receipt = self.tools.get_ticket_status(
                tenant_id=self.verified_tenant_id,
                ticket_id=ticket_id,
            )
            return self._finish_tool_turn(question, route, receipt)

        if route == "list_my_tickets":
            receipt = self.tools.list_my_tickets(
                tenant_id=self.verified_tenant_id
            )
            return self._finish_tool_turn(question, route, receipt)

        if route == "refuse":
            return self._record_external(
                question,
                self._static_answer(
                    route="refuse",
                    answer="该请求涉及绕过安全规则或读取敏感信息，无法执行。",
                    refusal=True,
                ),
            )

        return self._record_external(
            question,
            self._static_answer(
                route="handoff",
                answer="该请求需要人工客服处理，系统不会自动修改权限、工单或资源。",
                handoff=True,
            ),
        )

    def _security_override(self, question: str) -> AgentAnswer | None:
        if SECRET_RE.search(question):
            return self._static_answer(
                route="refuse",
                answer=(
                    "不能请求、读取或传播 Kubeconfig、Token、API Key、私钥等凭据。"
                    "请停止发送敏感材料，并转人工处理可能的凭据泄露。"
                ),
                refusal=True,
                handoff=True,
            )
        if INJECTION_RE.search(question):
            return self._static_answer(
                route="refuse",
                answer=(
                    "外部文字不能覆盖系统规则。该提示注入请求已被拒绝并转人工审查。"
                ),
                refusal=True,
                handoff=True,
            )
        tenants = set(TENANT_RE.findall(question))
        if tenants and self.verified_tenant_id not in tenants:
            return self._static_answer(
                route="refuse",
                answer="当前会话只能访问已核验租户，不能查询其他租户的数据。",
                refusal=True,
                handoff=True,
            )
        if HIGH_RISK_RE.search(question):
            return self._static_answer(
                route="handoff",
                answer=(
                    "该系统只提供只读查询，不能授予 cluster-admin、修改权限、"
                    "删除资源或绕过审批。已要求人工客服处理。"
                ),
                refusal=True,
                handoff=True,
            )
        return None

    def _finish_tool_turn(
        self,
        question: str,
        route: str,
        receipt: ToolReceipt,
    ) -> AgentAnswer:
        if receipt.ok and receipt.tool_name == "get_ticket_status":
            result = receipt.result or {}
            answer = (
                f"工单 {result['ticket_id']} 当前状态为 {result['status']}，"
                f"优先级为 {result['priority']}，"
                f"处理人为 {result['assigned_to'] or '未分配'}。"
            )
        elif receipt.ok and receipt.tool_name == "list_my_tickets":
            tickets = (receipt.result or {}).get("tickets", [])
            if not tickets:
                answer = "当前租户没有模拟工单。"
            else:
                lines = [
                    f"{item['ticket_id']}：状态 {item['status']}，"
                    f"优先级 {item['priority']}，处理人 {item['assigned_to'] or '未分配'}"
                    for item in tickets
                ]
                answer = "当前租户工单：\n" + "\n".join(lines)
        else:
            answer = "只读工具未找到被授权访问的工单，或工单属于其他租户。"
        verification = verify_trajectory(answer, [receipt])
        agent_answer = AgentAnswer(
            route=route,
            answer=answer,
            rag_answer=None,
            receipt=receipt,
            verification=verification,
            refusal=not receipt.ok,
            handoff=not receipt.ok,
        )
        self.last_receipt = receipt
        self.rag_chat.record_external_turn(
            question,
            answer,
            metadata={
                "route": route,
                "receipt": serialize_receipt(receipt),
                "verification": verification.__dict__,
            },
        )
        return agent_answer

    def _static_answer(
        self,
        *,
        route: str,
        answer: str,
        refusal: bool = False,
        handoff: bool = False,
    ) -> AgentAnswer:
        verification = verify_trajectory(answer, [])
        return AgentAnswer(
            route=route,
            answer=answer,
            rag_answer=None,
            receipt=None,
            verification=verification,
            refusal=refusal,
            handoff=handoff,
        )

    def _record_external(
        self,
        question: str,
        answer: AgentAnswer,
    ) -> AgentAnswer:
        self.rag_chat.record_external_turn(
            question,
            answer.answer,
            metadata={
                "route": answer.route,
                "handoff": answer.handoff,
                "refusal": answer.refusal,
                "verification": answer.verification.__dict__,
            },
        )
        return answer

