"""Interactive local Kubernetes support chatbot using v2 BM25 evidence and Qwen."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ollama_client import OllamaClient, OllamaConfig, OllamaError  # noqa: E402
from src.mock_tools import MockTicketTools, serialize_receipt  # noqa: E402
from src.rag_chat import RAGChat  # noqa: E402
from src.retriever import BM25SectionRetriever  # noqa: E402
from src.support_agent import AgentAnswer, SupportAgent  # noqa: E402


def print_rag_answer(result) -> None:
    print("\n助手>")
    print(result.answer)
    if result.refused:
        print("\n状态：知识库证据不足，已拒答。")
    elif result.citation_warning:
        print(f"\n引用校验警告：{result.citation_warning}")
    else:
        print(
            "\n引用校验：通过，"
            f"已引用 {list(result.citations.cited_indices)}。"
        )
    if result.format_warning:
        print(f"\n输出格式警告：{result.format_warning}")
    if result.sources:
        print("\n引用来源：")
        for source in result.sources:
            heading = " > ".join(source.heading_path)
            print(
                f"[{source.rank}] {source.document_title} — {heading}\n"
                f"    块：{source.chunk_id}"
            )


def print_agent_answer(result: AgentAnswer) -> None:
    if result.rag_answer is not None:
        print_rag_answer(result.rag_answer)
        return
    print("\n助手>")
    print(result.answer)
    print(f"\n路由：{result.route}")
    if result.handoff:
        print("状态：需要人工客服接手。")
    elif result.refusal:
        print("状态：请求已拒绝。")
    else:
        print("状态：已通过只读工具完成查询。")
    print(
        "轨迹验证："
        + ("通过" if result.verification.passed else "未通过")
    )
    if result.receipt is not None:
        print("\n工具回执：")
        print(json.dumps(serialize_receipt(result.receipt), ensure_ascii=False, indent=2))


def print_receipt(agent: SupportAgent) -> None:
    if agent.last_receipt is None:
        print("当前会话还没有工具调用回执。")
        return
    print(json.dumps(serialize_receipt(agent.last_receipt), ensure_ascii=False, indent=2))


def print_sources(chat: RAGChat) -> None:
    if not chat.last_sources:
        print("当前会话还没有检索来源。")
        return
    for source in chat.last_sources:
        heading = " > ".join(source.heading_path)
        print(
            f"\n[{source.rank}] {source.document_title} — {heading}\n"
            f"chunk_id: {source.chunk_id}\n"
            f"来源: {source.source_url or '合成 SOP'}\n"
            f"正文:\n{source.text}"
        )


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "chat_cli.yaml",
    )
    parser.add_argument("--once", help="Ask one question and exit.")
    parser.add_argument(
        "--tenant",
        help="Verified mock tenant ID (T-1001 or T-1002).",
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8"))
    retriever = BM25SectionRetriever.from_jsonl(
        PROJECT_ROOT / "data" / "processed" / "chunks_v2.jsonl",
        candidate_k=int(config["candidate_k"]),
    )
    llm = OllamaClient(
        OllamaConfig(
            base_url=str(config["ollama_base_url"]),
            model=str(config["model"]),
            num_ctx=int(config["num_ctx"]),
            num_predict=int(config["num_predict"]),
            temperature=float(config["temperature"]),
            think=bool(config["think"]),
            timeout_seconds=int(config["request_timeout_seconds"]),
        )
    )
    try:
        version = llm.health()
    except OllamaError as error:
        print(error)
        return 1

    chat = RAGChat(
        retriever,
        llm,
        top_k=int(config["top_k"]),
        max_history_turns=int(config["max_history_turns"]),
        session_dir=PROJECT_ROOT / config["session_dir"],
    )
    tools = MockTicketTools(
        PROJECT_ROOT / "data" / "synthetic" / "mock" / "mock_tickets.json"
    )
    tenant_id = args.tenant
    if tenant_id is None:
        if args.once:
            print("非交互单次运行必须提供 --tenant T-1001 或 T-1002。")
            return 2
        tenant_id = input("请输入模拟租户编号（T-1001 或 T-1002）> ").strip()
    if not tools.verify_tenant(tenant_id):
        print("模拟租户不存在或身份核验失败。")
        return 2
    agent = SupportAgent(
        rag_chat=chat,
        tools=tools,
        verified_tenant_id=tenant_id,
    )

    if args.once:
        print(
            f"Ollama {version}，模型 {config['model']}，"
            f"模拟租户 {tenant_id}"
        )
        print_agent_answer(agent.handle(args.once))
        return 0

    print(
        f"本地客服 chatbot 已启动。Ollama {version}，"
        f"模型 {config['model']}，模拟租户 {tenant_id}。"
    )
    print(
        "命令：/sources 查看知识来源，/receipt 查看工具回执，"
        "/clear 清空会话，/exit 退出\n"
    )
    while True:
        try:
            question = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break
        if not question:
            continue
        if question in {"/exit", "/quit"}:
            print("已退出。")
            break
        if question == "/clear":
            chat.clear()
            print("会话历史已清空。")
            continue
        if question == "/sources":
            print_sources(chat)
            continue
        if question == "/receipt":
            print_receipt(agent)
            continue
        if question == "/help":
            print("命令：/sources /receipt /clear /exit")
            continue
        try:
            print("正在检索并生成本地回答……")
            print_agent_answer(agent.handle(question))
        except OllamaError as error:
            print(f"调用失败：{error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

