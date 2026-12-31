"""Local FastAPI backend for the browser-based customer-support Agent."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import threading
import time
from typing import Any
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import yaml

from src.mock_tools import MockTicketTools, serialize_receipt
from src.ollama_client import OllamaClient, OllamaConfig, OllamaError
from src.rag_chat import RAGChat
from src.retriever import BM25SectionRetriever
from src.support_agent import AgentAnswer, SupportAgent


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEB_CONFIG = yaml.safe_load(
    (PROJECT_ROOT / "config" / "web.yaml").read_text(encoding="utf-8")
)
CHAT_CONFIG = yaml.safe_load(
    (PROJECT_ROOT / WEB_CONFIG["chat_config"]).read_text(encoding="utf-8")
)
WEB_DIR = PROJECT_ROOT / "web"


class CreateSessionRequest(BaseModel):
    tenant_id: str = Field(min_length=1, max_length=32)


class ChatRequest(BaseModel):
    message: str = Field(
        min_length=1,
        max_length=int(WEB_CONFIG["max_message_chars"]),
    )


@dataclass
class SessionState:
    session_id: str
    tenant_id: str
    agent: SupportAgent
    lock: threading.Lock


app = FastAPI(
    title="Local Kubernetes Support Agent",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url=None,
)

retriever = BM25SectionRetriever.from_jsonl(
    PROJECT_ROOT / "data" / "processed" / "chunks_v2.jsonl",
    candidate_k=int(CHAT_CONFIG["candidate_k"]),
)
tools = MockTicketTools(
    PROJECT_ROOT / "data" / "synthetic" / "mock" / "mock_tickets.json"
)
llm = OllamaClient(
    OllamaConfig(
        base_url=str(CHAT_CONFIG["ollama_base_url"]),
        model=str(CHAT_CONFIG["model"]),
        num_ctx=int(CHAT_CONFIG["num_ctx"]),
        num_predict=int(CHAT_CONFIG["num_predict"]),
        temperature=float(CHAT_CONFIG["temperature"]),
        think=bool(CHAT_CONFIG["think"]),
        timeout_seconds=int(CHAT_CONFIG["request_timeout_seconds"]),
    )
)
sessions: dict[str, SessionState] = {}
sessions_lock = threading.Lock()


def _serialize_sources(answer: AgentAnswer) -> list[dict[str, Any]]:
    if answer.rag_answer is None:
        return []
    return [
        {
            "rank": source.rank,
            "score": source.score,
            "chunk_id": source.chunk_id,
            "doc_id": source.doc_id,
            "section_id": source.section_id,
            "document_title": source.document_title,
            "heading_path": list(source.heading_path),
            "source_url": source.source_url,
            "text": source.text,
        }
        for source in answer.rag_answer.sources
    ]


def _serialize_agent_answer(answer: AgentAnswer, elapsed_ms: float) -> dict[str, Any]:
    rag = answer.rag_answer
    return {
        "route": answer.route,
        "answer": answer.answer,
        "refused": answer.refusal,
        "handoff": answer.handoff,
        "verification": asdict(answer.verification),
        "receipt": serialize_receipt(answer.receipt),
        "sources": _serialize_sources(answer),
        "citations": (
            {
                "cited_indices": list(rag.citations.cited_indices),
                "invalid_indices": list(rag.citations.invalid_indices),
                "valid": rag.citations.valid,
            }
            if rag is not None
            else None
        ),
        "citation_warning": rag.citation_warning if rag is not None else None,
        "format_warning": rag.format_warning if rag is not None else None,
        "retrieval_query": rag.retrieval_query if rag is not None else None,
        "elapsed_ms": round(elapsed_ms, 3),
    }


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    try:
        version = llm.health()
        available = True
        error = None
    except OllamaError as exc:
        version = None
        available = False
        error = str(exc)
    return {
        "status": "ok" if available else "degraded",
        "ollama_available": available,
        "ollama_version": version,
        "model": llm.config.model,
        "mock_tenants": sorted(tools.known_tenants),
        "error": error,
    }


@app.post("/api/sessions")
def create_session(payload: CreateSessionRequest) -> dict[str, Any]:
    tenant_id = payload.tenant_id.strip().upper()
    if not tools.verify_tenant(tenant_id):
        raise HTTPException(
            status_code=400,
            detail="模拟租户不存在或身份核验失败。",
        )
    with sessions_lock:
        if len(sessions) >= int(WEB_CONFIG["max_sessions"]):
            raise HTTPException(
                status_code=429,
                detail="本地会话数量达到上限，请重启服务。",
            )
        session_id = uuid.uuid4().hex
        rag_chat = RAGChat(
            retriever,
            llm,
            top_k=int(CHAT_CONFIG["top_k"]),
            max_history_turns=int(CHAT_CONFIG["max_history_turns"]),
            session_dir=(
                PROJECT_ROOT
                / CHAT_CONFIG["session_dir"]
                / "web"
                / session_id
            ),
        )
        agent = SupportAgent(
            rag_chat=rag_chat,
            tools=tools,
            verified_tenant_id=tenant_id,
        )
        sessions[session_id] = SessionState(
            session_id=session_id,
            tenant_id=tenant_id,
            agent=agent,
            lock=threading.Lock(),
        )
    return {
        "session_id": session_id,
        "tenant_id": tenant_id,
        "identity_mode": "mock",
        "model": llm.config.model,
    }


@app.post("/api/sessions/{session_id}/chat")
def chat(session_id: str, payload: ChatRequest) -> dict[str, Any]:
    state = _get_session(session_id)
    started = time.perf_counter()
    with state.lock:
        try:
            answer = state.agent.handle(payload.message.strip())
        except OllamaError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        "session_id": session_id,
        "tenant_id": state.tenant_id,
        **_serialize_agent_answer(answer, elapsed_ms),
    }


@app.get("/api/sessions/{session_id}/history")
def history(session_id: str) -> dict[str, Any]:
    state = _get_session(session_id)
    return {
        "session_id": session_id,
        "tenant_id": state.tenant_id,
        "turns": state.agent.rag_chat.turns,
    }


@app.post("/api/sessions/{session_id}/clear")
def clear_session(session_id: str) -> dict[str, Any]:
    state = _get_session(session_id)
    with state.lock:
        state.agent.rag_chat.clear()
    return {"session_id": session_id, "cleared": True}


def _get_session(session_id: str) -> SessionState:
    with sessions_lock:
        state = sessions.get(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="会话不存在或已失效。")
    return state

