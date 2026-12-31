from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.citation_check import extract_citations  # noqa: E402
from src.rag_chat import RAGChat, REFUSAL_PREFIX  # noqa: E402
from src.retriever import RetrievedEvidence  # noqa: E402


class FakeRetriever:
    def __init__(self, results):
        self.results = results
        self.queries = []

    def search(self, query: str, *, top_k: int = 5):
        self.queries.append(query)
        return self.results[:top_k]


class FakeLLM:
    def __init__(self, answer: str):
        self.answer = answer
        self.messages = None
        self.config = SimpleNamespace(model="fake")

    def chat(self, messages):
        self.messages = messages
        return self.answer


def evidence(rank: int = 1) -> RetrievedEvidence:
    return RetrievedEvidence(
        rank=rank,
        score=10.0,
        original_rank=rank,
        chunk_id="doc::section::001",
        doc_id="doc",
        section_id="section",
        document_title="Service",
        heading_path=("定义 Service",),
        source_url="https://example.test",
        text="Service 通过 selector 匹配 Pod。",
    )


class RAGChatTests(unittest.TestCase):
    def test_citation_extraction_supports_ranges(self) -> None:
        report = extract_citations("依据见 [1][2-4]。", evidence_count=4)
        self.assertEqual(report.cited_indices, (1, 2, 3, 4))
        self.assertTrue(report.valid)

    def test_rag_chat_sends_numbered_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            llm = FakeLLM("Service 通过 selector 匹配 Pod。[1]")
            chat = RAGChat(
                FakeRetriever([evidence()]),
                llm,
                session_dir=temporary,
            )
            result = chat.ask("Service 如何选择 Pod？")
            self.assertTrue(result.citations.valid)
            self.assertIn("<evidence index=\"1\">", llm.messages[-1]["content"])
            self.assertIn("Service 通过 selector 匹配 Pod。[1]", result.answer)

    def test_structured_citations_are_added_when_inline_markers_are_missing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            llm = FakeLLM(
                '{"sufficient": true, "answer": "Service 通过 selector 匹配 Pod。", '
                '"citations": [1]}'
            )
            chat = RAGChat(
                FakeRetriever([evidence()]),
                llm,
                session_dir=temporary,
            )
            result = chat.ask("Service 如何选择 Pod？")
            self.assertEqual(result.answer, "Service 通过 selector 匹配 Pod。 [1]")
            self.assertTrue(result.citations.valid)

    def test_no_evidence_returns_refusal_without_llm(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            llm = FakeLLM("should not run")
            chat = RAGChat(
                FakeRetriever([]),
                llm,
                session_dir=temporary,
            )
            result = chat.ask("价格是多少？")
            self.assertTrue(result.refused)
            self.assertTrue(result.answer.startswith(REFUSAL_PREFIX))
            self.assertIsNone(llm.messages)

    def test_short_follow_up_uses_previous_question_for_retrieval(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            retriever = FakeRetriever([evidence()])
            chat = RAGChat(
                retriever,
                FakeLLM("无法从当前知识库确认，建议人工核实。"),
                session_dir=temporary,
            )
            chat.ask("Service 如何选择 Pod？")
            chat.ask("那命名空间呢？")
            self.assertIn("Service 如何选择 Pod", retriever.queries[-1])
            self.assertIn("那命名空间呢", retriever.queries[-1])


if __name__ == "__main__":
    unittest.main()
