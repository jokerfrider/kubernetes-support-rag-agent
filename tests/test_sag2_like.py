from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bm25 import BM25Index  # noqa: E402
from src.sag2_like import sag2_like_search, select_expansion_terms  # noqa: E402


class SAG2LikeTests(unittest.TestCase):
    chunks = [
        {
            "chunk_id": "a",
            "doc_id": "d1",
            "section_id": "s1",
            "search_text": "Service selector 选择 Pod。",
            "text": "Service selector 选择带有 app=web 标签的 Pod。",
        },
        {
            "chunk_id": "b",
            "doc_id": "d1",
            "section_id": "s2",
            "search_text": "EndpointSlice 保存后端地址。",
            "text": "Service 的端点由 EndpointSlice 保存。",
        },
        {
            "chunk_id": "c",
            "doc_id": "d2",
            "section_id": "s1",
            "search_text": "NetworkPolicy 控制流量。",
            "text": "NetworkPolicy 控制 ingress 和 egress 流量。",
        },
    ]

    def test_expansion_terms_are_not_original_query_terms(self) -> None:
        index = BM25Index(c["search_text"] for c in self.chunks)
        seeds = index.search("Service selector", top_k=1)
        terms = select_expansion_terms(
            index,
            self.chunks,
            "Service selector",
            seeds,
            limit=10,
        )
        self.assertTrue(terms)
        self.assertFalse(
            any(term.display_term in {"service", "selector"} for term in terms)
        )

    def test_zero_hops_returns_baseline_sections(self) -> None:
        index = BM25Index(c["search_text"] for c in self.chunks)
        result = sag2_like_search(
            index,
            self.chunks,
            "Service selector",
            candidate_k=3,
            seed_k=2,
            expansion_term_limit=5,
            result_k=2,
            max_hops=0,
        )
        self.assertEqual(result["algorithm"], "sag2-like-local-no-jev")
        self.assertTrue(result["final"])
        self.assertEqual(result["trace"], [])


if __name__ == "__main__":
    unittest.main()
