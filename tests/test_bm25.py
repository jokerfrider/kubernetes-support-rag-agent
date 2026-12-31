from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bm25 import BM25Index  # noqa: E402
from src.tokenizer import tokenize  # noqa: E402


class BM25Tests(unittest.TestCase):
    def test_chinese_tokenizer_emits_unigrams_and_bigrams(self) -> None:
        tokens = tokenize("网络策略")
        self.assertIn("han:网", tokens)
        self.assertIn("han:网络", tokens)
        self.assertIn("han:络策", tokens)

    def test_camel_case_identifier_is_split(self) -> None:
        tokens = tokenize("NetworkPolicy")
        self.assertIn("word:networkpolicy", tokens)
        self.assertIn("word:network", tokens)
        self.assertIn("word:policy", tokens)

    def test_relevant_document_ranks_first(self) -> None:
        index = BM25Index(
            [
                "Service 通过 selector 匹配带有相应标签的 Pod。",
                "emptyDir 卷在 Pod 分配到节点时创建。",
            ]
        )
        results = index.search("Service 如何匹配 Pod 标签 selector？", top_k=2)
        self.assertTrue(results)
        self.assertEqual(results[0][0], 0)

    def test_empty_query_returns_no_results(self) -> None:
        index = BM25Index(["文档"])
        self.assertEqual(index.search("", top_k=5), [])


if __name__ == "__main__":
    unittest.main()

