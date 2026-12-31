from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval_metrics import evaluate_retrieval  # noqa: E402
from src.retrieval_postprocess import deduplicate_sections  # noqa: E402


class RetrievalMetricTests(unittest.TestCase):
    def test_same_section_id_in_other_document_is_not_a_hit(self) -> None:
        questions = [
            {
                "id": "Q1",
                "gold_evidence": [
                    {"doc_id": "doc-a", "section_ids": ["section-0012"]}
                ],
            }
        ]
        results = [
            {
                "question_id": "Q1",
                "evaluated": True,
                "retrieved": [
                    {
                        "doc_id": "doc-b",
                        "section_id": "section-0012",
                    }
                ],
            }
        ]
        evaluation = evaluate_retrieval(results, questions)
        self.assertEqual(
            evaluation["summary"]["metrics"]["@1"]["section_hit_rate"],
            0.0,
        )

    def test_singular_section_id_is_supported(self) -> None:
        questions = [
            {
                "id": "Q1",
                "gold_evidence": [
                    {"doc_id": "doc-a", "section_id": "section-0001"}
                ],
            }
        ]
        results = [
            {
                "question_id": "Q1",
                "evaluated": True,
                "retrieved": [
                    {"doc_id": "doc-a", "section_id": "section-0001"}
                ],
            }
        ]
        evaluation = evaluate_retrieval(results, questions)
        self.assertEqual(
            evaluation["summary"]["metrics"]["@1"]["section_hit_rate"],
            1.0,
        )

    def test_section_deduplication_uses_document_plus_section_key(self) -> None:
        chunks = [
            {"doc_id": "doc-a", "section_id": "section-0001"},
            {"doc_id": "doc-a", "section_id": "section-0001"},
            {"doc_id": "doc-b", "section_id": "section-0001"},
        ]
        output = deduplicate_sections(
            [(0, 3.0), (1, 2.0), (2, 1.0)],
            chunks,
        )
        self.assertEqual(
            [(item.document_index, item.original_rank) for item in output],
            [(0, 1), (2, 3)],
        )


if __name__ == "__main__":
    unittest.main()

