from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rrf import reciprocal_rank_fusion  # noqa: E402


class RRFTests(unittest.TestCase):
    def test_item_in_both_rankings_is_promoted(self) -> None:
        fused = reciprocal_rank_fusion(
            {
                "bm25": ["a", "b", "c"],
                "dense": ["c", "a", "d"],
            },
            k=60,
        )
        self.assertEqual([item.item_id for item in fused[:2]], ["a", "c"])
        self.assertEqual(fused[0].component_ranks, {"bm25": 1, "dense": 2})

    def test_weights_affect_fusion(self) -> None:
        without_weights = reciprocal_rank_fusion(
            {"bm25": ["a"], "dense": ["b"]},
            k=60,
        )
        self.assertEqual(
            [item.item_id for item in without_weights],
            ["a", "b"],
        )
        weighted = reciprocal_rank_fusion(
            {"bm25": ["a"], "dense": ["b"]},
            k=60,
            weights={"bm25": 0.1, "dense": 2.0},
        )
        self.assertEqual(weighted[0].item_id, "b")

    def test_duplicate_from_component_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion({"bm25": ["a", "a"]})


if __name__ == "__main__":
    unittest.main()
