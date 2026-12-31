from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_bm25_context_prefix_ablation import index_text  # noqa: E402


class ContextPrefixModeTests(unittest.TestCase):
    chunk = {
        "document_title": "Deployment",
        "heading_path": ["Deployment 状态", "失败的 Deployment"],
        "text": "就绪探针失败可能导致上线停滞。",
    }

    def test_body_only_excludes_metadata(self) -> None:
        self.assertEqual(index_text(self.chunk, "body_only"), self.chunk["text"])

    def test_section_path_is_added(self) -> None:
        value = index_text(self.chunk, "section_path_body")
        self.assertIn("Deployment 状态 > 失败的 Deployment", value)
        self.assertNotIn("Deployment\nDeployment 状态", value)

    def test_title_and_section_path_are_added(self) -> None:
        value = index_text(self.chunk, "title_section_path_body")
        self.assertTrue(value.startswith("Deployment\nDeployment 状态"))


if __name__ == "__main__":
    unittest.main()
