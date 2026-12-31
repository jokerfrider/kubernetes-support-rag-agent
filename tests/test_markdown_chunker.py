from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.markdown_chunker import (  # noqa: E402
    chunk_document,
    clean_markdown,
    extract_sections,
    strip_frontmatter,
)


class MarkdownChunkerTests(unittest.TestCase):
    def test_frontmatter_and_html_comments_are_removed(self) -> None:
        frontmatter, body = strip_frontmatter(
            "---\ntitle: Example\nsynthetic: true\n---\n\n正文"
        )
        self.assertEqual(frontmatter["title"], "Example")
        cleaned = clean_markdown("<!-- English duplicate -->\n## 中文标题\n正文")
        self.assertNotIn("English duplicate", cleaned)
        self.assertIn("中文标题", body + cleaned)

    def test_consecutive_bilingual_headings_collapse_to_chinese_section(self) -> None:
        sections = extract_sections(
            "## What is a Pod?\n## 什么是 Pod？ {#what-is-a-pod}\nPod 内容"
        )
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0].heading, "什么是 Pod？")
        self.assertEqual(sections[0].anchor, "what-is-a-pod")

    def test_heading_inside_code_fence_is_content(self) -> None:
        sections = extract_sections(
            "## 配置\n```yaml\n# not a heading\nkind: Pod\n```"
        )
        self.assertEqual(len(sections), 1)
        self.assertIn("# not a heading", sections[0].text)

    def test_hugo_tab_content_is_treated_as_code_not_markdown_headings(self) -> None:
        cleaned = clean_markdown(
            '{{< tab name="Linux" codelang="yaml" >}}\n'
            "# 代码注释\nkind: Pod\n{{< /tab >}}"
        )
        sections = extract_sections(cleaned)
        self.assertEqual(len(sections), 1)
        self.assertIn("# 代码注释", sections[0].text)

    def test_chunk_ids_are_deterministic_and_bounded(self) -> None:
        text = "---\nid: demo\n---\n## 标题\n" + ("这是一个句子。" * 300)
        kwargs = {
            "doc_id": "demo",
            "title": "示例",
            "source_metadata": {"license": "CC-BY-4.0"},
            "max_chars": 400,
            "overlap_chars": 50,
        }
        first = chunk_document(text, **kwargs)
        second = chunk_document(text, **kwargs)
        self.assertEqual(first, second)
        self.assertGreater(len(first), 1)
        self.assertTrue(all(chunk["char_count"] <= 400 for chunk in first))
        self.assertEqual(len({chunk["chunk_id"] for chunk in first}), len(first))

    def test_duplicate_anchors_receive_deterministic_occurrence_ids(self) -> None:
        text = (
            "## Service\n### A/AAAA 记录 {#a-aaaa-records}\nService 内容\n"
            "## Pod\n### A/AAAA 记录 {#a-aaaa-records}\nPod 内容"
        )
        rows = chunk_document(
            text,
            doc_id="dns-demo",
            title="DNS",
            source_metadata={"license": "CC-BY-4.0"},
            max_chars=400,
            overlap_chars=50,
        )
        self.assertEqual(
            [row["section_id"] for row in rows],
            [
                "a-aaaa-records--occurrence-01",
                "a-aaaa-records--occurrence-02",
            ],
        )


if __name__ == "__main__":
    unittest.main()

