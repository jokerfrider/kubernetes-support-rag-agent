"""Heading-aware Markdown cleaning and deterministic chunking."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import re
from typing import Any

import yaml


HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)\s*$")
EXPLICIT_ANCHOR_RE = re.compile(r"\s*\[#([A-Za-z0-9_.:-]+)\]\s*$")
ATX_ANCHOR_RE = re.compile(r"\s*\{#([A-Za-z0-9_.:-]+)\}\s*$")
COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
GLOSSARY_SHORTCODE_RE = re.compile(
    r"\{\{<\s*glossary_tooltip\b[^>]*?\btext=\"([^\"]+)\"[^>]*?>\}\}",
    re.DOTALL,
)
TAB_OPEN_RE = re.compile(r"\{\{<\s*tab\b([^>]*)>\}\}", re.DOTALL)
TAB_CLOSE_RE = re.compile(r"\{\{<\s*/tab\s*>\}\}", re.DOTALL)
CODE_LANG_RE = re.compile(r'\bcodelang="([^"]+)"')
ANGLE_SHORTCODE_RE = re.compile(r"\{\{<.*?>\}\}", re.DOTALL)
PERCENT_SHORTCODE_RE = re.compile(r"\{\{%.*?%\}\}", re.DOTALL)
BLANK_LINES_RE = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)+")


@dataclass(frozen=True)
class Section:
    order: int
    heading_path: tuple[str, ...]
    heading: str
    heading_level: int
    anchor: str | None
    text: str


def strip_frontmatter(markdown: str) -> tuple[dict[str, Any], str]:
    """Return parsed YAML front matter and the remaining Markdown body."""

    lines = markdown.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return {}, markdown

    for index in range(1, len(lines)):
        if lines[index].strip() != "---":
            continue
        raw_frontmatter = "".join(lines[1:index])
        body = "".join(lines[index + 1 :])
        try:
            parsed = yaml.safe_load(raw_frontmatter) or {}
        except yaml.YAMLError:
            parsed = {}
        return parsed if isinstance(parsed, dict) else {}, body

    return {}, markdown


def clean_markdown(markdown: str) -> str:
    """Remove generator-only material while preserving readable document text."""

    text = markdown.replace("\r\n", "\n").replace("\r", "\n")
    text = COMMENT_RE.sub("", text)
    text = GLOSSARY_SHORTCODE_RE.sub(lambda match: match.group(1), text)
    text = TAB_OPEN_RE.sub(
        lambda match: "\n```"
        + (
            (CODE_LANG_RE.search(match.group(1)) or [None, "text"])[1]
            if CODE_LANG_RE.search(match.group(1))
            else "text"
        )
        + "\n",
        text,
    )
    text = TAB_CLOSE_RE.sub("\n```\n", text)
    text = ANGLE_SHORTCODE_RE.sub("", text)
    text = PERCENT_SHORTCODE_RE.sub("", text)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    text = BLANK_LINES_RE.sub("\n\n", text)
    return text.strip()


def _parse_heading(line: str) -> tuple[int, str, str | None] | None:
    match = HEADING_RE.match(line.strip())
    if not match:
        return None

    level = len(match.group(1))
    title = match.group(2)
    anchor: str | None = None

    for pattern in (ATX_ANCHOR_RE, EXPLICIT_ANCHOR_RE):
        anchor_match = pattern.search(title)
        if anchor_match:
            anchor = anchor_match.group(1)
            title = title[: anchor_match.start()]
            break

    title = re.sub(r"\s+", " ", title).strip().strip("#").strip()
    if not title:
        return None
    return level, title, anchor


def _is_fence_marker(line: str) -> str | None:
    stripped = line.lstrip()
    if stripped.startswith("```"):
        return "```"
    if stripped.startswith("~~~"):
        return "~~~"
    return None


def extract_sections(clean_text: str) -> list[Section]:
    """Split Markdown into sections without treating code comments as headings."""

    sections: list[Section] = []
    heading_stack: list[tuple[int, str, str | None]] = []
    heading_path: tuple[str, ...] = ("文档概述",)
    current_heading = "文档概述"
    current_level = 0
    current_anchor: str | None = None
    buffer: list[str] = []
    fence_marker: str | None = None

    def flush() -> None:
        nonlocal buffer
        text = "\n".join(buffer).strip()
        buffer = []
        if not text:
            return
        sections.append(
            Section(
                order=len(sections) + 1,
                heading_path=heading_path,
                heading=current_heading,
                heading_level=current_level,
                anchor=current_anchor,
                text=text,
            )
        )

    for line in clean_text.splitlines():
        marker = _is_fence_marker(line)
        if fence_marker is None and marker:
            fence_marker = marker
            buffer.append(line)
            continue
        if fence_marker is not None:
            buffer.append(line)
            if marker == fence_marker and line.lstrip().startswith(fence_marker):
                fence_marker = None
            continue

        heading = _parse_heading(line)
        if heading is None:
            buffer.append(line)
            continue

        flush()
        level, title, anchor = heading
        while heading_stack and heading_stack[-1][0] >= level:
            heading_stack.pop()
        heading_stack.append((level, title, anchor))

        heading_path = tuple(item[1] for item in heading_stack)
        current_heading = title
        current_level = level
        current_anchor = anchor

    flush()
    return sections


def _split_long_text(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    pieces: list[str] = []
    paragraphs = [part.strip() for part in re.split(r"\n{2,}", text) if part.strip()]
    for paragraph in paragraphs:
        if len(paragraph) <= max_chars:
            pieces.append(paragraph)
            continue

        sentences = [
            part.strip()
            for part in re.split(r"(?<=[。！？.!?；;])\s+|\n+", paragraph)
            if part.strip()
        ]
        if not sentences:
            sentences = [paragraph]

        current = ""
        for sentence in sentences:
            if len(sentence) > max_chars:
                if current:
                    pieces.append(current)
                    current = ""
                pieces.extend(
                    sentence[start : start + max_chars]
                    for start in range(0, len(sentence), max_chars)
                )
                continue

            candidate = sentence if not current else f"{current} {sentence}"
            if len(candidate) <= max_chars:
                current = candidate
            else:
                pieces.append(current)
                current = sentence

        if current:
            pieces.append(current)

    return pieces


def split_text(text: str, max_chars: int = 800, overlap_chars: int = 100) -> list[str]:
    """Split one section into paragraph-aware chunks with optional character overlap."""

    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be between 0 and max_chars")

    normalized = text.strip()
    if not normalized:
        return []
    if len(normalized) <= max_chars:
        return [normalized]

    pieces = _split_long_text(normalized, max_chars)
    chunks: list[str] = []
    current = ""

    for piece in pieces:
        if not current:
            current = piece
            continue

        separator = "\n\n"
        if len(current) + len(separator) + len(piece) <= max_chars:
            current = f"{current}{separator}{piece}"
            continue

        chunks.append(current)
        overlap = current[-overlap_chars:] if overlap_chars else ""
        overlap = overlap.lstrip()
        max_piece_length = max_chars - len(overlap) - (len(separator) if overlap else 0)
        if len(piece) > max_piece_length:
            overlap = ""
        current = f"{overlap}{separator}{piece}" if overlap else piece

    if current:
        chunks.append(current)

    return chunks


def chunk_document(
    markdown: str,
    *,
    doc_id: str,
    title: str,
    source_metadata: dict[str, Any],
    min_chars: int = 1,
    max_chars: int = 800,
    overlap_chars: int = 100,
) -> list[dict[str, Any]]:
    """Create deterministic chunk records for one document."""

    _, body = strip_frontmatter(markdown)
    cleaned = clean_markdown(body)
    sections = extract_sections(cleaned)
    records: list[dict[str, Any]] = []
    anchor_totals = Counter(
        section.anchor for section in sections if section.anchor is not None
    )
    anchor_occurrences: Counter[str] = Counter()

    for section in sections:
        if section.anchor:
            anchor_occurrences[section.anchor] += 1
            if anchor_totals[section.anchor] > 1:
                section_id = (
                    f"{section.anchor}--occurrence-"
                    f"{anchor_occurrences[section.anchor]:02d}"
                )
            else:
                section_id = section.anchor
        else:
            section_id = f"section-{section.order:04d}"
        pieces = split_text(
            section.text,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        )
        pieces = [piece for piece in pieces if len(piece.strip()) >= min_chars]
        for index, text in enumerate(pieces, start=1):
            chunk_id = f"{doc_id}::{section_id}::{index:03d}"
            heading_path = " > ".join(section.heading_path)
            records.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "document_title": title,
                    "source_path": source_metadata.get("source_path"),
                    "source_url": source_metadata.get("source_url"),
                    "pinned_commit": source_metadata.get("pinned_commit"),
                    "license": source_metadata.get("license"),
                    "synthetic": bool(source_metadata.get("synthetic", False)),
                    "section_id": section_id,
                    "section_order": section.order,
                    "heading_path": list(section.heading_path),
                    "heading": section.heading,
                    "heading_level": section.heading_level,
                    "anchor": section.anchor,
                    "chunk_index": index,
                    "chunk_count": len(pieces),
                    "char_count": len(text),
                    "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    "search_text": f"{heading_path}\n\n{text}",
                    "text": text,
                }
            )

    return records

