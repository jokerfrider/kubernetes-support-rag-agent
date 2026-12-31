"""Validate numeric evidence citations produced by the local answer model."""

from __future__ import annotations

from dataclasses import dataclass
import re


CITATION_BLOCK_RE = re.compile(r"\[([0-9,\s、-]+)\]")


@dataclass(frozen=True)
class CitationReport:
    cited_indices: tuple[int, ...]
    invalid_indices: tuple[int, ...]

    @property
    def has_citations(self) -> bool:
        return bool(self.cited_indices)

    @property
    def valid(self) -> bool:
        return self.has_citations and not self.invalid_indices


def extract_citations(text: str, *, evidence_count: int) -> CitationReport:
    cited: set[int] = set()
    for match in CITATION_BLOCK_RE.finditer(text):
        content = match.group(1).strip()
        if "-" in content:
            bounds = [part.strip() for part in content.split("-", 1)]
            if not all(part.isdigit() for part in bounds):
                continue
            start, end = (int(value) for value in bounds)
            if start <= end:
                cited.update(range(start, end + 1))
            continue
        for part in re.split(r"[,、\s]+", content):
            if part.isdigit():
                cited.add(int(part))
    invalid = tuple(index for index in sorted(cited) if not 1 <= index <= evidence_count)
    return CitationReport(
        cited_indices=tuple(sorted(cited)),
        invalid_indices=invalid,
    )

