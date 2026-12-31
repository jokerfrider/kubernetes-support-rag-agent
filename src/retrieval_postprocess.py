"""Deterministic post-processing of ranked retrieval candidates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.retrieval_metrics import document_section_key


@dataclass(frozen=True)
class DeduplicatedCandidate:
    document_index: int
    score: float
    original_rank: int


def deduplicate_sections(
    candidates: list[tuple[int, float]],
    chunks: list[dict[str, Any]],
) -> list[DeduplicatedCandidate]:
    """Keep only the first ranked chunk from each document-local section."""

    seen: set[str] = set()
    output: list[DeduplicatedCandidate] = []
    for original_rank, (document_index, score) in enumerate(candidates, start=1):
        chunk = chunks[document_index]
        key = document_section_key(chunk["doc_id"], chunk["section_id"])
        if key in seen:
            continue
        seen.add(key)
        output.append(
            DeduplicatedCandidate(
                document_index=document_index,
                score=score,
                original_rank=original_rank,
            )
        )
    return output

