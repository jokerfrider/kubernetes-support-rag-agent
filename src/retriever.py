"""BM25 retriever with document-local section diversification."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from src.bm25 import BM25Config, BM25Index
from src.retrieval_postprocess import deduplicate_sections


@dataclass(frozen=True)
class RetrievedEvidence:
    rank: int
    score: float
    original_rank: int
    chunk_id: str
    doc_id: str
    section_id: str
    document_title: str
    heading_path: tuple[str, ...]
    source_url: str | None
    text: str


class BM25SectionRetriever:
    def __init__(
        self,
        chunks: list[dict[str, Any]],
        *,
        candidate_k: int = 20,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.chunks = chunks
        self.candidate_k = candidate_k
        self.index = BM25Index(
            (chunk["search_text"] for chunk in chunks),
            BM25Config(k1=k1, b=b),
        )

    @classmethod
    def from_jsonl(
        cls,
        path: str | Path,
        *,
        candidate_k: int = 20,
    ) -> "BM25SectionRetriever":
        source = Path(path).resolve()
        chunks = [
            json.loads(line)
            for line in source.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return cls(chunks, candidate_k=candidate_k)

    def search(self, query: str, *, top_k: int = 5) -> list[RetrievedEvidence]:
        raw = self.index.search(
            query,
            top_k=max(self.candidate_k, top_k),
        )
        diversified = deduplicate_sections(raw, self.chunks)[:top_k]
        results: list[RetrievedEvidence] = []
        for rank, candidate in enumerate(diversified, start=1):
            chunk = self.chunks[candidate.document_index]
            results.append(
                RetrievedEvidence(
                    rank=rank,
                    score=candidate.score,
                    original_rank=candidate.original_rank,
                    chunk_id=chunk["chunk_id"],
                    doc_id=chunk["doc_id"],
                    section_id=chunk["section_id"],
                    document_title=chunk["document_title"],
                    heading_path=tuple(chunk["heading_path"]),
                    source_url=chunk.get("source_url"),
                    text=chunk["text"],
                )
            )
        return results

