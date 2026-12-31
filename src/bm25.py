"""Small dependency-free BM25 implementation used as a reproducible baseline."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Any, Iterable

from src.tokenizer import tokenize


@dataclass(frozen=True)
class BM25Config:
    k1: float = 1.5
    b: float = 0.75


class BM25Index:
    def __init__(self, documents: Iterable[str], config: BM25Config | None = None):
        self.config = config or BM25Config()
        self.documents = list(documents)
        self.term_frequencies: list[Counter[str]] = []
        self.lengths: list[int] = []

        document_frequency: Counter[str] = Counter()
        for document in self.documents:
            frequencies = Counter(tokenize(document))
            self.term_frequencies.append(frequencies)
            self.lengths.append(sum(frequencies.values()))
            document_frequency.update(frequencies.keys())

        self.document_count = len(self.documents)
        self.average_length = (
            sum(self.lengths) / self.document_count
            if self.document_count
            else 0.0
        )
        self.document_frequency = document_frequency
        self.idf = self._build_idf(document_frequency)

    def _build_idf(self, document_frequency: Counter[str]) -> dict[str, float]:
        idf: dict[str, float] = {}
        for term, frequency in document_frequency.items():
            numerator = self.document_count - frequency + 0.5
            denominator = frequency + 0.5
            idf[term] = math.log(1.0 + numerator / denominator)
        return idf

    def score(self, query: str, document_index: int) -> float:
        if document_index < 0 or document_index >= self.document_count:
            raise IndexError(document_index)
        if self.average_length == 0:
            return 0.0

        query_frequencies = Counter(tokenize(query))
        frequencies = self.term_frequencies[document_index]
        document_length = self.lengths[document_index]
        score = 0.0

        for term, query_frequency in query_frequencies.items():
            term_frequency = frequencies.get(term, 0)
            if term_frequency == 0:
                continue
            idf = self.idf.get(term, 0.0)
            normalization = (
                self.config.k1
                * (1.0 - self.config.b + self.config.b * document_length / self.average_length)
            )
            score += (
                query_frequency
                * idf
                * term_frequency
                * (self.config.k1 + 1.0)
                / (term_frequency + normalization)
            )

        return score

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        if top_k <= 0:
            return []
        scored = [
            (index, self.score(query, index))
            for index in range(self.document_count)
        ]
        scored = [(index, score) for index, score in scored if score > 0.0]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]


def serialize_result(result: tuple[int, float]) -> dict[str, Any]:
    index, score = result
    return {"document_index": index, "score": score}

