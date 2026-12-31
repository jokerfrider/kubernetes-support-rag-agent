"""Offline lexical expansion inspired by SAG2, without its JEV oracle."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
import unicodedata
from typing import Any

import jieba

from src.bm25 import BM25Index
from src.retrieval_metrics import document_section_key
from src.tokenizer import tokenize


STOPWORDS = {
    "的", "了", "是", "在", "和", "与", "或", "哪", "什么", "哪些", "如何",
    "怎么", "为什么", "是否", "这", "那", "一个", "一种", "请", "我", "你",
    "他", "它", "吗", "呢", "吧", "可以", "需要", "使用",
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or",
    "is", "are", "was", "were", "be", "by", "with", "from", "which", "what",
    "who", "how", "when", "where", "does", "do", "did", "that", "this", "it",
}
ASCII_TERM_RE = re.compile(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*")
HAS_CONTENT_RE = re.compile(r"[A-Za-z0-9\u3400-\u4dbf\u4e00-\u9fff]")


@dataclass(frozen=True)
class ExpansionTerm:
    token: str
    display_term: str
    score: float
    term_frequency: int
    document_frequency: int
    query_context: float
    seed_weight: float
    seed_chunk_id: str


def _display_term(token: str) -> str:
    return token.split(":", 1)[1]


def expansion_words(text: str) -> list[str]:
    """Use dictionary segmentation plus technical identifiers for local expansion."""

    normalized = unicodedata.normalize("NFKC", text)
    words: list[str] = []
    for raw_word in jieba.cut(normalized, cut_all=False, HMM=True):
        word = raw_word.strip()
        if not word or not HAS_CONTENT_RE.search(word):
            continue
        if word.casefold() in STOPWORDS:
            continue
        if word.isascii():
            for match in ASCII_TERM_RE.findall(word):
                if len(match) >= 2:
                    words.append(match)
                for part in re.split(r"[._-]+", match):
                    if len(part) >= 2 and part.casefold() not in STOPWORDS:
                        words.append(part)
        elif len(word) >= 2:
            words.append(word)
    return words


def _unique_section_candidates(
    candidates: list[tuple[int, float]],
    chunks: list[dict[str, Any]],
    limit: int,
) -> list[tuple[int, float]]:
    seen: set[str] = set()
    output: list[tuple[int, float]] = []
    for index, score in candidates:
        chunk = chunks[index]
        key = document_section_key(chunk["doc_id"], chunk["section_id"])
        if key in seen:
            continue
        seen.add(key)
        output.append((index, score))
        if len(output) >= limit:
            break
    return output


def select_expansion_terms(
    index: BM25Index,
    chunks: list[dict[str, Any]],
    query: str,
    seeds: list[tuple[int, float]],
    *,
    limit: int = 20,
) -> list[ExpansionTerm]:
    """Approximate SAG2 term selection using lexical statistics and BM25 seed scores."""

    query_tokens = set(tokenize(query))
    query_words = {word.casefold() for word in expansion_words(query)}
    max_seed_score = max((score for _, score in seeds), default=0.0)
    best_term: dict[str, ExpansionTerm] = {}

    for document_index, seed_score in seeds:
        seed_weight = (
            0.5 + 0.5 * seed_score / max_seed_score
            if max_seed_score > 0
            else 1.0
        )
        seed_words = expansion_words(chunks[document_index]["text"])
        counts = Counter(seed_words)
        seed_query_words = {
            word.casefold() for word in seed_words
        } & query_words
        query_context = float(len(seed_query_words))

        for display_term, frequency in counts.items():
            lookup = display_term.casefold()
            if lookup in query_words:
                continue
            if lookup in STOPWORDS:
                continue
            term_tokens = tokenize(display_term)
            if not term_tokens:
                continue
            document_frequency = sum(
                1
                for frequencies in index.term_frequencies
                if any(token in frequencies for token in term_tokens)
            )
            if document_frequency == 0:
                continue
            idf = math.log(
                1
                + (index.document_count - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )
            score = (
                (1.0 + math.log(frequency))
                * idf
                * (1.0 + 0.1 * query_context)
                * seed_weight
            )
            existing = best_term.get(lookup)
            if existing is None or score > existing.score:
                best_term[lookup] = ExpansionTerm(
                    token=display_term,
                    display_term=display_term,
                    score=score,
                    term_frequency=frequency,
                    document_frequency=document_frequency,
                    query_context=query_context,
                    seed_weight=seed_weight,
                    seed_chunk_id=chunks[document_index]["chunk_id"],
                )

    return sorted(best_term.values(), key=lambda item: (-item.score, item.token))[
        :limit
    ]


def search_single_token(
    index: BM25Index,
    word: str,
    *,
    top_k: int,
) -> list[tuple[int, float]]:
    return index.search(word, top_k=top_k)


def interleave_rankings(
    rankings: list[list[tuple[int, float]]],
    *,
    limit: int,
) -> list[tuple[int, float, int, str]]:
    """Round-robin interleave term result lists and remove duplicate documents."""

    seen: set[int] = set()
    output: list[tuple[int, float, int, str]] = []
    rank = 0
    while len(output) < limit:
        added = False
        for term, ranking in rankings:
            if rank >= len(ranking):
                continue
            document_index, score = ranking[rank]
            if document_index in seen:
                continue
            seen.add(document_index)
            output.append((document_index, score, rank, term))
            added = True
            if len(output) >= limit:
                break
        if not added and all(rank >= len(ranking) for _, ranking in rankings):
            break
        rank += 1
    return output


def sag2_like_search(
    index: BM25Index,
    chunks: list[dict[str, Any]],
    query: str,
    *,
    candidate_k: int = 100,
    seed_k: int = 10,
    expansion_term_limit: int = 20,
    result_k: int = 10,
    rrf_k: int = 60,
    expansion_weight: float = 0.5,
    protection_top_k: int = 5,
    max_hops: int = 2,
) -> dict[str, Any]:
    baseline = _unique_section_candidates(
        index.search(query, top_k=candidate_k),
        chunks,
        candidate_k,
    )
    original_rank = {
        document_index: rank
        for rank, (document_index, _) in enumerate(baseline, start=1)
    }
    expansion_rank: dict[int, tuple[int, str]] = {}
    frontier = baseline[:seed_k]
    expanded_seed_ids: set[int] = set()
    trace: list[dict[str, Any]] = []

    for hop in range(1, max_hops + 1):
        terms = select_expansion_terms(
            index,
            chunks,
            query,
            frontier,
            limit=expansion_term_limit,
        )
        if not terms:
            break
        term_rankings = [
            (
                term.display_term,
                search_single_token(index, term.token, top_k=candidate_k),
            )
            for term in terms
        ]
        interleaved = interleave_rankings(
            term_rankings,
            limit=candidate_k,
        )
        for rank, (document_index, _, _, _) in enumerate(interleaved, start=1):
            existing = expansion_rank.get(document_index)
            if existing is None or rank < existing[0]:
                expansion_rank[document_index] = (rank, hop)

        expanded_seed_ids.update(document_index for document_index, _ in frontier)
        frontier = [
            item
            for item in _merged_candidates(
                baseline,
                expansion_rank,
                chunks,
                rrf_k=rrf_k,
                expansion_weight=expansion_weight,
            )
            if item[0] not in expanded_seed_ids
        ][:seed_k]
        trace.append(
            {
                "hop": hop,
                "terms": [
                    {
                        "term": term.display_term,
                        "score": round(term.score, 6),
                        "df": term.document_frequency,
                        "seed_chunk_id": term.seed_chunk_id,
                    }
                    for term in terms
                ],
                "interleaved_candidates": len(interleaved),
            }
        )

    ranked = _merged_candidates(
        baseline,
        expansion_rank,
        chunks,
        rrf_k=rrf_k,
        expansion_weight=expansion_weight,
    )
    protected = baseline[:protection_top_k]
    final_pool: list[int] = [index for index, _ in protected]
    final_pool.extend(index for index, _ in ranked)
    final_candidates = _unique_section_candidates(
        [(index, 0.0) for index in final_pool],
        chunks,
        result_k,
    )

    return {
        "baseline": baseline,
        "final": final_candidates,
        "original_rank": original_rank,
        "expansion_rank": expansion_rank,
        "trace": trace,
        "algorithm": "sag2-like-local-no-jev",
    }


def _merged_candidates(
    baseline: list[tuple[int, float]],
    expansion_rank: dict[int, tuple[int, str]],
    chunks: list[dict[str, Any]],
    *,
    rrf_k: int,
    expansion_weight: float,
) -> list[tuple[int, float]]:
    original_scores = {
        document_index: 1.0 / (rrf_k + rank)
        for rank, (document_index, _) in enumerate(baseline, start=1)
    }
    merged_scores: dict[int, float] = dict(original_scores)
    for document_index, (rank, _) in expansion_rank.items():
        merged_scores[document_index] = merged_scores.get(document_index, 0.0) + (
            expansion_weight / (rrf_k + rank)
        )
    return sorted(
        (
            (document_index, score)
            for document_index, score in merged_scores.items()
        ),
        key=lambda item: (
            -item[1],
            chunks[item[0]]["chunk_id"],
        ),
    )

