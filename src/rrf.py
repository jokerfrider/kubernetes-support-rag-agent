"""Deterministic reciprocal-rank fusion for ranked identifier lists."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class FusedItem:
    item_id: str
    score: float
    component_ranks: dict[str, int]
    best_component_rank: int


def reciprocal_rank_fusion(
    rankings: Mapping[str, list[str]],
    *,
    k: int = 60,
    weights: Mapping[str, float] | None = None,
) -> list[FusedItem]:
    """Fuse rankings by weighted reciprocal rank, independent of raw scores."""

    if k < 0:
        raise ValueError("k must be non-negative")
    weights = weights or {}
    scores: dict[str, float] = {}
    component_ranks: dict[str, dict[str, int]] = {}

    for component, ranked_ids in rankings.items():
        weight = float(weights.get(component, 1.0))
        if weight < 0:
            raise ValueError("weights must be non-negative")
        seen: set[str] = set()
        for rank, item_id in enumerate(ranked_ids, start=1):
            if item_id in seen:
                raise ValueError(
                    f"duplicate item in {component} ranking: {item_id}"
                )
            seen.add(item_id)
            scores[item_id] = scores.get(item_id, 0.0) + weight / (k + rank)
            component_ranks.setdefault(item_id, {})[component] = rank

    fused = [
        FusedItem(
            item_id=item_id,
            score=score,
            component_ranks=dict(component_ranks[item_id]),
            best_component_rank=min(component_ranks[item_id].values()),
        )
        for item_id, score in scores.items()
    ]
    fused.sort(
        key=lambda item: (
            -item.score,
            item.best_component_rank,
            item.item_id,
        )
    )
    return fused

