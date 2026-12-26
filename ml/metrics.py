"""Ranking-quality metrics for implicit-feedback recommendation."""

from __future__ import annotations

import math
from typing import Iterable


def ranking_metrics(recommendations: Iterable[int], relevant: Iterable[int], k: int = 10) -> dict[str, float]:
    """Binary relevance at K; denominator for AP@K is min(K, relevant count)."""
    if k < 1:
        raise ValueError("k must be positive")
    ranked = list(recommendations)[:k]
    truth = set(relevant)
    if not truth or len(set(ranked)) != len(ranked):
        raise ValueError("Relevance cannot be empty and ranking cannot contain duplicates")
    hits = [int(paper in truth) for paper in ranked]
    count = sum(hits)
    dcg = sum(hit / math.log2(position + 2) for position, hit in enumerate(hits))
    ideal = sum(1 / math.log2(position + 2) for position in range(min(k, len(truth))))
    cumulative = 0
    ap_sum = 0.0
    for position, hit in enumerate(hits, 1):
        cumulative += hit
        if hit:
            ap_sum += cumulative / position
    return {
        "precision": count / k,
        "recall": count / len(truth),
        "ndcg": dcg / ideal,
        "map": ap_sum / min(k, len(truth)),
        "mrr": next((1 / position for position, hit in enumerate(hits, 1) if hit), 0.0),
    }
