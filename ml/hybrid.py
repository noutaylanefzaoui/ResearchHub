"""Normalize and fuse content and collaborative scores over identical candidates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def eligible_mask(n_papers: int, known: np.ndarray) -> np.ndarray:
    known = np.asarray(known, dtype=np.int64)
    if n_papers < 1 or (known < 0).any() or (known >= n_papers).any():
        raise ValueError("Invalid catalog size or known ID")
    mask = np.ones(n_papers, dtype=bool)
    mask[known] = False
    return mask


def normalize_scores(scores: np.ndarray, eligible: np.ndarray) -> tuple[np.ndarray, bool]:
    """Eligible-only min-max normalization; constant or empty scores have no variation."""
    scores, eligible = np.asarray(scores, dtype=np.float64), np.asarray(eligible, dtype=bool)
    if scores.ndim != 1 or scores.shape != eligible.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid or nonfinite candidate scores")
    normalized = np.zeros(scores.shape, dtype=np.float64)
    if not eligible.any():
        return normalized, False
    values = scores[eligible]
    low, high = float(values.min()), float(values.max())
    if high == low:
        return normalized, False
    normalized[eligible] = (values - low) / (high - low)
    return normalized, True


@dataclass(frozen=True)
class HybridScores:
    scores: np.ndarray
    content_normalized: np.ndarray
    collaborative_normalized: np.ndarray
    mode: str


def fuse_normalized(content: np.ndarray, collaborative: np.ndarray, eligible: np.ndarray, alpha: float) -> HybridScores:
    """alpha is the content weight. An uninformative component cannot dilute the other."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    content_n, content_ok = normalize_scores(content, eligible)
    cf_n, cf_ok = normalize_scores(collaborative, eligible)
    if content_ok and cf_ok:
        return HybridScores(alpha * content_n + (1 - alpha) * cf_n, content_n, cf_n, "hybrid")
    if content_ok:
        return HybridScores(content_n.copy(), content_n, cf_n, "content_only_fallback")
    if cf_ok:
        return HybridScores(cf_n.copy(), content_n, cf_n, "collaborative_only_fallback")
    # rank_top_k resolves these tied zeros by training popularity, then paper ID.
    return HybridScores(np.zeros_like(content_n), content_n, cf_n, "popularity_fallback")


def collaborative_has_support(scores: np.ndarray, eligible: np.ndarray) -> bool:
    """A positive eligible neighbor vote is genuine collaborative evidence."""
    return bool(np.any(np.asarray(scores)[eligible] > 0))
