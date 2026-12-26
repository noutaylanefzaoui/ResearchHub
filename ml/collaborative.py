"""Sparse user-based weighted KNN over a training-only interaction reference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize


@dataclass(frozen=True)
class Neighbors:
    """Reference row indices and positive cosine similarities in ranking order."""

    rows: np.ndarray
    similarities: np.ndarray


@dataclass
class CollaborativeIndex:
    """Binary reference histories with row-normalized vectors for cosine search."""

    history: sparse.csr_matrix
    normalized: sparse.csr_matrix

    @classmethod
    def fit(cls, history: sparse.csr_matrix) -> "CollaborativeIndex":
        history = sparse.csr_matrix(history, dtype=np.float32, copy=True)
        history.sum_duplicates()
        history.eliminate_zeros()
        if history.shape[0] == 0 or history.shape[1] == 0 or np.any(history.data != 1):
            raise ValueError("Reference history must be a nonempty binary matrix")
        return cls(history, normalize(history, norm="l2").tocsr())

    def similarities(self, queries: sparse.csr_matrix) -> np.ndarray:
        """Cosine scores for a bounded batch of binary query histories."""
        queries = sparse.csr_matrix(queries, dtype=np.float32, copy=True)
        queries.sum_duplicates()
        queries.eliminate_zeros()
        if queries.shape[1] != self.history.shape[1] or np.any(queries.data != 1):
            raise ValueError("Query history must be binary and match reference catalog")
        normalized_queries = normalize(queries, norm="l2")
        values = (normalized_queries @ self.normalized.T).toarray()
        return np.clip(values, 0, 1, out=values)

    def select_neighbors(self, similarities: np.ndarray, q: int, exclude_row: int | None = None) -> Neighbors:
        """Keep positive reference neighbors; exclude target itself when historical."""
        similarities = np.asarray(similarities)
        if similarities.shape != (self.history.shape[0],) or q < 1:
            raise ValueError("Invalid similarity vector or q")
        if not np.isfinite(similarities).all():
            raise ValueError("Nonfinite similarities")
        if exclude_row is not None and not 0 <= exclude_row < len(similarities):
            raise ValueError("Invalid excluded reference row")
        ids = np.flatnonzero(similarities > 0)
        if exclude_row is not None:
            ids = ids[ids != exclude_row]
        order = np.lexsort((ids, -similarities[ids]))
        rows = ids[order[:q]]
        return Neighbors(rows, similarities[rows])

    def score_neighbors(self, neighbors: Neighbors, q: int | None = None) -> np.ndarray:
        """Average neighbor bookmark votes weighted by cosine across all selected neighbors."""
        if q is not None and q < 1:
            raise ValueError("q must be positive")
        rows = np.asarray(neighbors.rows[:q], dtype=np.int64)
        weights = np.asarray(neighbors.similarities[:q], dtype=np.float64)
        if rows.shape != weights.shape or weights.ndim != 1 or not np.isfinite(weights).all():
            raise ValueError("Invalid neighbor evidence")
        if np.any(rows < 0) or np.any(rows >= self.history.shape[0]) or np.any(weights <= 0) or np.any(weights > 1) or len(np.unique(rows)) != len(rows):
            raise ValueError("Invalid neighbor rows or nonpositive weights")
        if len(rows) == 0:
            return np.zeros(self.history.shape[1], dtype=np.float64)
        # Each denominator includes every selected positive neighbor, not only supporters.
        votes = np.asarray(weights @ self.history[rows]).ravel()
        scores = votes / weights.sum()
        return np.clip(scores, 0, 1, out=scores)

    def recommendation_scores(
        self, query: sparse.csr_matrix, q: int, exclude_row: int | None = None,
    ) -> tuple[np.ndarray, Neighbors]:
        """Single-query API reusable for historical or live users without exposing identities."""
        if query.shape[0] != 1:
            raise ValueError("Single-query method expects one user")
        neighbors = self.select_neighbors(self.similarities(query)[0], q, exclude_row)
        return self.score_neighbors(neighbors), neighbors
