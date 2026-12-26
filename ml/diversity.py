"""Greedy maximal marginal relevance over a relevance-ordered candidate pool."""
import numpy as np


def topic_similarity(vectors):
    """M3 provides unit LSA rows. Negative cosine contributes no redundancy."""
    return np.clip(vectors @ vectors.T, 0, 1)


def rerank(relevance, similarity, weight, k=10):
    """Return pool positions and maximum similarity at each selection step."""
    relevance = np.asarray(relevance, dtype=float)
    similarity = np.asarray(similarity)
    n = len(relevance)
    if (not 0 <= weight <= 1 or k < 1 or relevance.shape != (n,)
            or similarity.shape != (n, n) or not np.isfinite(relevance).all()
            or not np.isfinite(similarity).all()):
        raise ValueError("Invalid MMR inputs")
    redundancy = np.zeros(n)
    available = np.ones(n, dtype=bool)
    order, penalties = [], []
    for _ in range(min(k, n)):
        objective = weight * relevance - (1 - weight) * redundancy
        objective[~available] = -np.inf
        # Pool order breaks ties, including the first (pure relevance) choice.
        best = int(np.argmax(objective if order else relevance))
        order.append(best)
        penalties.append(float(redundancy[best]))
        available[best] = False
        np.maximum(redundancy, similarity[best], out=redundancy)
    return np.asarray(order, dtype=int), penalties


def intra_list_diversity(similarity, positions):
    if len(positions) < 2:
        return 0.0
    pairs = similarity[np.ix_(positions, positions)]
    return float(1 - pairs[np.triu_indices(len(positions), 1)].mean(dtype=float))
