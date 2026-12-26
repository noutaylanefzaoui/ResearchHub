"""Explainable recommendation for external profiles and historical researchers."""
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize

from ml.collaborative import CollaborativeIndex
from ml.content import _displayable_term, build_profiles, rank_top_k, training_popularity
from ml.diversity import rerank, topic_similarity
from ml.hybrid import eligible_mask, fuse_normalized


class Recommender:
    """Use M4's selected lexical scorer, with optional explicit interests."""

    def __init__(self, features, history, *, q, alpha, weight):
        if (features.lexical.shape[0] != history.shape[1] or q < 1
                or not 0 <= alpha <= 1 or not 0 <= weight <= 1):
            raise ValueError("Invalid catalog or configuration")
        self.features = features
        self.index = CollaborativeIndex.fit(history)
        self.pop = training_popularity(self.index.history)
        self.terms = features.vectorizer.get_feature_names_out()
        self.q, self.alpha, self.weight = q, alpha, weight

    def recommend(self, known=(), interests="", *, mode="diverse", reference_row=None):
        """Use reference_row for existing historical users to avoid self-matching."""
        if mode not in {"popularity", "content", "collaborative", "hybrid", "diverse"}:
            raise ValueError("Unknown mode")
        known = np.asarray(known)
        if known.ndim != 1 or (known.size and known.dtype.kind not in "iu"):
            raise ValueError("Expected a list of integer paper IDs")
        known = np.unique(known.astype(int))
        n = len(self.pop)
        eligible = eligible_mask(n, known)
        query = sparse.csr_matrix((np.ones(len(known), dtype=np.float32),
                                   (np.zeros(len(known), dtype=int), known)), shape=(1, n))
        profile = build_profiles(query, self.features).lexical
        explicit = self.features.vectorizer.transform([interests])
        if explicit.nnz:
            profile = normalize(profile + explicit)
        lexical = (profile @ self.features.lexical.T).toarray().ravel().clip(0, 1)
        cf, neighbors = self.index.recommendation_scores(query, self.q, reference_row)
        fused = fuse_normalized(lexical, cf, eligible, self.alpha)
        if mode in {"hybrid", "diverse"}:
            source, scores = fused.mode, fused.scores
        elif mode == "content":
            source, scores = "content", lexical
        elif mode == "collaborative":
            source, scores = "collaborative", cf
        else:
            source, scores = "popularity", self.pop
        if not np.any(scores[eligible]) or source == "popularity_fallback":
            source, scores = "popularity", self.pop
        pool = rank_top_k(scores, known, self.pop, 100)
        diversify = mode == "diverse" and source != "popularity"
        weight = self.weight if diversify else 1.
        order, overlaps = rerank(scores[pool], topic_similarity(self.features.semantic[pool]), weight)
        vote_counts = training_popularity(self.index.history[neighbors.rows])
        explicit_ids = set(explicit.indices)
        results = []
        for rank, pos in enumerate(order):
            paper = int(pool[pos])
            evidence = {"source": source, "training_bookmarks": int(self.pop[paper])}
            reasons = []
            if source in {"content", "content_only_fallback", "hybrid"}:
                shared = profile.multiply(self.features.lexical[paper]).tocsr()
                indices = np.lexsort((shared.indices, -shared.data))
                terms = [dict(term=str(self.terms[j]), contribution=float(shared.data[i]),
                              explicit=bool(j in explicit_ids))
                         for i in indices for j in [shared.indices[i]]
                         if shared.data[i] > 0 and _displayable_term(self.terms[j])][:3]
                evidence["terms"] = terms
                evidence["lexical_cosine"] = float(lexical[paper])
                if terms:
                    label = "your stated interests" if all(t["explicit"] for t in terms) else "your profile"
                    reasons.append(f"Shares terms with {label} including " +
                                   ", ".join(t["term"] for t in terms) + ".")
                elif lexical[paper] > 0:
                    reasons.append("Its text overlaps with vocabulary in your profile.")
            if source in {"collaborative", "collaborative_only_fallback", "hybrid"}:
                count = int(vote_counts[paper])
                evidence.update(supporters=count, neighbors=len(neighbors.rows),
                                weighted_vote=float(cf[paper]))
                if count:
                    reasons.append(f"{count} of {len(neighbors.rows)} similar researchers saved this paper.")
            if not reasons:
                evidence["fallback"] = "popularity" if source == "popularity" else "tie_break"
                reasons.append(f"Ranked by training bookmarks ({int(self.pop[paper])}), then paper ID for ties.")
            if diversify:
                evidence.update(mmr_weight=weight, original_rank=int(pos + 1),
                                max_prior_similarity=overlaps[rank])
                if rank and weight < 1:
                    reasons.append(f"Topic overlap with earlier suggestions was considered "
                                   f"(highest similarity {overlaps[rank]:.2f}).")
            results.append(dict(paper_id=paper, score=float(scores[paper]),
                                explanation=" ".join(reasons), evidence=evidence))
        return results
