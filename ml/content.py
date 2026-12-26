"""Sparse lexical and dense latent-semantic content recommendation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize


@dataclass(frozen=True)
class ContentConfig:
    min_df: int = 2
    max_features: int = 20_000
    n_components: int = 100
    seed: int = 42


@dataclass
class ContentFeatures:
    lexical: sparse.csr_matrix
    semantic: np.ndarray
    vectorizer: TfidfVectorizer
    svd: TruncatedSVD
    config: ContentConfig

    @classmethod
    def fit(cls, texts: list[str], config: ContentConfig = ContentConfig()) -> "ContentFeatures":
        if len(texts) < 2 or config.n_components < 1:
            raise ValueError("At least two documents and one latent dimension are required")
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=config.min_df, max_features=config.max_features,
            sublinear_tf=True, norm="l2", dtype=np.float32,
        )
        lexical = vectorizer.fit_transform(texts).tocsr()
        if config.n_components > min(lexical.shape):
            raise ValueError("Latent dimension exceeds feature matrix dimensions")
        svd = TruncatedSVD(n_components=config.n_components, random_state=config.seed)
        semantic = normalize(svd.fit_transform(lexical), norm="l2").astype(np.float32)
        return cls(lexical, semantic, vectorizer, svd, config)

    def save(self, destination: Path, provenance: dict) -> None:
        """Save local, reproducible artifacts; never load models from untrusted sources."""
        destination.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(destination / "tfidf.npz", self.lexical)
        np.save(destination / "lsa.npy", self.semantic, allow_pickle=False)
        joblib.dump(self.vectorizer, destination / "vectorizer.joblib")
        joblib.dump(self.svd, destination / "svd.joblib")
        metadata = {
            "config": asdict(self.config), "lexical_shape": list(self.lexical.shape),
            "lexical_nnz": self.lexical.nnz, "semantic_shape": list(self.semantic.shape),
            "explained_variance_ratio_sum": float(self.svd.explained_variance_ratio_.sum()),
            **provenance,
        }
        (destination / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    @classmethod
    def load(cls, destination: Path) -> "ContentFeatures":
        metadata = json.loads((destination / "metadata.json").read_text())
        lexical = sparse.load_npz(destination / "tfidf.npz").tocsr()
        semantic = np.load(destination / "lsa.npy", allow_pickle=False)
        if list(lexical.shape) != metadata["lexical_shape"] or list(semantic.shape) != metadata["semantic_shape"]:
            raise ValueError("Invalid saved feature dimensions")
        return cls(lexical, semantic, joblib.load(destination / "vectorizer.joblib"),
                   joblib.load(destination / "svd.joblib"), ContentConfig(**metadata["config"]))


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_catalog(path: Path) -> pd.DataFrame:
    papers = pd.read_csv(path, dtype={"citeulike_id": str}, keep_default_na=False)
    if not np.array_equal(papers["paper_id"].to_numpy(), np.arange(len(papers))):
        raise ValueError("Catalog must be in consecutive canonical paper_id order")
    if not papers["text"].str.strip().ne("").all():
        raise ValueError("Empty catalog text")
    return papers


def interaction_matrix(
    interactions: pd.DataFrame, n_papers: int, user_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, sparse.csr_matrix]:
    """Return an explicit sorted history-user mapping and binary CSR interaction matrix."""
    keys = ["historical_user_id", "paper_id"]
    if interactions.empty or interactions[keys].isna().any().any() or interactions.duplicated(keys).any():
        raise ValueError("Empty, missing or duplicate interactions")
    raw_users, raw_papers = interactions[keys].to_numpy().T
    if not np.all(np.equal(raw_users, raw_users.astype(np.int64))) or not np.all(np.equal(raw_papers, raw_papers.astype(np.int64))):
        raise ValueError("User and paper IDs must be integers")
    users, papers = raw_users.astype(np.int64), raw_papers.astype(np.int64)
    if np.any(users < 0) or np.any(papers < 0) or np.any(papers >= n_papers):
        raise ValueError("Interaction ID out of range")
    user_ids = np.unique(users) if user_ids is None else np.asarray(user_ids, dtype=np.int64)
    if len(user_ids) == 0 or np.any(np.diff(user_ids) <= 0):
        raise ValueError("User IDs must be sorted and unique")
    rows = np.searchsorted(user_ids, users)
    if np.any(rows >= len(user_ids)) or not np.array_equal(user_ids[rows], users):
        raise ValueError("Interaction user not found in mapping")
    matrix = sparse.csr_matrix(
        (np.ones(len(papers), dtype=np.float32), (rows, papers)), shape=(len(user_ids), n_papers)
    )
    matrix.sort_indices()
    return user_ids, matrix


@dataclass
class ResearcherProfiles:
    lexical: sparse.csr_matrix
    semantic: np.ndarray


def build_profiles(history: sparse.csr_matrix, features: ContentFeatures) -> ResearcherProfiles:
    """Average each user's known publication vectors, then L2-normalize each profile."""
    if history.shape[1] != features.lexical.shape[0]:
        raise ValueError("History and feature catalog dimensions differ")
    lengths = np.asarray(history.sum(axis=1)).ravel()
    weights = np.divide(1.0, lengths, out=np.zeros_like(lengths, dtype=np.float32), where=lengths > 0)
    means = history.multiply(weights[:, None]).tocsr()
    lexical = normalize(means @ features.lexical, norm="l2").tocsr()
    semantic = normalize(means @ features.semantic, norm="l2").astype(np.float32)
    return ResearcherProfiles(lexical, semantic)


def _displayable_term(term: str) -> bool:
    """Drop all-stopword phrases from descriptors only, not fitted features."""
    return any(token not in ENGLISH_STOP_WORDS for token in term.split())


def profile_keywords(profiles: ResearcherProfiles, features: ContentFeatures, row: int, top_n: int = 10) -> list[dict]:
    """Return highest lexical profile weights as inspectable researcher interests."""
    if not 0 <= row < profiles.lexical.shape[0] or top_n < 1:
        raise ValueError("Invalid profile row or top_n")
    vector = profiles.lexical.getrow(row)
    terms = features.vectorizer.get_feature_names_out()
    order = np.lexsort((vector.indices, -vector.data))
    return [
        {"term": str(terms[vector.indices[i]]), "weight": float(vector.data[i])}
        for i in order if vector.data[i] > 0 and _displayable_term(str(terms[vector.indices[i]]))
    ][:top_n]


def latent_topic_descriptors(profiles: ResearcherProfiles, features: ContentFeatures, row: int,
                             top_n: int = 3, terms_per_axis: int = 5) -> list[dict]:
    """Describe dominant signed LSA axes with their matching high-loading terms.

    Axes are latent directions, not supervised topic labels or probabilities.
    """
    if not 0 <= row < len(profiles.semantic) or top_n < 1 or terms_per_axis < 1:
        raise ValueError("Invalid latent descriptor request")
    vector = profiles.semantic[row]
    terms = features.vectorizer.get_feature_names_out()
    axes = np.lexsort((np.arange(len(vector)), -np.abs(vector)))
    result = []
    for axis in axes[:top_n]:
        coordinate = float(vector[axis])
        if coordinate == 0:
            continue
        sign = 1 if coordinate > 0 else -1
        loadings = sign * features.svd.components_[axis]
        order = np.lexsort((np.arange(len(loadings)), -loadings))
        result.append({
            "axis": int(axis), "coordinate": coordinate,
            "terms": [str(terms[i]) for i in order if loadings[i] > 0 and _displayable_term(str(terms[i]))][:terms_per_axis],
        })
    return result


def score_profiles(
    profiles: ResearcherProfiles, features: ContentFeatures, start: int = 0, stop: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Cosine similarities for a bounded batch; both vector spaces have unit rows."""
    stop = len(profiles.semantic) if stop is None else stop
    lexical = (profiles.lexical[start:stop] @ features.lexical.T).toarray()
    semantic = profiles.semantic[start:stop] @ features.semantic.T
    # Clip numerical overshoots and negative latent similarities as approved.
    return np.clip(lexical, 0, 1, out=lexical), np.clip(semantic, 0, 1, out=semantic)


def fuse_content(lexical: np.ndarray, semantic: np.ndarray, beta: float) -> np.ndarray:
    """beta is lexical weight; (1-beta) is nonnegative latent-semantic weight."""
    if not 0 <= beta <= 1 or lexical.shape != semantic.shape:
        raise ValueError("Invalid content mixture")
    return beta * lexical + (1 - beta) * semantic


def training_popularity(history: sparse.csr_matrix) -> np.ndarray:
    return np.asarray(history.sum(axis=0)).ravel().astype(np.int64)


def rank_top_k(scores: np.ndarray, known: np.ndarray, popularity: np.ndarray, k: int = 10) -> np.ndarray:
    """Rank eligible papers by score, training popularity, then ascending paper ID.

    Include all ties at the partial-selection boundary before sorting; this avoids
    arbitrary argpartition tie behavior. A zero-information profile naturally
    falls back to training popularity through the same tie-breaking rule.
    """
    scores, popularity = np.asarray(scores), np.asarray(popularity)
    known = np.asarray(known, dtype=np.int64)
    if scores.ndim != 1 or popularity.shape != scores.shape or k < 1:
        raise ValueError("Invalid ranking dimensions or k")
    if not np.isfinite(scores).all() or not np.isfinite(popularity).all():
        raise ValueError("Nonfinite ranking values")
    if (known < 0).any() or (known >= len(scores)).any():
        raise ValueError("Known paper ID out of range")
    eligible = np.ones(len(scores), dtype=bool)
    eligible[known] = False
    ids = np.flatnonzero(eligible)
    if len(ids) > k:
        values = scores[ids]
        boundary = np.partition(values, len(values) - k)[len(values) - k]
        ids = ids[values >= boundary]
    order = np.lexsort((ids, -popularity[ids], -scores[ids]))
    return ids[order[:k]]
