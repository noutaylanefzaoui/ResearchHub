"""Bridge frozen offline artifacts and the application service."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

from ml.advanced import Recommender
from ml.content import (ContentFeatures, build_profiles, file_sha256, interaction_matrix,
                        latent_topic_descriptors, load_catalog, profile_keywords)

ROOT = Path(__file__).resolve().parents[2]


def required_files(root):
    data = root / "data/processed"
    features = root / "artifacts/content"
    return [data / name for name in ("papers.csv", "tags.csv", "paper_tags.csv", "train.csv", "validation.csv")] + [
        features / name for name in ("metadata.json", "tfidf.npz", "lsa.npy", "vectorizer.joblib", "svd.joblib")]


def load_engine(db, root=ROOT):
    """Never read test.csv, interactions.csv or historical identities into accounts."""
    if not all(path.is_file() for path in required_files(root)):
        return None
    data, folder = root / "data/processed", root / "artifacts/content"
    cfg = json.loads((root / "experiments/configs/final_protocol.json").read_text())
    m3 = json.loads((root / "experiments/configs/content_validation.json").read_text())
    m4 = json.loads((root / "experiments/configs/hybrid_validation.json").read_text())
    m5 = json.loads((root / "experiments/configs/diversity_validation.json").read_text())
    hashes = {key + "_sha256": file_sha256(data / name)
              for key, name in zip(("catalog", "training", "validation"),
                                   ("papers.csv", "train.csv", "validation.csv"))}
    meta = json.loads((folder / "metadata.json").read_text())
    if (any(m["provenance"] != hashes for m in (m3, m4, m5))
            or any(meta[key] != hashes[key] for key in ("catalog_sha256", "training_sha256"))
            or meta["config"] != m3["content_config"]
            or cfg["beta"] != m3["selected_beta"] or cfg["beta"] != 1
            or cfg["q"] != m4["selected_q"] or cfg["alpha"] != m4["selected_alpha"]
            or cfg["selected_lambda"] != m5["selected_lambda"]
            or cfg["k"] != 10 or cfg["pool"] != 100 or cfg["reference"] != "train+validation"):
        raise ValueError("M6 provenance or selected parameters mismatch")
    papers = load_catalog(data / "papers.csv")
    tags = pd.read_csv(data / "tags.csv", keep_default_na=False)
    links = pd.read_csv(data / "paper_tags.csv")
    known = pd.concat([pd.read_csv(data / f"{split}.csv") for split in ("train", "validation")])
    _, history = interaction_matrix(known, len(papers))
    if history.shape != (cfg["researchers"], cfg["catalog"]):
        raise ValueError("Reference shape mismatch")
    features = ContentFeatures.load(folder)
    engine = Recommender(features, history, q=cfg["q"], alpha=cfg["alpha"], weight=cfg["selected_lambda"])
    fingerprint = hashlib.sha256("".join(file_sha256(data / p) for p in
                                        ("papers.csv", "tags.csv", "paper_tags.csv")).encode()).hexdigest()
    db.install_catalog(list(papers[["paper_id", "citeulike_id", "title", "abstract"]].itertuples(index=False, name=None)),
                       list(tags[["tag_id", "tag"]].itertuples(index=False, name=None)),
                       list(links[["paper_id", "tag_id"]].itertuples(index=False, name=None)), fingerprint)
    return engine


def auto_mode(known, interests):
    if not known:
        return "content" if interests else "popularity"
    # A transparent onboarding rule, not a tuned history-length threshold.
    return "hybrid" if len(known) <= 5 else "diverse"


def derived_interests(engine, known, interests):
    features = engine.features
    known = np.array(known, dtype=int)
    query = sparse.csr_matrix((np.ones(len(known), dtype=np.float32),
                               (np.zeros(len(known), dtype=int), known)), shape=(1, len(engine.pop)))
    profiles = build_profiles(query, features)
    explicit = features.vectorizer.transform([interests])
    if explicit.nnz:
        profiles.lexical = normalize(profiles.lexical + explicit)
        semantic = normalize(features.svd.transform(explicit)).astype(np.float32)
        profiles.semantic = normalize(profiles.semantic + semantic)
    return {"keywords": profile_keywords(profiles, features, 0),
            "topics": latent_topic_descriptors(profiles, features, 0)}
