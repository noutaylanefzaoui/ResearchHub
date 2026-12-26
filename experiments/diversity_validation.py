"""Validate diversity on the fixed M4 population and configuration."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ml.collaborative import CollaborativeIndex
from ml.content import (ContentFeatures, build_profiles, file_sha256, interaction_matrix,
                        load_catalog, rank_top_k, training_popularity)
from ml.diversity import intra_list_diversity, rerank, topic_similarity
from ml.hybrid import eligible_mask, fuse_normalized
from ml.metrics import ranking_metrics

WEIGHTS = (0.70, 0.85, 1.00)


def select_weight(metrics):
    baseline = metrics[1.0]
    allowed = [w for w, m in metrics.items()
               if m["ndcg"] >= .95 * baseline["ndcg"] and m["ild"] > baseline["ild"]]
    return max(allowed, key=lambda w: (metrics[w]["ild"], metrics[w]["ndcg"], w), default=1.0)


def validate():
    data = Path("data/processed")
    config = json.loads(Path("experiments/configs/hybrid_validation.json").read_text())
    paths = [data / name for name in ("papers.csv", "train.csv", "validation.csv")]
    hashes = dict(zip(("catalog_sha256", "training_sha256", "validation_sha256"),
                      map(file_sha256, paths)))
    folder = Path("artifacts/content")
    meta = json.loads((folder / "metadata.json").read_text())
    m3 = json.loads(Path("experiments/configs/content_validation.json").read_text())
    if (hashes != config["provenance"] or config["selected_beta"] != 1
            or meta["config"] != m3["content_config"]
            or any(meta[key] != hashes[key] for key in ("catalog_sha256", "training_sha256"))):
        raise ValueError("Expected verified M4 inputs and lexical content scorer")
    n = len(load_catalog(paths[0]))
    users, history = interaction_matrix(pd.read_csv(paths[1]), n)
    _, labels = interaction_matrix(pd.read_csv(paths[2]), n, users)
    if history.multiply(labels).nnz or len(users) != config["researchers"]:
        raise ValueError("Invalid validation split")
    features = ContentFeatures.load(folder)
    profiles = build_profiles(history, features)
    index = CollaborativeIndex.fit(history)
    popularity = training_popularity(history)
    q, alpha = config["selected_q"], config["selected_alpha"]
    totals = {w: {} for w in WEIGHTS}
    for start in range(0, len(users), 64):
        batch = slice(start, start + 64)
        content = (profiles.lexical[batch] @ features.lexical.T).toarray().clip(0, 1)
        similarities = index.similarities(history[batch])
        for offset, row_scores in enumerate(content):
            row = start + offset
            known = history[row].indices
            neighbors = index.select_neighbors(similarities[offset], q, row)
            cf = index.score_neighbors(neighbors)
            fused = fuse_normalized(row_scores, cf, eligible_mask(n, known), alpha)
            pool = rank_top_k(fused.scores, known, popularity, 100)
            sim = topic_similarity(features.semantic[pool])
            for w in WEIGHTS:
                order, _ = rerank(fused.scores[pool], sim, w)
                ranked = pool[order]
                if len(set(ranked)) != 10 or set(known).intersection(ranked):
                    raise AssertionError("Invalid ranking")
                values = ranking_metrics(ranked, labels[row].indices)
                values["ild"] = intra_list_diversity(sim, order)
                for key, value in values.items():
                    totals[w][key] = totals[w].get(key, 0.) + value
        if start % 1024 == 0:
            print(start, flush=True)
    metrics = {w: {k: float(v / len(users)) for k, v in m.items()} for w, m in totals.items()}
    prior = config["metrics"][f"hybrid_alpha_{alpha:.2f}"]
    for key, value in prior.items():
        if abs(metrics[1.0][key] - value) > 1e-12:
            raise AssertionError("M4 baseline mismatch")
    report = dict(split="validation", researchers=len(users), catalog=n, pool=100, k=10,
                  seed=42, q=q, alpha=alpha, beta=1., provenance=hashes, metrics=metrics,
                  selected_lambda=select_weight(metrics), max_relative_ndcg_loss=.05)
    output = Path("experiments/results/diversity/validation.json")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        validate()
