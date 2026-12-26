"""Validate content-model beta and popularity baseline without opening final test labels."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import json
import platform
import time

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from ml.content import (
    ContentConfig, ContentFeatures, build_profiles, file_sha256, fuse_content,
    interaction_matrix, latent_topic_descriptors, load_catalog, profile_keywords,
    rank_top_k, score_profiles, training_popularity,
)
from ml.metrics import ranking_metrics

BETAS = (0.50, 0.70, 1.00)
METRICS = ("precision", "recall", "ndcg", "map", "mrr")


def validate(data: Path, artifacts: Path, results: Path, batch_size: int = 64, threads: int = 4) -> dict:
    if batch_size < 1 or threads < 1:
        raise ValueError("Batch size and threads must be positive")
    started = time.perf_counter()
    catalog_path, train_path, validation_path = (
        data / "papers.csv", data / "train.csv", data / "validation.csv"
    )
    catalog = load_catalog(catalog_path)
    train = pd.read_csv(train_path)
    validation = pd.read_csv(validation_path)
    n_papers = len(catalog)
    users, history = interaction_matrix(train, n_papers)
    val_users, target = interaction_matrix(validation, n_papers, users)
    if not np.array_equal(users, val_users) or np.any(target.getnnz(axis=1) == 0):
        raise ValueError("All training researchers must have validation relevance labels")
    if history.multiply(target).nnz:
        raise ValueError("Training and validation interactions overlap")
    config = ContentConfig()
    provenance = {"catalog_sha256": file_sha256(catalog_path), "training_sha256": file_sha256(train_path)}
    with threadpool_limits(limits=threads):
        features = ContentFeatures.fit(catalog["text"].tolist(), config)
        profiles = build_profiles(history, features)
        pop = training_popularity(history)
        features.save(artifacts, provenance)
        models = ["popularity", *[f"content_beta_{beta:.2f}" for beta in BETAS]]
        totals = {model: np.zeros(len(METRICS), dtype=np.float64) for model in models}
        records = []
        for start in range(0, len(users), batch_size):
            stop = min(start + batch_size, len(users))
            lexical, semantic = score_profiles(profiles, features, start, stop)
            mixtures = {beta: fuse_content(lexical, semantic, beta) for beta in BETAS}
            for offset, row in enumerate(range(start, stop)):
                known = history.indices[history.indptr[row]:history.indptr[row + 1]]
                relevant = target.indices[target.indptr[row]:target.indptr[row + 1]]
                scores = {"popularity": pop, **{f"content_beta_{beta:.2f}": mixtures[beta][offset] for beta in BETAS}}
                for model, values in scores.items():
                    ranked = rank_top_k(values, known, pop)
                    if len(ranked) != 10 or np.intersect1d(ranked, known).size:
                        raise AssertionError("Top-10 exclusion constraint violated")
                    metrics = ranking_metrics(ranked, relevant)
                    totals[model] += [metrics[key] for key in METRICS]
                    if row == 0:
                        records.append({"historical_user_id": int(users[row]), "model": model,
                                        "paper_ids": ranked.tolist(),
                                        "scores": [float(values[paper]) for paper in ranked]})
            if stop % (batch_size * 20) == 0 or stop == len(users):
                print(f"Validation: {stop}/{len(users)} users", flush=True)
    averages = {
        model: {metric: float(value) for metric, value in zip(METRICS, total / len(users))}
        for model, total in totals.items()
    }
    # Deterministic tie: prefer larger lexical weight when NDCG is identical.
    selected_beta = max(BETAS, key=lambda beta: (averages[f"content_beta_{beta:.2f}"]["ndcg"], beta))
    output = {
        "protocol": "all known train users; full eligible catalog; train-only profiles and popularity; validation labels only",
        "split": "validation", "k": 10, "researchers": len(users), "catalog_size": n_papers,
        "training_interactions": len(train), "validation_interactions": len(validation),
        "content_config": asdict(config), "beta_candidates": list(BETAS),
        "selected_beta": selected_beta, "selection_metric": "mean NDCG@10",
        "metrics": averages, "sample_recommendations": records,
        "sample_profile": {"historical_user_id": int(users[0]),
                           "keywords": profile_keywords(profiles, features, 0),
                           "latent_axes": latent_topic_descriptors(profiles, features, 0)},
        "provenance": {**provenance, "validation_sha256": file_sha256(validation_path)},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__},
        "batch_size": batch_size, "threads": threads,
        "elapsed_seconds": time.perf_counter() - started,
        "features": {"tfidf_shape": list(features.lexical.shape), "tfidf_nnz": features.lexical.nnz,
                     "lsa_shape": list(features.semantic.shape),
                     "lsa_explained_variance_ratio": float(features.svd.explained_variance_ratio_.sum())},
    }
    results.mkdir(parents=True, exist_ok=True)
    (results / "validation.json").write_text(json.dumps(output, indent=2) + "\n")
    pd.DataFrame.from_dict(averages, orient="index").rename_axis("model").to_csv(results / "validation_metrics.csv")
    (artifacts / "selected_content.json").write_text(json.dumps({
        "beta": selected_beta, "selection_metric": "NDCG@10", "provenance": output["provenance"]
    }, indent=2) + "\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/content"))
    parser.add_argument("--results", type=Path, default=Path("experiments/results/content_validation"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(validate(args.data, args.artifacts, args.results, args.batch_size, args.threads)["metrics"], indent=2))
