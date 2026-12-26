"""Sequential validation of q, then alpha; never open the final test partition."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from experiments.content_validation import METRICS
from ml.collaborative import CollaborativeIndex
from ml.content import (
    ContentFeatures, build_profiles, file_sha256, fuse_content, interaction_matrix,
    load_catalog, rank_top_k, score_profiles, training_popularity,
)
from ml.hybrid import collaborative_has_support, eligible_mask, fuse_normalized
from ml.metrics import ranking_metrics

Q_VALUES = (20, 50, 100)
ALPHAS = (0.25, 0.50, 0.75)
M3_CONFIG = Path("experiments/configs/content_validation.json")


def membership(matrix, row: int) -> np.ndarray:
    return matrix.indices[matrix.indptr[row]:matrix.indptr[row + 1]]


def measure(scores, known, relevant, pop):
    ranked = rank_top_k(scores, known, pop)
    if len(ranked) != 10 or len(np.unique(ranked)) != 10 or np.intersect1d(ranked, known).size:
        raise AssertionError("Top-10 eligibility constraint violated")
    metrics = ranking_metrics(ranked, relevant)
    return np.array([metrics[key] for key in METRICS]), ranked


def averages(totals: dict, n_users: int) -> dict:
    return {model: {key: float(v) for key, v in zip(METRICS, total / n_users)}
            for model, total in totals.items()}


def validate(data: Path, features_dir: Path, results: Path, m3_config: Path = M3_CONFIG,
             batch_size: int = 64, threads: int = 4) -> dict:
    if batch_size < 1 or threads < 1:
        raise ValueError("Batch size and thread count must be positive")
    started = time.perf_counter()
    catalog_path, train_path, val_path = (data / "papers.csv", data / "train.csv", data / "validation.csv")
    provenance = {"catalog_sha256": file_sha256(catalog_path),
                  "training_sha256": file_sha256(train_path),
                  "validation_sha256": file_sha256(val_path)}
    m3 = json.loads(m3_config.read_text())
    if m3["provenance"] != provenance:
        raise ValueError("M3 validation input fingerprints differ; regenerate M3 first")
    beta = float(m3["selected_beta"])
    feature_metadata = json.loads((features_dir / "metadata.json").read_text())
    if any(feature_metadata[key] != provenance[key] for key in ("catalog_sha256", "training_sha256")):
        raise ValueError("Content artifacts do not match catalog and train input")
    if feature_metadata["config"] != m3["content_config"]:
        raise ValueError("Content artifacts do not match approved M3 configuration")
    papers = load_catalog(catalog_path)
    train, val = pd.read_csv(train_path), pd.read_csv(val_path)
    users, history = interaction_matrix(train, len(papers))
    _, targets = interaction_matrix(val, len(papers), users)
    if np.any(targets.getnnz(axis=1) == 0) or history.multiply(targets).nnz:
        raise ValueError("Missing relevance labels or train-validation overlap")
    n_users, n_papers = history.shape
    pop = training_popularity(history)
    cf_totals = {q: np.zeros(len(METRICS), dtype=float) for q in Q_VALUES}
    cf_fallback = Counter({q: 0 for q in Q_VALUES})
    fewer_than_q = Counter({q: 0 for q in Q_VALUES})
    with threadpool_limits(limits=threads):
        index = CollaborativeIndex.fit(history)
        # Stage 1: select q by collaborative NDCG@10 alone, then freeze.
        for start in range(0, n_users, batch_size):
            stop = min(start + batch_size, n_users)
            sims = index.similarities(history[start:stop])
            for offset, row in enumerate(range(start, stop)):
                known, relevant = membership(history, row), membership(targets, row)
                eligible = eligible_mask(n_papers, known)
                neighbors = index.select_neighbors(sims[offset], max(Q_VALUES), exclude_row=row)
                for q in Q_VALUES:
                    scores = index.score_neighbors(neighbors, q)
                    cf_fallback[q] += int(not collaborative_has_support(scores, eligible))
                    fewer_than_q[q] += int(len(neighbors.rows) < q)
                    cf_totals[q] += measure(scores, known, relevant, pop)[0]
            if stop % (20 * batch_size) == 0 or stop == n_users:
                print(f"CF validation: {stop}/{n_users}", flush=True)
        cf_metrics = averages(cf_totals, n_users)
        q = max(Q_VALUES, key=lambda value: (cf_metrics[value]["ndcg"], -value))
        print(f"Selected q={q}; validating hybrid alpha", flush=True)
        # Stage 2: use frozen beta and q; select alpha on validation only.
        features = ContentFeatures.load(features_dir)
        if features.lexical.shape[0] != n_papers:
            raise ValueError("Feature catalog mismatch")
        profiles = build_profiles(history, features)
        totals = {name: np.zeros(len(METRICS), dtype=float)
                  for name in ["popularity", "content", "collaborative", *[f"hybrid_alpha_{a:.2f}" for a in ALPHAS]]}
        modes = {f"{a:.2f}": Counter() for a in ALPHAS}
        examples = {}
        for start in range(0, n_users, batch_size):
            stop = min(start + batch_size, n_users)
            similarities = index.similarities(history[start:stop])
            lexical, semantic = score_profiles(profiles, features, start, stop)
            content = fuse_content(lexical, semantic, beta)
            for offset, row in enumerate(range(start, stop)):
                known, relevant = membership(history, row), membership(targets, row)
                eligible = eligible_mask(n_papers, known)
                neighbors = index.select_neighbors(similarities[offset], q, exclude_row=row)
                cf = index.score_neighbors(neighbors)
                scores_by_model = {"popularity": pop, "content": content[offset], "collaborative": cf}
                for alpha in ALPHAS:
                    fused = fuse_normalized(content[offset], cf, eligible, alpha)
                    modes[f"{alpha:.2f}"][fused.mode] += 1
                    scores_by_model[f"hybrid_alpha_{alpha:.2f}"] = fused.scores
                for name, scores in scores_by_model.items():
                    metrics, ranked = measure(scores, known, relevant, pop)
                    totals[name] += metrics
                    if row == 0:
                        examples[name] = {"paper_ids": ranked.tolist(), "scores": scores[ranked].tolist()}
                if row == 0:
                    examples["historical_user_id"] = int(users[row])
                    examples["positive_neighbor_count"] = len(neighbors.rows)
                    examples["highest_neighbor_similarity"] = float(neighbors.similarities[0]) if len(neighbors.rows) else 0.0
            if stop % (20 * batch_size) == 0 or stop == n_users:
                print(f"Hybrid validation: {stop}/{n_users}", flush=True)
    metrics = averages(totals, n_users)
    alpha = max(ALPHAS, key=lambda value: (metrics[f"hybrid_alpha_{value:.2f}"]["ndcg"], value))
    for key, prior in (("popularity", m3["metrics"]["popularity"]), ("content", m3["metrics"][f"content_beta_{beta:.2f}"]), ("collaborative", cf_metrics[q])):
        if not np.allclose(list(metrics[key].values()), [prior[m] for m in METRICS], rtol=0, atol=1e-12):
            raise AssertionError(f"{key} comparison does not reproduce prior validation")
    output = {
        "protocol": "sequential validation on full eligible catalog; train-only profiles, KNN and popularity; final test untouched",
        "split": "validation", "k": 10, "researchers": n_users, "catalog_size": n_papers,
        "training_interactions": len(train), "validation_interactions": len(val),
        "selected_beta": beta, "q_candidates": list(Q_VALUES), "selected_q": q,
        "alpha_candidates": list(ALPHAS), "selected_alpha": alpha,
        "selection_metric": "mean NDCG@10", "cf_metrics": cf_metrics, "metrics": metrics,
        "cf_popularity_fallback_users": dict(cf_fallback), "cf_users_with_fewer_than_q_neighbors": dict(fewer_than_q),
        "hybrid_modes": {key: dict(value) for key, value in modes.items()},
        "sample_recommendations": examples, "provenance": provenance,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "sklearn": sklearn.__version__},
        "batch_size": batch_size, "threads": threads, "elapsed_seconds": time.perf_counter() - started,
    }
    results.mkdir(parents=True, exist_ok=True)
    (results / "validation.json").write_text(json.dumps(output, indent=2) + "\n")
    pd.DataFrame.from_dict(cf_metrics, orient="index").rename_axis("q").to_csv(results / "cf_metrics.csv")
    pd.DataFrame.from_dict(metrics, orient="index").rename_axis("model").to_csv(results / "hybrid_metrics.csv")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--features", type=Path, default=Path("artifacts/content"))
    parser.add_argument("--results", type=Path, default=Path("experiments/results/hybrid_validation"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    report = validate(args.data, args.features, args.results, batch_size=args.batch_size, threads=args.threads)
    print(json.dumps({"selected_q": report["selected_q"], "selected_alpha": report["selected_alpha"],
                      "cf_metrics": report["cf_metrics"], "metrics": report["metrics"]}, indent=2))
