"""Frozen full-catalog evaluation. Only the evaluator receives relevance labels."""
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from ml.collaborative import CollaborativeIndex
from ml.content import (ContentFeatures, build_profiles, file_sha256, interaction_matrix,
                        load_catalog, rank_top_k, training_popularity)
from ml.data_pipeline import split_interactions
from ml.diversity import intra_list_diversity, rerank, topic_similarity
from ml.hybrid import eligible_mask, fuse_normalized
from ml.metrics import ranking_metrics

DATA = Path("data/processed")
CONFIG = Path("experiments/configs")
FEATURES = Path("artifacts/content")
OUT = Path("experiments/results/final")
MODES = ("popularity", "content", "collaborative", "hybrid", "diverse")


def read(path):
    return json.loads(path.read_text())


def setup():
    cfg = read(CONFIG / "final_protocol.json")
    m3, m4, m5 = [read(CONFIG / f"{stage}_validation.json")
                  for stage in ("content", "hybrid", "diversity")]
    meta = read(FEATURES / "metadata.json")
    provenance = {key + "_sha256": file_sha256(DATA / file)
                  for key, file in zip(("catalog", "training", "validation"),
                                       ("papers.csv", "train.csv", "validation.csv"))}
    if (any(run["provenance"] != provenance for run in (m3, m4, m5))
            or any(meta[key] != provenance[key] for key in ("catalog_sha256", "training_sha256"))
            or meta["config"] != m3["content_config"]
            or any(cfg[key] != m5[key] for key in ("seed", "q", "alpha", "beta", "k",
                                                   "pool", "selected_lambda", "catalog", "researchers"))
            or cfg["beta"] != m3["selected_beta"] or cfg["beta"] != 1
            or cfg["q"] != m4["selected_q"] or cfg["alpha"] != m4["selected_alpha"]
            or cfg["k"] != 10 or cfg["reference"] != "train+validation" or cfg["labels"] != "test"):
        raise ValueError("Frozen configuration or input mismatch")
    n = len(load_catalog(DATA / "papers.csv"))
    known = pd.concat([pd.read_csv(DATA / f"{name}.csv") for name in ("train", "validation")])
    users, reference = interaction_matrix(known, n)
    features = ContentFeatures.load(FEATURES)
    if reference.shape != (cfg["researchers"], cfg["catalog"]) or features.lexical.shape[0] != n:
        raise ValueError("Catalog or population changed")
    return cfg, users, reference, features


def checked_labels(users, reference, seed):
    # Recreate M2 membership independently before accepting any evaluation labels.
    manifest = split_interactions(pd.read_csv(DATA / "interactions.csv"), seed)
    for name in ("train", "validation", "test"):
        actual = pd.read_csv(DATA / f"{name}.csv")
        expected = manifest[manifest.split == name].drop(columns="split").reset_index(drop=True)
        if not actual.equals(expected):
            raise ValueError(f"Unexpected {name} membership")
    _, labels = interaction_matrix(actual, reference.shape[1], users)
    if reference.multiply(labels).nnz or np.any(labels.getnnz(axis=1) == 0):
        raise ValueError("Overlap or missing test targets")
    return labels


def cold_split(reference, cfg):
    """Sampling uses only known histories. All seed conditions share users and prefixes."""
    rng = np.random.default_rng(cfg["seed"])
    rows = rng.permutation(reference.shape[0])
    cut = round(len(rows) * cfg["cold_fraction"])
    cohort, rest = np.sort(rows[:cut]), np.sort(rows[cut:])
    size = max(cfg["seeds"])
    if not cut or not len(rest) or np.min(reference[cohort].getnnz(axis=1)) < size:
        raise ValueError("Insufficient cohort or seeds")
    seeds = np.stack([rng.permutation(reference[i].indices)[:size] for i in cohort])
    return rest, cohort, seeds


def score_lists(scores, known, pop, semantic, cfg, full=True):
    """Rerank the leading pool. Preserve baseline order after the MMR selections."""
    limit = len(pop) if full else cfg["pool"]
    ranking = rank_top_k(scores, known, pop, limit)
    pool = ranking[:cfg["pool"]]
    positions, _ = rerank(scores[pool], topic_similarity(semantic[pool]), cfg["selected_lambda"])
    first = pool[positions]
    if not full:
        return first
    keep = np.ones(len(ranking), dtype=bool)
    keep[positions] = False
    return np.concatenate((first, ranking[keep]))


def rankings(query, index, features, pop, cfg, historical):
    """Generate five rankings in batches without receiving any target data."""
    profiles = build_profiles(query, features)
    for start in range(0, query.shape[0], 64):
        batch = slice(start, start + 64)
        lexical = (profiles.lexical[batch] @ features.lexical.T).toarray().clip(0, 1)
        sims = index.similarities(query[batch])
        for offset, content in enumerate(lexical):
            row = start + offset
            known = query[row].indices
            neighbors = index.select_neighbors(sims[offset], cfg["q"], row if historical else None)
            cf = index.score_neighbors(neighbors)
            fused = fuse_normalized(content, cf, eligible_mask(len(pop), known), cfg["alpha"])
            ranks = {mode: rank_top_k(values, known, pop, len(pop))
                     for mode, values in zip(MODES, (pop, content, cf, fused.scores))}
            ranks["diverse"] = (ranks["popularity"] if fused.mode == "popularity_fallback"
                                else score_lists(fused.scores, known, pop, features.semantic, cfg))
            yield row, ranks


def novelty_bits(pop):
    return -np.log2((pop + 1.) / (pop.sum() + len(pop)))


def measure(ranking, relevant, semantic, novelty):
    top = ranking[:10]
    if len(set(top)) != 10 or len(relevant) == 0:
        raise ValueError("Expected ten distinct items and nonempty relevance")
    values = ranking_metrics(top, relevant)
    values["mrr10"] = values.pop("mrr")
    if values["mrr10"]:
        values["mrr"] = values["mrr10"]
    else:
        hits = np.flatnonzero(np.isin(ranking, relevant))
        if not len(hits):
            raise ValueError("Relevant item missing from full catalog")
        values["mrr"] = 1. / (1 + int(hits[0]))
    values["ild"] = intra_list_diversity(topic_similarity(semantic[top]), np.arange(10))
    values["novelty"] = float(novelty[top].mean())
    return values


def evaluate(name, reference, query, labels, features, cfg, historical):
    if query.multiply(labels).nnz or (historical and reference is not query):
        raise ValueError("Invalid query or target isolation")
    index = CollaborativeIndex.fit(reference)
    pop = training_popularity(reference)
    novelty = novelty_bits(pop)
    records = []
    coverage = {mode: set() for mode in MODES}
    for row, ranks in rankings(query, index, features, pop, cfg, historical):
        truth = labels[row].indices
        known = set(query[row].indices)
        for mode, ranking in ranks.items():
            if len(ranking) != len(pop) - len(known) or known.intersection(ranking[:10]):
                raise ValueError("Eligibility violated")
            coverage[mode].update(ranking[:10])
            records.append(dict(row=row, model=mode, **measure(ranking, truth, features.semantic, novelty)))
        if row % 1000 == 0:
            print(name, row, flush=True)
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / f"{name}.csv", index=False)
    result = frame.drop(columns="row").groupby("model").mean().to_dict("index")
    for mode in MODES:
        result[mode].update(coverage=len(coverage[mode]) / len(pop), papers=len(coverage[mode]))
    return dict(users=query.shape[0], reference_users=reference.shape[0], reference_nnz=reference.nnz,
                targets=labels.nnz, metrics=result)


def run():
    cfg, users, ref, features = setup()
    rest, cohort, seeds = cold_split(ref, cfg)
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez(OUT / "cohort.npz", reference=users[rest], cohort=users[cohort], seeds=seeds)
    labels = checked_labels(users, ref, cfg["seed"])
    report = dict(protocol=cfg, versions=[platform.python_version(), np.__version__, pd.__version__,
                                         scipy.__version__, sklearn.__version__],
                  fingerprints={p.name: file_sha256(p) for p in
                                [DATA / f"{name}.csv" for name in ("papers", "train", "validation", "test")]
                                + [FEATURES / "lsa.npy", FEATURES / "tfidf.npz", Path(__file__),
                                   CONFIG / "final_protocol.json"]})
    report["warm"] = evaluate("warm", ref, ref, labels, features, cfg, True)
    print(report["warm"], flush=True)
    total = ref[cohort] + labels[cohort]
    for count in cfg["seeds"]:
        query = ref[cohort].copy()
        query.data.fill(0)
        query.eliminate_zeros()
        if count:
            query = query.tolil()
            query[np.arange(len(cohort))[:, None], seeds[:, :count]] = 1
            query = query.tocsr()
        if query.nnz != count * len(cohort) or query.multiply(labels[cohort]).nnz:
            raise ValueError("Invalid seed exposure")
        name = f"cold_{count}"
        report[name] = evaluate(name, ref[rest], query, total - query, features, cfg, False)
    (OUT / "quality.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
