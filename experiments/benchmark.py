"""Serial warm ranking benchmark. Run each size in a fresh Linux process."""
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from experiments.final_evaluation import CONFIG, MODES, OUT, read, score_lists, setup
from ml.advanced import Recommender
from ml.content import rank_top_k
from ml.hybrid import eligible_mask, fuse_normalized


def resident(key="VmRSS"):
    lines = Path("/proc/self/status").read_text().splitlines()
    return int(next(line for line in lines if line.startswith(key + ":")).split()[1]) / 1024


def slices(history, cfg):
    """Nested reference rows and papers with common nonempty query users."""
    rng = np.random.default_rng(cfg["seed"])
    users, papers = [rng.permutation(n) for n in history.shape]
    sizes = [(round(f * len(users)), round(f * len(papers))) for f in cfg["scales"]]
    u, p = sizes[0]
    available = users[:u][history[users[:u]][:, papers[:p]].getnnz(axis=1) > 0]
    queries = rng.choice(available, cfg["requests"] + cfg["warmup"], replace=False)
    for u, p in sizes:
        rows, cols = np.sort(users[:u]), np.sort(papers[:p])
        yield rows, cols, np.searchsorted(rows, queries)


class Ranker:
    """Online scoring from one CSR history. Keep a reusable lexical transpose."""
    def __init__(self, history, lexical, semantic, cfg):
        from ml.collaborative import CollaborativeIndex
        from ml.content import training_popularity
        self.index = CollaborativeIndex.fit(history)
        self.pop = training_popularity(history)
        self.lexical, self.semantic = lexical, semantic
        self.transpose = lexical.T.tocsr()
        self.cfg = cfg

    def rank(self, mode, row):
        query = self.index.history[row]
        known = query.indices
        cfg, pop = self.cfg, self.pop
        if mode == "popularity":
            return rank_top_k(pop, known, pop)
        if mode != "collaborative":
            mean = query.multiply(np.float32(1 / query.nnz))
            profile = normalize(mean @ self.lexical)
            content = (profile @ self.transpose).toarray().ravel().clip(0, 1)
            if mode == "content":
                return rank_top_k(content, known, pop)
        cf, _ = self.index.recommendation_scores(query, cfg["q"], row)
        if mode == "collaborative":
            return rank_top_k(cf, known, pop)
        fused = fuse_normalized(content, cf, eligible_mask(len(pop), known), cfg["alpha"])
        if mode == "hybrid" or fused.mode == "popularity_fallback":
            return rank_top_k(fused.scores, known, pop)
        return score_lists(fused.scores, known, pop, self.semantic, cfg, full=False)


def timed(fn, queries, cfg):
    for row in queries[:cfg["warmup"]]:
        fn(row)
    latencies = []
    workload = queries[cfg["warmup"]:]
    start = perf_counter_ns()
    for _ in range(cfg["repeats"]):
        for row in workload:
            before = perf_counter_ns()
            result = fn(row)
            latencies.append((perf_counter_ns() - before) / 1e6)
            if len(result) != 10:
                raise AssertionError("Incomplete request")
    elapsed = (perf_counter_ns() - start) / 1e9
    return dict(median_ms=float(np.median(latencies)), p95_ms=float(np.percentile(latencies, 95)),
                requests_per_second=len(latencies) / elapsed, requests=len(latencies)), latencies


def worker(folder):
    cfg = read(CONFIG / "final_protocol.json")
    baseline = resident()
    ranker = Ranker(sparse.load_npz(folder / "history.npz"), sparse.load_npz(folder / "terms.npz"),
                    np.load(folder / "lsa.npy"), cfg)
    queries = np.load(folder / "queries.npy")
    summary = dict(shape=ranker.index.history.shape, interactions=ranker.index.history.nnz,
                   baseline_mib=baseline, loaded_mib=resident(), modes={})
    raw = {}
    for mode in MODES:
        summary["modes"][mode], raw[mode] = timed(lambda row: ranker.rank(mode, row), queries, cfg)
    summary.update(peak_mib=resident("VmHWM"), final_mib=resident())
    pd.DataFrame(raw).to_csv(folder / "times.csv", index=False)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))


def benchmark():
    cfg, users, history, features = setup()
    OUT.mkdir(parents=True, exist_ok=True)
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    report = dict(cpu=cpu, platform=platform.platform(), visible_cpus=len(os.sched_getaffinity(0)),
                  threads=1, concurrency=1, scales={})
    for rows, cols, queries in slices(history, cfg):
        folder = OUT / f"size_{len(rows)}"
        folder.mkdir(exist_ok=True)
        sparse.save_npz(folder / "history.npz", history[rows][:, cols])
        sparse.save_npz(folder / "terms.npz", features.lexical[cols])
        np.save(folder / "lsa.npy", features.semantic[cols])
        np.save(folder / "queries.npy", queries)
        np.savez(folder / "membership.npz", researchers=users[rows], papers=cols)
        subprocess.run([sys.executable, "-m", "experiments.benchmark", str(folder)], check=True)
        result = read(folder / "summary.json")
        report["scales"][str(len(rows))] = result
        print(result, flush=True)
    # Time the unmodified application-facing M5 method separately on the full catalog.
    engine = Recommender(features, history, q=cfg["q"], alpha=cfg["alpha"], weight=cfg["selected_lambda"])
    def explained(row):
        return engine.recommend(history[row].indices, reference_row=int(row))
    report["explained_diverse"], raw = timed(explained, queries, cfg)
    pd.DataFrame({"ms": raw}).to_csv(OUT / "explained.csv", index=False)
    (OUT / "performance.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["explained_diverse"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        if len(sys.argv) == 2:
            worker(Path(sys.argv[1]))
        else:
            benchmark()
