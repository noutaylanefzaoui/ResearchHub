"""Audit stored measurements and compare online and offline code on known histories."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.benchmark import Ranker
from experiments.final_evaluation import MODES, OUT, rankings, read, setup
from ml.advanced import Recommender


def verify():
    cfg, users, history, features = setup()
    quality = read(OUT / "quality.json")
    perf = read(OUT / "performance.json")
    assert quality["protocol"] == cfg
    cohort = np.load(OUT / "cohort.npz")
    assert not np.intersect1d(cohort["reference"], cohort["cohort"]).size
    assert np.array_equal(np.union1d(cohort["reference"], cohort["cohort"]), users)
    for key in ["warm", *[f"cold_{n}" for n in cfg["seeds"]]]:
        data = pd.read_csv(OUT / f"{key}.csv")
        assert len(data) == len(MODES) * quality[key]["users"]
        assert not data.duplicated(["row", "model"]).any()
        assert not data.isna().any().any()
        assert (data.mrr >= data.mrr10).all()
        for mode, group in data.groupby("model"):
            assert len(group) == quality[key]["users"]
            for k, v in group.drop(columns=["model", "row"]).mean().items():
                assert abs(v - quality[key]["metrics"][mode][k]) < 1e-12
    assert len({json.dumps(v, sort_keys=True) for v in quality["cold_0"]["metrics"].values()}) == 1
    for size, result in perf["scales"].items():
        times = pd.read_csv(OUT / f"size_{size}/times.csv")
        for mode in MODES:
            stats = result["modes"][mode]
            assert len(times) == stats["requests"] == cfg["requests"] * cfg["repeats"]
            assert np.isclose(times[mode].median(), stats["median_ms"])
            assert np.isclose(times[mode].quantile(.95), stats["p95_ms"])
    engine = Recommender(features, history, q=cfg["q"], alpha=cfg["alpha"], weight=cfg["selected_lambda"])
    ranker = Ranker(history, features.lexical, features.semantic, cfg)
    # The first 12 rows have identical historical row indices in the full reference.
    for row, ranks in rankings(history[:12], engine.index, features, engine.pop, cfg, True):
        for mode in MODES:
            actual = engine.recommend(history[row].indices, mode=mode, reference_row=row)
            expected = ranks[mode][:10].tolist()
            assert [item["paper_id"] for item in actual] == expected
            assert ranker.rank(mode, row).tolist() == expected
    print("Verified per-user quality means, cold split, timings and 60 real ranking comparisons.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        verify()
