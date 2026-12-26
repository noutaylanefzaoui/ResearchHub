import numpy as np
import pytest
from scipy import sparse

from experiments.final_evaluation import (MODES, cold_split, evaluate, measure, novelty_bits,
                                          rankings, score_lists)
from ml.advanced import Recommender
from ml.content import ContentConfig, ContentFeatures

CFG = dict(q=2, alpha=.5, selected_lambda=.7, seed=42, pool=12, cold_fraction=.2, seeds=[0, 1, 3, 5])


def test_mrr_beyond_cutoff():
    result = measure(np.arange(12), [10], np.eye(12), np.ones(12))
    assert result["mrr10"] == result["ndcg"] == 0
    assert result["mrr"] == pytest.approx(1/11)
    assert result["ild"] == result["novelty"] == 1


def test_smoothed_novelty():
    bits = novelty_bits(np.array([0, 2]))
    assert bits[0] == 2 and bits[1] == pytest.approx(-np.log2(.75))


def test_cold_split():
    history = sparse.csr_matrix(np.ones((10, 8)))
    rest, cohort, seeds = cold_split(history, CFG)
    assert len(cohort) == 2 and not set(rest).intersection(cohort)
    assert sorted([*rest, *cohort]) == list(range(10))
    assert all(len(set(row)) == 5 for row in seeds)
    np.testing.assert_array_equal(cold_split(history, CFG)[2], seeds)
    with pytest.raises(ValueError):
        cold_split(history[:, :3], CFG)


def test_mmr_suffix():
    semantic = np.eye(16)
    semantic[1] = semantic[0]
    rank = score_lists(np.linspace(1, 0, 16), [15], np.ones(16), semantic, CFG)
    assert rank[0] == 0 and rank[1] == 2
    assert sorted(rank) == list(range(15))
    assert sorted(rank[10:]) == list(rank[10:])


def test_isolation():
    matrix = sparse.eye(10, format="csr")
    with pytest.raises(ValueError):
        evaluate("bad", matrix, matrix, matrix, None, CFG, True)


@pytest.mark.parametrize("historical", [True, False])
def test_match_m5(historical):
    texts = ["ocean biology", "ocean fish", "learning neural", "physics atoms"] * 5
    features = ContentFeatures.fit(texts, ContentConfig(min_df=1, n_components=3))
    history = sparse.csr_matrix(np.eye(4, 20, dtype=np.float32))
    engine = Recommender(features, history, q=2, alpha=.5, weight=.7)
    query = history if historical else sparse.csr_matrix((1, 20), dtype=np.float32)
    for row, ranks in rankings(query, engine.index, features, engine.pop, dict(CFG, pool=100), historical):
        for mode in MODES:
            actual = engine.recommend(query[row].indices, mode=mode,
                                      reference_row=row if historical else None)
            assert [x["paper_id"] for x in actual] == ranks[mode][:10].tolist()


def test_benchmark_matches_engine():
    from experiments.benchmark import Ranker
    features = ContentFeatures.fit(["ocean ecology", "ocean coral", "robotics AI", "graph theory"] * 6,
                                   ContentConfig(min_df=1, n_components=3))
    history = sparse.csr_matrix(np.random.default_rng(9).integers(0, 4, (12, 24)) == 1,
                                dtype=np.float32)
    ranker = Ranker(history, features.lexical, features.semantic, dict(CFG, pool=100))
    engine = Recommender(features, history, q=2, alpha=.5, weight=.7)
    for mode in MODES:
        for row in range(4):
            expected = engine.recommend(history[row].indices, mode=mode, reference_row=row)
            assert ranker.rank(mode, row).tolist() == [r["paper_id"] for r in expected]


def test_nested_sizes():
    from experiments.benchmark import slices
    cfg = dict(seed=42, scales=[.25, .5, 1.], warmup=1, requests=3)
    sizes = list(slices(sparse.csr_matrix(np.ones((20, 40))), cfg))
    for (a, b, q), (c, d, t) in zip(sizes, sizes[1:]):
        assert set(a) < set(c) and set(b) < set(d)
        np.testing.assert_array_equal(a[q], c[t])
