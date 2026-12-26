import json
import numpy as np
import pytest
from scipy import sparse

from experiments.diversity_validation import select_weight
from ml.advanced import Recommender
from ml.content import ContentConfig, ContentFeatures
from ml.diversity import intra_list_diversity, rerank, topic_similarity


@pytest.fixture(scope="module")
def engine():
    texts = ["ocean coral biology", "ocean coral reefs", "neural networks", "ocean ecology"]
    texts += ["galaxy telescope astronomy"] * 10
    features = ContentFeatures.fit(texts, ContentConfig(min_df=1, n_components=3))
    history = np.zeros((4, len(texts)))
    for row, papers in enumerate([[0, 1], [0, 3], [2, 4], [2, 5]]):
        history[row, papers] = 1
    return Recommender(features, sparse.csr_matrix(history), q=20, alpha=.5, weight=.7)


def test_mmr_penalizes_duplicate_and_preserves_first():
    sim = topic_similarity(np.array([[1., 0], [1., 0], [0., 1]]))
    order, overlap = rerank([1, .95, .8], sim, .7)
    assert order.tolist() == [0, 2, 1] and overlap == [0, 0, 1]
    assert intra_list_diversity(sim, order[:2]) == 1
    assert rerank([1, .95, .8], sim, 1)[0].tolist() == [0, 1, 2]
    assert intra_list_diversity(sim, order) == pytest.approx(2/3)
    with pytest.raises(ValueError):
        rerank([1, .95, .8], sim, 1.1)


def test_selection_guardrail():
    metrics = {1.: dict(ndcg=.2, ild=.4), .7: dict(ndcg=.18, ild=.6)}
    assert select_weight(metrics) == 1
    metrics[.85] = dict(ndcg=.19, ild=.5)
    assert select_weight(metrics) == .85


@pytest.mark.parametrize("mode", ["popularity", "content", "collaborative", "hybrid", "diverse"])
def test_modes(engine, mode):
    results = engine.recommend([0, 0], mode=mode)
    ids = {r["paper_id"] for r in results}
    assert len(ids) == len(results) == 10 and 0 not in ids
    assert all(r["explanation"] for r in results)
    assert results == engine.recommend([0], mode=mode)
    json.dumps(results)


@pytest.mark.parametrize("interests", ["", "zzzzunknown"])
def test_zero_history(engine, interests):
    result = engine.recommend(interests=interests)
    assert result == engine.recommend(mode="popularity")
    assert result[0]["evidence"]["training_bookmarks"] == 2
    assert "terms" not in result[0]["evidence"]


def test_interests_without_seeds(engine):
    first = engine.recommend(interests="coral")[0]
    assert first["paper_id"] in [0, 1]
    assert first["evidence"]["source"] == "content_only_fallback"
    assert first["evidence"]["terms"][0]["explicit"]
    assert "coral" in first["explanation"] and "supporters" not in first["evidence"]


def test_explanation_support(engine):
    results = engine.recommend([0])
    evidence = next(r["evidence"] for r in results if r["paper_id"] == 1)
    assert evidence["supporters"] == 1 and evidence["neighbors"] == 2
    assert evidence["weighted_vote"] == pytest.approx(.5)
    assert evidence["max_prior_similarity"] >= 0
    assert all(t["term"] in {"ocean", "coral", "ocean coral"} and t["contribution"] > 0
               for t in evidence["terms"])
    assert "neighbor_ids" not in evidence
    assert engine.recommend([0, 1], reference_row=0)[0]["evidence"]["neighbors"] == 1


@pytest.mark.parametrize("count", [1, 3, 5])
def test_external_seeds(engine, count):
    seeds = list(range(count))
    assert not set(seeds).intersection(r["paper_id"] for r in engine.recommend(seeds))


def test_boundaries(engine):
    assert engine.recommend(range(14)) == []
    for ids in [[-1], [14], [1.5]]:
        with pytest.raises(ValueError):
            engine.recommend(ids)
