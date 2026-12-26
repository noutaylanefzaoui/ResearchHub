"""Hand-computed ranking metrics and edge cases."""

import math

import pytest

from ml.metrics import ranking_metrics


def test_hand_calculated_metrics():
    # Relevant papers at ranks 2 and 4; one additional relevant paper is missing.
    value = ranking_metrics([8, 2, 9, 4, 10], [2, 4, 6], k=5)
    assert value["precision"] == pytest.approx(2 / 5)
    assert value["recall"] == pytest.approx(2 / 3)
    assert value["ndcg"] == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3) + 1 / math.log2(4)))
    assert value["map"] == pytest.approx((1 / 2 + 2 / 4) / 3)
    assert value["mrr"] == pytest.approx(1 / 2)


def test_perfect_ranking_and_cutoff():
    assert ranking_metrics([1, 2, 3, 4], [1, 2, 3, 4], 3) == {
        "precision": 1.0, "recall": .75, "ndcg": 1.0, "map": 1.0, "mrr": 1.0,
    }


def test_no_hit_and_invalid_inputs():
    assert all(v == 0 for v in ranking_metrics([1, 2], [3], 10).values())
    with pytest.raises(ValueError):
        ranking_metrics([1, 1], [1])
    with pytest.raises(ValueError):
        ranking_metrics([1], [])
    with pytest.raises(ValueError):
        ranking_metrics([1], [1], 0)
