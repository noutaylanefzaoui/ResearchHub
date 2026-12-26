"""Candidate normalization, fusion, fallback, and input-isolation checks."""

import json
import numpy as np
import pytest

from experiments.hybrid_validation import validate
from ml.content import file_sha256, rank_top_k
from ml.hybrid import collaborative_has_support, eligible_mask, fuse_normalized, normalize_scores


def test_normalization_ignores_excluded_paper_extremes():
    mask = eligible_mask(4, np.array([0]))
    normalized, informative = normalize_scores(np.array([100, 2, 4, 6]), mask)
    assert informative
    np.testing.assert_allclose(normalized, [0, 0, .5, 1])


def test_hybrid_hand_calculation():
    mask = eligible_mask(4, np.array([0]))
    result = fuse_normalized(np.array([100, .2, .6, 1.]), np.array([99, 3, 2, 1]), mask, .25)
    assert result.mode == "hybrid"
    np.testing.assert_allclose(result.scores, [0, .75, .5, .25])
    ranked = rank_top_k(result.scores, np.array([0]), np.ones(4), k=3)
    np.testing.assert_array_equal(ranked, [1, 2, 3])


@pytest.mark.parametrize("alpha", [.25, .5, .75])
def test_single_informative_component_does_not_get_diluted(alpha):
    mask = np.array([False, True, True])
    cf = fuse_normalized(np.array([100, 3, 3]), np.array([100, 0, 2]), mask, alpha)
    cb = fuse_normalized(np.array([100, 0, 2]), np.array([100, 3, 3]), mask, alpha)
    assert cf.mode == "collaborative_only_fallback"
    assert cb.mode == "content_only_fallback"
    np.testing.assert_array_equal(cf.scores, [0, 0, 1])
    np.testing.assert_array_equal(cb.scores, [0, 0, 1])


def test_both_constant_score_vectors_fall_back_to_popularity():
    mask = eligible_mask(4, np.array([0]))
    result = fuse_normalized(np.ones(4), np.zeros(4), mask, .5)
    assert result.mode == "popularity_fallback" and not result.scores.any()
    ranked = rank_top_k(result.scores, np.array([0]), np.array([100, 3, 4, 5]), k=2)
    np.testing.assert_array_equal(ranked, [3, 2])


def test_no_eligible_collaborative_support():
    mask = eligible_mask(3, np.array([0]))
    assert not collaborative_has_support(np.array([1, 0, 0]), mask)
    assert collaborative_has_support(np.array([1, 0, .1]), mask)


def test_invalid_normalization_inputs():
    with pytest.raises(ValueError):
        normalize_scores(np.array([0, np.nan]), np.array([True, True]))
    with pytest.raises(ValueError):
        eligible_mask(3, np.array([3]))
    with pytest.raises(ValueError):
        fuse_normalized(np.ones(3), np.ones(3), np.ones(3, dtype=bool), 1.1)
    empty, useful = normalize_scores(np.array([1, 2]), np.array([False, False]))
    assert not useful and not empty.any()


def test_validation_refuses_mismatched_M3_fingerprints_without_test_labels(tmp_path):
    for file in ("papers.csv", "train.csv", "validation.csv"):
        (tmp_path / file).write_text("header\n1\n", encoding="utf-8")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"provenance": {
        "catalog_sha256": "wrong", "training_sha256": file_sha256(tmp_path/"train.csv"),
        "validation_sha256": file_sha256(tmp_path/"validation.csv")
    }}))
    assert not (tmp_path / "test.csv").exists()
    with pytest.raises(ValueError, match="fingerprints"):
        validate(tmp_path, tmp_path / "artifacts", tmp_path / "results", config)
