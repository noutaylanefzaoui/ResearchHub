"""Hand-calculated and synthetic tests of the weighted user-based KNN model."""

import numpy as np
import pytest
from scipy import sparse

from ml.collaborative import CollaborativeIndex, Neighbors
from ml.content import rank_top_k, training_popularity


def fixture_history():
    # User 0 has catalog papers 0 and 1; user 1 overlaps 0, user 2 overlaps both.
    # User 3 has no overlap; user 4 is empty.
    return sparse.csr_matrix([
        [1, 1, 0, 0, 0],
        [1, 0, 1, 0, 0],
        [1, 1, 0, 1, 0],
        [0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0],
    ], dtype=np.float32)


def test_cosine_similarity_exact_and_exclude_self():
    history = fixture_history()
    index = CollaborativeIndex.fit(history)
    similarities = index.similarities(history[:1])[0]
    np.testing.assert_allclose(similarities, [1, .5, 2 / np.sqrt(6), 0, 0], atol=1e-6)
    neighbors = index.select_neighbors(similarities, 20, exclude_row=0)
    np.testing.assert_array_equal(neighbors.rows, [2, 1])
    assert np.all(neighbors.similarities > 0)


def test_weighted_votes_match_hand_calculation():
    index = CollaborativeIndex.fit(fixture_history())
    scores, neighbors = index.recommendation_scores(fixture_history()[:1], 20, exclude_row=0)
    s2, s1 = neighbors.similarities.astype(float)
    np.testing.assert_allclose(scores, [1, s2 / (s1+s2), s1 / (s1+s2), s2 / (s1+s2), 0])
    ranked = rank_top_k(scores, np.array([0, 1]), training_popularity(fixture_history()), k=3)
    np.testing.assert_array_equal(ranked, [3, 2, 4])


def test_q_truncation_equals_direct_selection():
    history = fixture_history()
    index = CollaborativeIndex.fit(history)
    all_neighbors = index.select_neighbors(index.similarities(history[:1])[0], 100, 0)
    direct = index.select_neighbors(index.similarities(history[:1])[0], 1, 0)
    np.testing.assert_array_equal(index.score_neighbors(all_neighbors, 1), index.score_neighbors(direct))
    assert index.score_neighbors(direct)[2] == 0
    assert index.score_neighbors(direct)[3] == 1


def test_equal_similarity_uses_reference_row_order():
    index = CollaborativeIndex.fit(fixture_history())
    neighbors = index.select_neighbors(np.array([1., .5, .5, .5, 0.]), 2, 0)
    np.testing.assert_array_equal(neighbors.rows, [1, 2])


def test_no_overlap_falls_back_to_training_popularity():
    history = fixture_history()
    index = CollaborativeIndex.fit(history)
    scores, neighbors = index.recommendation_scores(history[3:4], 20, exclude_row=3)
    assert len(neighbors.rows) == 0 and not scores.any()
    ranked = rank_top_k(scores, np.array([4]), training_popularity(history), k=2)
    np.testing.assert_array_equal(ranked, [0, 1])


def test_new_query_with_no_historical_identity_has_no_self_exclusion():
    history = fixture_history()
    index = CollaborativeIndex.fit(history)
    scores, neighbors = index.recommendation_scores(history[:1], 1)
    np.testing.assert_array_equal(neighbors.rows, [0])
    np.testing.assert_array_equal(scores, [1, 1, 0, 0, 0])


def test_binary_validation_and_invalid_neighbors():
    with pytest.raises(ValueError, match="binary"):
        CollaborativeIndex.fit(sparse.csr_matrix([[2, 0]]))
    index = CollaborativeIndex.fit(fixture_history())
    with pytest.raises(ValueError, match="binary"):
        index.similarities(sparse.csr_matrix([[2, 0, 0, 0, 0]]))
    with pytest.raises(ValueError):
        index.score_neighbors(Neighbors(np.array([0, 0]), np.array([.5, .5])))
    with pytest.raises(ValueError):
        index.score_neighbors(Neighbors(np.array([1]), np.array([0.])))
    with pytest.raises(ValueError):
        index.select_neighbors(np.array([1, .5, 0, 0, 0]), 0)
