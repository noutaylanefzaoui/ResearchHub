"""Test content features, profiles, deterministic ranking and validation isolation."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from experiments.content_validation import validate
from ml.content import (
    ContentConfig, ContentFeatures, build_profiles, fuse_content, interaction_matrix,
    latent_topic_descriptors, profile_keywords, rank_top_k, score_profiles, training_popularity,
)

TEXTS = [
    "neural neural networks learning",
    "neural networks classification",
    "ocean marine fish biology",
    "marine ocean ecology",
    "neural learning classification",
    "ocean fish ecology",
]


def features():
    return ContentFeatures.fit(TEXTS, ContentConfig(min_df=1, max_features=100, n_components=3))


def test_tfidf_lsa_shapes_norms_and_local_persistence(tmp_path):
    content = features()
    assert content.lexical.shape[0] == len(TEXTS)
    assert content.semantic.shape == (len(TEXTS), 3)
    np.testing.assert_allclose(sparse.linalg.norm(content.lexical, axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(content.semantic, axis=1), 1, atol=1e-6)
    assert "neural networks" in content.vectorizer.vocabulary_
    content.save(tmp_path, {"catalog_sha256": "synthetic"})
    loaded = ContentFeatures.load(tmp_path)
    np.testing.assert_allclose(loaded.lexical.toarray(), content.lexical.toarray())
    np.testing.assert_array_equal(loaded.semantic, content.semantic)


def test_profile_equals_normalized_mean_and_matches_similar_text():
    content = features()
    history = sparse.csr_matrix([[1, 1, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0]], dtype=np.float32)
    profile = build_profiles(history, content)
    expected = content.lexical[[0, 1]].mean(axis=0).A.ravel()
    expected /= np.linalg.norm(expected)
    np.testing.assert_allclose(profile.lexical[0].toarray().ravel(), expected, atol=1e-6)
    semantic_average = content.semantic[[0, 1]].mean(axis=0)
    semantic_average /= np.linalg.norm(semantic_average)
    np.testing.assert_allclose(profile.semantic[0], semantic_average, atol=1e-6)
    lexical, semantic = score_profiles(profile, content)
    assert lexical[0, 4] > lexical[0, 5]
    assert lexical[1, 5] > lexical[1, 4]
    assert ((semantic >= 0) & (semantic <= 1)).all()
    a, b = score_profiles(profile, content, 1, 2)
    np.testing.assert_allclose(a, lexical[1:2])
    np.testing.assert_allclose(b, semantic[1:2], atol=1e-6)


def test_mixture_and_validation():
    lexical = np.array([0.8, 0.2])
    semantic = np.array([0.4, 1.0])
    np.testing.assert_allclose(fuse_content(lexical, semantic, 0.5), [0.6, 0.6])
    np.testing.assert_allclose(fuse_content(lexical, semantic, 1.0), lexical)
    with pytest.raises(ValueError):
        fuse_content(lexical, semantic, 1.5)


def test_matrix_sorted_ids_binary_and_training_popularity():
    train = pd.DataFrame({"historical_user_id": [9, 2, 9], "paper_id": [0, 1, 1]})
    users, history = interaction_matrix(train, 4)
    np.testing.assert_array_equal(users, [2, 9])
    np.testing.assert_array_equal(history.toarray(), [[0, 1, 0, 0], [1, 1, 0, 0]])
    np.testing.assert_array_equal(training_popularity(history), [1, 2, 0, 0])
    with pytest.raises(ValueError, match="duplicate"):
        interaction_matrix(pd.concat([train, train.iloc[[0]]]), 4)
    with pytest.raises(ValueError, match="range"):
        interaction_matrix(train, 1)


def test_top_k_exclusion_popularity_and_id_tie_break():
    scores = np.array([1., .9, .9, .9, .3, .9])
    popularity = np.array([100, 5, 10, 10, 100, 10])
    actual = rank_top_k(scores, np.array([0, 2]), popularity, k=3)
    np.testing.assert_array_equal(actual, [3, 5, 1])


def test_partial_ranking_matches_full_order_with_many_ties():
    rng = np.random.default_rng(42)
    scores = rng.integers(0, 5, 100).astype(float)
    popularity = rng.integers(0, 10, 100)
    known = np.array([1, 3, 4, 90])
    ids = np.array([i for i in range(100) if i not in known])
    expected = ids[np.lexsort((ids, -popularity[ids], -scores[ids]))][:10]
    np.testing.assert_array_equal(rank_top_k(scores, known, popularity), expected)


def test_empty_profile_yields_popularity_fallback():
    content = features()
    history = sparse.csr_matrix((1, len(TEXTS)), dtype=np.float32)
    profile = build_profiles(history, content)
    lexical, semantic = score_profiles(profile, content)
    assert not lexical.any() and not semantic.any()
    popularity = np.array([1, 5, 8, 3, 2, 9])
    np.testing.assert_array_equal(rank_top_k(lexical[0], np.array([], dtype=int), popularity, 2), [5, 2])


def test_invalid_scores_and_less_than_k_eligible():
    with pytest.raises(ValueError, match="Nonfinite"):
        rank_top_k(np.array([np.nan]), np.array([], dtype=int), np.array([1]))
    np.testing.assert_array_equal(
        rank_top_k(np.array([.1, .2]), np.array([1]), np.array([1, 1]), 10), [0]
    )


def test_validation_rejects_overlapping_training_labels(tmp_path):
    pd.DataFrame({"paper_id": [0, 1], "citeulike_id": ["10", "11"], "text": ["neural network", "marine fish"]}).to_csv(tmp_path / "papers.csv", index=False)
    shared = pd.DataFrame({"historical_user_id": [0], "paper_id": [0]})
    shared.to_csv(tmp_path / "train.csv", index=False)
    shared.to_csv(tmp_path / "validation.csv", index=False)
    # No test.csv exists: validation may never require it.
    with pytest.raises(ValueError, match="overlap"):
        validate(tmp_path, tmp_path / "artifacts", tmp_path / "results")


def test_interpretable_profile_descriptors_and_zero_profile():
    content = features()
    history = sparse.csr_matrix([[1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]], dtype=np.float32)
    profiles = build_profiles(history, content)
    keywords = profile_keywords(profiles, content, 0, 3)
    assert len(keywords) == 3
    assert keywords[0]["weight"] >= keywords[1]["weight"] >= keywords[2]["weight"]
    assert any("neural" in item["term"] for item in keywords)
    topics = latent_topic_descriptors(profiles, content, 0, 2, 3)
    assert len(topics) == 2 and all(topic["terms"] for topic in topics)
    assert abs(topics[0]["coordinate"]) >= abs(topics[1]["coordinate"])
    assert profile_keywords(profiles, content, 1) == []
    assert latent_topic_descriptors(profiles, content, 1) == []
