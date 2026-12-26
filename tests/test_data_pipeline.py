"""Synthetic tests for parser, ID mapping, encoding and holdout invariants."""

import pandas as pd
import pytest

from ml.data_pipeline import (
    counted_rows, invalid_utf8, load_papers, normalize_text, repair_utf8,
    split_interactions, validate_splits,
)


def test_counted_rows_accept_zero_and_zero_based_ids(tmp_path):
    path = tmp_path / "users.dat"
    path.write_text("2 0 3\n0\n1 2\n", encoding="utf-8")
    assert counted_rows(path, 4) == [[0, 3], [], [2]]


@pytest.mark.parametrize("text", ["2 0\n", "2 1 1\n", "1 4\n", "1 -1\n", "\n"])
def test_counted_rows_reject_invalid_records(tmp_path, text):
    path = tmp_path / "bad.dat"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="bad.dat:1"):
        counted_rows(path, 4)


def test_bow_validation(tmp_path):
    path = tmp_path / "mult.dat"
    path.write_text("2 0:3 3:1\n0\n", encoding="utf-8")
    assert counted_rows(path, 4, bow=True) == [[0, 3], []]
    path.write_text("1 0:0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        counted_rows(path, 4, bow=True)


def test_csv_mapping_and_external_id_preservation(tmp_path):
    path = tmp_path / "raw-data.csv"
    path.write_text(
        "doc.id,title,citeulike.id,raw.title,raw.abstract\n"
        "1,first,5e+05,First,Abstract\n2,second,42,Second,Abstract\n",
        encoding="utf-8",
    )
    result = load_papers(path)
    assert [int(row["doc.id"]) - 1 for row in result] == [0, 1]
    assert result[0]["citeulike.id"] == "5e+05"
    path.write_text(path.read_text().replace("2,second", "3,second"), encoding="utf-8")
    with pytest.raises(ValueError, match="consecutive"):
        load_papers(path)


def test_utf8_repair_and_whitespace():
    raw = b"Caf\xc3\xa9 \xff\n text".decode("utf-8", errors="surrogateescape")
    assert invalid_utf8(raw)
    assert repair_utf8(raw) == "Café \ufffd\n text"
    assert normalize_text(raw) == "Café \ufffd text"
    assert not invalid_utf8(repair_utf8(raw))


def fixture_interactions():
    return pd.DataFrame(
        [(user, paper) for user, size in [(0, 10), (1, 13), (2, 21)] for paper in range(size)],
        columns=["historical_user_id", "paper_id"],
    )


def test_split_exact_counts_and_no_leakage():
    original = fixture_interactions()
    result = split_interactions(original)
    sizes = result.groupby(["historical_user_id", "split"]).size().unstack()
    assert list(sizes.loc[0, ["train", "validation", "test"]]) == [7, 1, 2]
    assert list(sizes.loc[1, ["train", "validation", "test"]]) == [10, 1, 2]
    assert list(sizes.loc[2, ["train", "validation", "test"]]) == [15, 2, 4]
    validate_splits(original, result)
    assert not result.duplicated(["historical_user_id", "paper_id"]).any()


def test_split_reproducible_and_independent_of_input_order():
    original = fixture_interactions()
    expected = split_interactions(original)
    pd.testing.assert_frame_equal(expected, split_interactions(original.sample(frac=1, random_state=7)))
    assert not expected.equals(split_interactions(original, seed=43))


def test_duplicate_interactions_rejected():
    original = fixture_interactions()
    duplicate = pd.concat([original, original.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        split_interactions(duplicate)


def test_missing_interaction_detected():
    original = fixture_interactions()
    with pytest.raises(ValueError, match="missing"):
        validate_splits(original, split_interactions(original).iloc[:-1])


def test_insufficient_user_history_rejected():
    original = pd.DataFrame({"historical_user_id": [0, 0], "paper_id": [0, 1]})
    with pytest.raises(ValueError, match="at least three"):
        split_interactions(original)
