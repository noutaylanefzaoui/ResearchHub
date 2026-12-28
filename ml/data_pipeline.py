"""Validate, audit and prepare CiteULike-a without leaking held-out interactions."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Iterable

import numpy as np
import pandas as pd

SOURCE_FILES = (
    "users.dat", "raw-data.csv", "tags.dat", "item-tag.dat",
    "mult.dat", "vocabulary.dat", "citations.dat",
)
REVISION = "91b603922d7f2d3db18071d4798bf78c9c5d1680"
FIELDS = ["doc.id", "title", "citeulike.id", "raw.title", "raw.abstract"]
SEED = 42


def invalid_utf8(value: str) -> bool:
    return any(0xDC80 <= ord(char) <= 0xDCFF for char in value)


def repair_utf8(value: str) -> str:
    """Replace only undecodable byte surrogates; retain all other characters."""
    return value.encode("utf-8", errors="surrogateescape").decode("utf-8", errors="replace")


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", repair_utf8(value)).strip()


def counted_rows(path: Path, upper_bound: int, *, bow: bool = False) -> list[list[int]]:
    """Read count-prefixed DAT records, rejecting malformed, duplicate or invalid IDs."""
    result: list[list[int]] = []
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            tokens = line.split()
            try:
                count = int(tokens[0])
                if bow:
                    pairs = [tuple(map(int, token.split(":"))) for token in tokens[1:]]
                    if any(len(pair) != 2 or pair[1] <= 0 for pair in pairs):
                        raise ValueError("invalid term frequency")
                    ids = [pair[0] for pair in pairs]
                else:
                    ids = [int(token) for token in tokens[1:]]
                if count < 0 or count != len(ids):
                    raise ValueError("declared and actual counts differ")
                if len(ids) != len(set(ids)):
                    raise ValueError("duplicate IDs within row")
                if any(not 0 <= item < upper_bound for item in ids):
                    raise ValueError("ID outside valid zero-based range")
            except (ValueError, IndexError) as error:
                raise ValueError(f"{path.name}:{lineno}: {error}") from error
            result.append(ids)
    return result


def labels(path: Path) -> list[str]:
    values = path.read_text(encoding="utf-8").splitlines()
    if not values or any(not s.strip() for s in values) or len(values) != len(set(values)):
        raise ValueError(f"{path.name}: missing or duplicate labels")
    return values


def load_papers(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", errors="surrogateescape", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Unexpected CSV columns: {reader.fieldnames}")
        rows = list(reader)
    if not rows:
        raise ValueError("Empty catalog")
    for index, row in enumerate(rows):
        if None in row or any(row[key] is None for key in FIELDS):
            raise ValueError(f"Malformed CSV record {index + 1}")
        if int(row["doc.id"]) != index + 1:
            raise ValueError("doc.id must be consecutive 1-based IDs in DAT row order")
    if len({row["citeulike.id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate external publication IDs")
    return rows


def pairs_frame(rows: list[list[int]], first: str, second: str) -> pd.DataFrame:
    return pd.DataFrame(
        [(row_id, item) for row_id, items in enumerate(rows) for item in items],
        columns=[first, second], dtype="int64",
    )


def distribution(values: Iterable[int]) -> dict[str, float | int]:
    array = np.asarray(list(values), dtype=np.int64)
    return {
        "min": int(array.min()), "median": float(np.median(array)),
        "mean": float(array.mean()), "max": int(array.max()),
        "p25": float(np.percentile(array, 25)), "p75": float(np.percentile(array, 75)),
    }


def split_interactions(interactions: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Use sorted IDs and a deterministic, per-user non-temporal 70/10/20 holdout."""
    if interactions.duplicated(["historical_user_id", "paper_id"]).any():
        raise ValueError("Duplicate user-paper interaction")
    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []
    for _, group in interactions.sort_values(["historical_user_id", "paper_id"]).groupby(
        "historical_user_id", sort=True
    ):
        n = len(group)
        if n < 3:
            raise ValueError("Each historical user needs at least three interactions")
        group = group.iloc[rng.permutation(n)].copy()
        n_valid, n_test = max(1, n // 10), max(1, n // 5)
        n_train = n - n_valid - n_test
        group["split"] = (
            ["train"] * n_train + ["validation"] * n_valid + ["test"] * n_test
        )
        parts.append(group)
    if not parts:
        raise ValueError("Empty interaction table")
    result = pd.concat(parts, ignore_index=True).sort_values(
        ["historical_user_id", "paper_id"]
    ).reset_index(drop=True)
    validate_splits(interactions, result)
    return result


def validate_splits(original: pd.DataFrame, split: pd.DataFrame) -> None:
    keys = ["historical_user_id", "paper_id"]
    if split.duplicated(keys).any() or len(split) != len(original):
        raise ValueError("Split contains duplicated or missing interactions")
    if set(map(tuple, original[keys].to_numpy())) != set(map(tuple, split[keys].to_numpy())):
        raise ValueError("Split membership differs from original interactions")
    if set(split["split"]) != {"train", "validation", "test"}:
        raise ValueError("Unexpected split labels")
    counts = split.groupby(["historical_user_id", "split"]).size().unstack(fill_value=0)
    n = counts.sum(axis=1)
    if not (
        (counts["validation"] == (n // 10).clip(lower=1)).all()
        and (counts["test"] == (n // 5).clip(lower=1)).all()
        and (counts["train"] > 0).all()
    ):
        raise ValueError("Per-user holdout counts do not match the protocol")


def source_hashes(root: Path) -> dict[str, str]:
    result = {}
    for name in SOURCE_FILES:
        with (root / name).open("rb") as handle:
            result[name] = hashlib.file_digest(handle, "sha256").hexdigest()
    return result


def verify_source(root: Path) -> None:
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REVISION:
        raise ValueError(f"Dataset revision mismatch: {revision}")
    status = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain"], text=True
    )
    if status:
        raise ValueError("Dataset checkout is modified")


def audit_and_prepare(root: Path, output: Path, reports: Path) -> dict:
    verify_source(root)
    hashes = source_hashes(root)
    papers = load_papers(root / "raw-data.csv")
    n_papers = len(papers)
    tag_labels = labels(root / "tags.dat")
    vocab = labels(root / "vocabulary.dat")
    users = counted_rows(root / "users.dat", n_papers)
    paper_tags = counted_rows(root / "item-tag.dat", len(tag_labels))
    bow = counted_rows(root / "mult.dat", len(vocab), bow=True)
    citations = counted_rows(root / "citations.dat", n_papers)
    if any(len(rows) != n_papers for rows in (paper_tags, bow, citations)):
        raise ValueError("DAT publication row counts differ from CSV catalog")
    interactions = pairs_frame(users, "historical_user_id", "paper_id")
    tags = pairs_frame(paper_tags, "paper_id", "tag_id")
    split = split_interactions(interactions)
    counts = split["split"].value_counts().to_dict()
    popularity = np.bincount(interactions["paper_id"], minlength=n_papers)
    edges = {(a, b) for a, row in enumerate(citations) for b in row}
    tag_freq = Counter(item for row in paper_tags for item in row)
    word_freq = Counter(item for row in bow for item in row)
    top_tags = [(tag_labels[i], n) for i, n in tag_freq.most_common(15)]
    top_words = [(vocab[i], n) for i, n in word_freq.most_common(15)]
    fields = {
        key: {
            "blank": sum(not row[key].strip() for row in papers),
            "distinct": len({row[key] for row in papers}),
            "invalid_utf8_records": sum(invalid_utf8(row[key]) for row in papers),
        }
        for key in FIELDS
    }
    audit = {
        "source_revision": REVISION, "sha256": hashes,
        "historical_users": len(users), "publications": n_papers,
        "user_paper_interactions": len(interactions),
        "source_readme_interactions": 204987,
        "interaction_count_difference": len(interactions) - 204987,
        "duplicate_interactions": int(interactions.duplicated().sum()),
        "density_percent": 100 * len(interactions) / (len(users) * n_papers),
        "sparsity_percent": 100 * (1 - len(interactions) / (len(users) * n_papers)),
        "bookmarks_per_user": distribution(map(len, users)),
        "bookmarks_per_paper": distribution(popularity),
        "papers_without_bookmarks": int((popularity == 0).sum()),
        "csv_fields": fields,
        "duplicate_abstract_excess_rows": n_papers - fields["raw.abstract"]["distinct"],
        "non_digit_external_ids": sum(not row["citeulike.id"].isdigit() for row in papers),
        "invalid_abstract_paper_ids": [i for i, row in enumerate(papers) if invalid_utf8(row["raw.abstract"])],
        "tag_labels": len(tag_labels), "paper_tag_associations": len(tags),
        "papers_without_tags": sum(not row for row in paper_tags),
        "vocabulary_terms": len(vocab), "observed_vocabulary_ids": len(word_freq),
        "bow_papers_without_terms": sum(not row for row in bow),
        "citation_adjacency_entries": len(edges),
        "citation_self_links": sum(a == b for a, b in edges),
        "asymmetric_citation_entries": sum((b, a) not in edges for a, b in edges),
        "papers_without_citation_edges": sum(not row for row in citations),
        "top_tags_by_paper_count": top_tags,
        "top_vocabulary_terms_by_document_frequency": top_words,
        "split_seed": SEED, "split_counts": {key: int(value) for key, value in counts.items()},
        "split_percentages": {key: 100 * value / len(interactions) for key, value in counts.items()},
        "split_users": {key: int(group["historical_user_id"].nunique()) for key, group in split.groupby("split")},
    }
    output.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    cleaned = pd.DataFrame([
        {
            "paper_id": i, "doc_id": int(row["doc.id"]),
            "citeulike_id": row["citeulike.id"],
            "title": repair_utf8(row["raw.title"]), "abstract": repair_utf8(row["raw.abstract"]),
            "text": normalize_text(row["raw.title"] + " " + row["raw.abstract"]),
        } for i, row in enumerate(papers)
    ])
    # Stable bytes across Windows and Linux for the recorded input digests.
    cleaned.to_csv(output / "papers.csv", index=False, lineterminator="\n")
    interactions.to_csv(output / "interactions.csv", index=False, lineterminator="\n")
    tags.to_csv(output / "paper_tags.csv", index=False, lineterminator="\n")
    pd.DataFrame({"tag_id": range(len(tag_labels)), "tag": tag_labels}).to_csv(output / "tags.csv", index=False, lineterminator="\n")
    split.to_csv(output / "splits.csv", index=False, lineterminator="\n")
    for name in ("train", "validation", "test"):
        split.loc[split["split"] == name, ["historical_user_id", "paper_id"]].to_csv(
            output / f"{name}.csv", index=False, lineterminator="\n"
        )
    (reports / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    plot_audit(users, popularity, top_tags, reports)
    return audit


def plot_audit(users: list[list[int]], popularity: np.ndarray, top_tags: list[tuple[str, int]], reports: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist([len(row) for row in users], bins=35, color="#326c96")
    ax.set(xlabel="Bookmarked papers per historical user", ylabel="Number of users", title="Distribution of user activity")
    fig.tight_layout()
    fig.savefig(reports / "user_bookmarks.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(popularity, bins=40, color="#326c96")
    ax.set_yscale("log")
    ax.set(xlabel="Bookmarks per publication", ylabel="Number of publications (log scale)", title="Distribution of publication popularity")
    fig.tight_layout()
    fig.savefig(reports / "paper_popularity.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([x[0] for x in reversed(top_tags)], [x[1] for x in reversed(top_tags)], color="#326c96")
    ax.set(xlabel="Distinct tagged publications", title="Most frequent supplied research tags")
    fig.tight_layout()
    fig.savefig(reports / "top_tags.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/raw/citeulike-a"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--reports", type=Path, default=Path("experiments/results/data_audit"))
    args = parser.parse_args()
    audit = audit_and_prepare(args.source, args.output, args.reports)
    print(json.dumps({key: audit[key] for key in ("historical_users", "publications", "user_paper_interactions", "sparsity_percent", "split_counts")}, indent=2))


if __name__ == "__main__":
    main()
