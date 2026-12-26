# M2 — CiteULike-a data pipeline and quality audit

Executed on 2026-12-26 using Python 3.12 and the pinned foundation dependencies.

## Provenance and scope

Source: [CiteULike-a](https://github.com/js05212/citeulike-a/tree/91b603922d7f2d3db18071d4798bf78c9c5d1680), revision `91b603922d7f2d3db18071d4798bf78c9c5d1680`. The source README credits Hao Wang, Binyi Chen and Wu-Jun Li, *Collaborative Topic Regression with Social Regularization* (IJCAI 2013), and Wang and Blei's earlier work. The pinned checkout contains no explicit license file; public availability is not treated as permission to redistribute the publication catalog or user histories. Raw and processed data, plots containing dataset labels and model artifacts remain local and ignored. Only code, provenance and aggregate observations are committed.

| Source file | Interpretation |
|---|---|
| users.dat | One count-prefixed list of zero-based paper IDs per historical user |
| raw-data.csv | One-based doc.id, external CiteULike ID, title and abstract |
| tags.dat | Zero-based tag ID determined by line order |
| item-tag.dat | Count-prefixed tag IDs, one row per paper |
| mult.dat | Count-prefixed term-ID/frequency pairs, one row per paper |
| vocabulary.dat | Supplied term labels, indexed 0–7999 |
| citations.dat | Count-prefixed paper adjacency lists; not used for core ranking |

## Observed statistics

| Metric | Actual value |
|---|---:|
| Historical researchers | 5,551 |
| Publications | 16,980 |
| User–paper interactions | 204,986 |
| Source README interaction count | 204,987 |
| Difference (observed minus README) | −1 |
| Duplicate user–paper interactions | 0 |
| Interaction density | 0.217478% |
| Matrix sparsity | 99.782522% |
| Bookmarks per user (min / median / mean / max) | 10 / 22 / 36.93 / 403 |
| Bookmarks per paper (min / median / mean / max) | 1 / 9 / 12.07 / 321 |
| Distinct supplied tag labels | 46,391 |
| Paper–tag associations | 239,253 |
| Publications without tags | 3,461 |
| Vocabulary terms | 8,000 |
| Publications without bag-of-words terms | 0 |
| Citation adjacency entries | 89,418 |
| Citation self-links | 96 |
| Asymmetric adjacency entries | 0 |
| Publications without citation edges | 5,266 |

The count of 204,986 is the sum of the independently parsed, validated user rows, not a copied README statistic. Every count prefix equals its actual number of IDs, and no repeated IDs or out-of-range references were found; the one-interaction difference remains unexplained rather than inventing a record. Citation adjacency is symmetric, including self-links. Since the graph is not in our approved model scope, it is audited but not incorporated.

The most frequent supplied labels include review, bioinformatics, network, evolution and networks. Tags reflect user-provided indexing rather than a controlled taxonomy; singular/plural variants are not merged in this audit. The supplied vocabulary document-frequency analysis reveals common general words as well as domain words; TF-IDF is deliberately deferred to the feature-engineering milestone.

## Data quality and preprocessing decisions

- Canonical internal `paper_id = doc.id - 1` (0–16,979). CSV IDs are checked to be consecutive, and all DAT publication row counts align with the CSV. Historical user IDs are assigned from zero-based row order; they are not registered application accounts.
- External `citeulike_id` is preserved verbatim as a string, including one value in scientific notation. It is not the internal ID, and it must be read with a string dtype.
- No empty fields were found in the five source CSV columns. All document IDs, external IDs and titles are distinct. There are 16,965 distinct raw abstracts among 16,980 records (15 excess rows sharing abstracts). Retain distinct publication IDs rather than dropping records and breaking interaction mappings.
- 13 abstracts contain invalid UTF-8 bytes. Source bytes remain unchanged; decode with surrogateescape during auditing and use Unicode replacement characters only for undecodable sequences in processed output. Preserve original title/abstract text as far as possible and create a whitespace-normalized combined title/abstract text field. No stemming, tokenization, TF-IDF or LSA is performed yet.
- Missing tags represent absent metadata, not negative preferences. Preserve all papers, allowing zero tag associations. Do not fabricate authors, DOIs, journals, publication dates or interaction timestamps.
- All DAT count prefixes, unique within-row IDs, zero-based ID bounds and positive term frequencies are verified. The seven source files have SHA-256 fingerprints in the generated audit and below.

## Experimental holdout

Seed 42, deterministic NumPy Generator. Sort unique interactions by historical user and paper ID before individually permuting each user's known bookmarks. Allocate floor(n/10) to validation and floor(n/5) to test (minimum 1 each); training receives the remainder.

| Partition | Interactions | Actual proportion | Users |
|---|---:|---:|---:|
| Train | 147,698 | 72.05% | 5,551 |
| Validation | 18,327 | 8.94% | 5,551 |
| Test | 38,961 | 19.01% | 5,551 |
| Total | 204,986 | 100% | 5,551 |

The requested 70/10/20 scheme is a per-user target, not a globally exact ratio. Flooring across many small user histories produces the observed proportions. Every pair appears exactly once across the three partitions, every user appears in all three, and union membership matches the original interactions. Validation must select hyperparameters using training data and NDCG@10 only. Final test labels remain hidden until evaluation. All model fitting from interaction data must read only its allowed partition(s). No interaction timestamps are available, so a temporal split is not possible. Unobserved interactions are not explicit dislikes.

This initial warm-catalog split is distinct from the researcher-disjoint cold-start protocol, which will be implemented during advanced strategy evaluation.

## Reproducibility

From the repository root with its venv activated:

```bash
python scripts/acquire_data.py
python -m ml.data_pipeline
python -m pytest -q
```

Local outputs:

- `data/processed/papers.csv` — internal/external IDs, repaired title and abstract, normalized text.
- `interactions.csv`, `paper_tags.csv`, `tags.csv` in the same directory — explicit identity mappings.
- `splits.csv` — complete deterministic split manifest; `train.csv`, `validation.csv`, `test.csv` — separate partition files to minimize accidental leakage.
- `experiments/results/data_audit/audit.json` — full audit including per-field completeness, source hashes and most frequent labels/terms.
- `user_bookmarks.png`, `paper_popularity.png`, `top_tags.png` in the same results directory — generated EDA figures.

For loading papers with Pandas, use `pd.read_csv("data/processed/papers.csv", dtype={"citeulike_id": str}, keep_default_na=False)`. For training, load the train partition only; never fit models on `interactions.csv` or the full split manifest.

This is a data-pipeline audit, not a recommendation-performance experiment.

### Source fingerprints (SHA-256)

| File | SHA-256 |
|---|---|
| `users.dat` | `53211d82c14ff261e595634d285ed9fbf8049cf81dcb751d924d695b9612a02c` |
| `raw-data.csv` | `10b7a15ac2f7f1e03c6c8229c1398b716b89edfd199dbbdb7be547345d51c50f` |
| `tags.dat` | `c02b3e5ee1a57f88f3a598b2040018bb198f54cd0c11116fa7a0db905b6f60e3` |
| `item-tag.dat` | `0f7b432796a5038ed2631c02b99d70e636123673afc11bf9e051de5b49467890` |
| `mult.dat` | `20518265834796b68e81c16ecd06ff064ea14685515bab3d160f20d5f027b960` |
| `vocabulary.dat` | `f3ffa75f7524a9ff2ecc2a0cb1a0f29f4d46e32f17bc8e2f8472a1c7c814f319` |
| `citations.dat` | `78458ba6b6f013552c43f47dbec1c2d19073820155c40567744cd8a038044364` |

## Verification evidence

- Full data pipeline executed twice from the pinned checkout; all eight processed CSV files and the audit JSON produced identical SHA-256 fingerprints across reruns.
- 25 automated tests passed (11 foundation tests plus 14 data-pipeline tests).
- Verified the partition CSVs exactly match their assigned manifest rows, every catalog ID is retained, all 16,980 external ID strings are unique and nonempty normalized text is present for every paper.
- Verified raw files, processed files and generated reports are excluded by Git. No model fitting or experimental performance measurements have been performed.
