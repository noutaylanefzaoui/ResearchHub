# M3 — Content-based recommendation and popularity baseline

Executed on 2026-12-26. This is the first recommendation-quality validation milestone, not final testing.

## Model and rationale

The pinned warm catalog contains 16,980 publications. We transform the normalized title/abstract text into an L2-normalized sparse TF-IDF matrix (unigrams/bigrams, min_df=2, max_features=20,000, sublinear term frequency, float32). All fixed catalog text may be used because the warm-catalog protocol assumes publications are available; no held-out interaction labels are used to fit text features. No stop-word removal is applied to the fitted matrix in the approved experiment.

Truncated SVD (100 components, random seed 42) produces latent semantic representations. Normalize each resulting row to unit L2 norm. The observed lexical matrix has shape (16,980, 20,000), 2,800,335 stored nonzero entries; the dense LSA matrix has shape (16,980, 100). The sum of explained variance ratios is approximately 0.100688 (10.07%); this describes the projection and is not a recommendation accuracy metric.

For each historical researcher, build a binary sparse interaction row using only train.csv, aggregate the corresponding known publication vectors by the mean, then L2-normalize the resulting lexical and semantic profiles. An empty history produces zero vectors. Inspectable lexical keywords are the highest weighted terms. Latent axes are described by dominant signed coordinates and high-loading terms of the corresponding sign; these are interpretable directions, not supervised topic names or probabilities. All-stopword phrases are filtered from displayed profile descriptors only, without changing fitted features or ranking scores.

Cosine similarity is the dot product of normalized profiles and document rows. Lexical and semantic scores are clipped to [0, 1] for numerical bounds and to exclude negative latent evidence. Combined score:

```
content_score = beta * lexical_cosine + (1 - beta) * clipped_semantic_cosine
```

Ranking excludes all known training papers, ranks by score descending, training popularity descending, and canonical paper_id ascending. A zero-profile fallback gives training popularity ranking via the same deterministic tie rule. Partial selection includes all candidates tied at the Top-10 boundary, so ties do not depend on arbitrary partition ordering. The baseline is simply training-only per-paper bookmark frequency. Neither implementation uses user or paper IDs as semantic features.

## Validation methodology

- 5,551 users, 16,980 available publications, 147,698 training interactions, 18,327 validation interactions.
- Use identical eligible full catalog and known-paper exclusion for all four models.
- Validate all three approved beta candidates (0.50, 0.70, 1.00); select by macro-averaged NDCG@10. If scores tie exactly, prefer the larger lexical weight.
- Macro-average per-user Precision@10, Recall@10, NDCG@10, MAP@10 and MRR@10. Binary relevance is the user's held-out validation bookmarks; unobserved items are not labeled negative preferences. AP@10 is divided by min(10, number of relevant items); MRR@10 is zero if no hit is in the first 10.
- Training and validation matrices are checked for overlap. Final test.csv is neither read nor used for selection. Precision divides by K; every real catalog recommendation contains 10 distinct eligible IDs.
- Batch 64 users; four computational threads. Lexical matrix stays sparse and per-batch score arrays avoid allocating the complete user-by-paper matrix. Ranking-only performance benchmarking is deferred to M6.

## Actual results

| Model | Precision@10 | Recall@10 | NDCG@10 | MAP@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| popularity | 0.003333 | 0.010624 | 0.007456 | 0.004164 | 0.011317 |
| content_beta_0.50 | 0.020897 | 0.091607 | 0.057997 | 0.036101 | 0.067953 |
| content_beta_0.70 | 0.022897 | 0.103785 | 0.063447 | 0.038980 | 0.071818 |
| content_beta_1.00 | 0.022717 | 0.105792 | 0.064308 | 0.039717 | 0.071648 |

Selected beta: **1.00**, with NDCG@10 = 0.064308, compared to the popularity baseline 0.007456 (about 8.62 times the baseline). The 0.70 variant has slightly higher Precision@10 and MRR@10 than beta 1.00; selection follows the approved primary metric NDCG@10, rather than choosing after looking at alternative metrics or the test split. LSA is implemented, evaluated and retained for semantic profiles and alternative weightings, although its selected content-score weight is zero for this validation run. This is not evidence that LSA is universally inferior; the result is specific to the data, feature configuration, chosen metric and holdout. The lower absolute scores reflect the sparse implicit-feedback setting and large candidate set; they do not measure all genuinely relevant articles.

Machine-readable aggregate results, selected configuration and exact input fingerprints are committed in `experiments/configs/content_validation.json`. No individual paper text, historical reading history, sample user profiles, generated features or model binaries are committed. These remain local under ignored directories.

## Reproduction

Run from the repository root with the foundation environment and M2 processed inputs:

```bash
python scripts/acquire_data.py
python -m ml.data_pipeline
python -m experiments.content_validation
python -m pytest -q
```

The local validation outputs include `experiments/results/content_validation/validation.json` (metrics, config, provenance, example interest profile and Top-10 IDs/scores), `validation_metrics.csv`, and `artifacts/content/` (TF-IDF CSR matrix, LSA array, fitted vectorizer/SVD, metadata and selected beta). Only load the local generated joblib models you trust. The generated metadata records the catalog and training SHA-256 fingerprints. Refit if inputs differ.

## Verification

- All 38 tests passed (25 previous tests plus 13 new tests for text features, artifacts, profiles, descriptor handling, deterministic ranking, metrics and validation overlap).
- Three complete runs reproduced identical aggregate metrics, selected beta, feature shapes/nonzero counts, input fingerprints and example recommendation IDs/scores.
- Artifact save/reload was tested with synthetic data and the actual saved artifact was used to reproduce one researcher profile.
- Top-10 known-paper exclusion and count were checked for every user and every model on validation.
- No recommendation performance claims on the final test holdout, no collaborative/hybrid engine, and no frontend integration are claimed yet.

Next: M4 sparse user-based weighted KNN and validated normalized hybrid fusion, retaining the same candidate and evaluation protocol.
