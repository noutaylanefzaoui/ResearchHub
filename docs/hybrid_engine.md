# M4 — Collaborative filtering and hybrid recommendation

## Method and implementation

The reference is the binary researcher–publication CSR matrix from the training split. User-based KNN computes cosine similarity between L2-normalized bookmark vectors in bounded batches (64 query rows, four numerical threads). The target reference row is excluded; only positively similar neighbors qualify. Similarity ties are resolved by reference row index. If fewer than q positive neighbors exist, use only the available neighbors. For a candidate paper p, its score is the sum of similarities of selected neighbors who bookmarked p divided by the sum of similarities of **all** selected neighbors. This score lies in [0,1] and is zero without neighbor evidence. No dense full user-by-user matrix is retained. External query histories can use the same training reference without a historical target row.

The hybrid combines eligible-candidate min-max-normalized content and collaborative scores with alpha as content weight. Known training bookmarks are excluded before computing extrema and ranking. Constant score arrays provide no ranking information: if one component is informative, use that component undiluted; if neither is informative, fall back to training popularity. Ties in final rankings are broken by training popularity then ascending paper ID. The shared ranker excludes known papers and returns a deterministic top 10. These fallbacks are engineering choices for robust fusion; the independent cold-start protocol and explanation design are reserved for M5.

## Experimental design

The M2 per-user holdout is fixed (70/10/20 target proportions, seed 42). Across 5,551 researchers and 16,980 catalog papers, the experiment reads only the catalog, 147,698 training interactions and 18,327 validation interactions. Input fingerprints and content feature configuration are checked against M3. Beta=1.0 is frozen from M3; lexical and semantic representations remain available. First select q from {20, 50, 100} by mean NDCG@10 (tie: smaller q), then freeze q and select alpha from {0.25, 0.50, 0.75} by the same metric (tie: larger content weight). All candidates are ranked against the full eligible catalog. The held-out final test file is never opened by this experiment.

Every ranked list is checked for ten distinct candidates and absence of training bookmarks. The script verifies that popularity and content metrics reproduce M3, and the second-stage collaborative metrics reproduce the first-stage winner, with absolute tolerance 1e-12.

## Actual results

Full validation completed in 114.61 seconds in the development environment (Python 3.12.16, NumPy 2.3.5, Pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0). This is a batch experiment duration, not a live serving latency benchmark.

| q | Precision@10 | Recall@10 | NDCG@10 | MAP@10 | MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20 | .053306 | .202407 | .139648 | .091630 | .165198 |
| 50 | .051774 | .194501 | .133795 | .087068 | .159110 |
| 100 | .049505 | .183988 | .127563 | .082720 | .153942 |

Select q=20. Fewer than q positive neighbors were available for 32, 315 and 1,384 researchers respectively. Exactly one researcher had no positive eligible collaborative vote at each q and fell back to popularity in the standalone collaborative model.

| Model | Precision@10 | Recall@10 | NDCG@10 | MAP@10 | MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Popularity | .003333 | .010624 | .007456 | .004164 | .011317 |
| Content | .022717 | .105792 | .064308 | .039717 | .071648 |
| Collaborative (q=20) | .053306 | .202407 | .139648 | .091630 | .165198 |
| Hybrid alpha=.25 | .055648 | .214907 | .146980 | .096666 | .171772 |
| Hybrid alpha=.50 | .054333 | .215651 | .147570 | .097154 | .173976 |
| Hybrid alpha=.75 | .042587 | .173868 | .115452 | .072795 | .140220 |

Select alpha=.50 by the pre-established primary metric, although alpha=.25 has slightly higher precision. Each hybrid configuration used both components for 5,550 researchers and content-only fallback for one. The selected hybrid improves on the standalone models on all five metrics, with relative NDCG improvements of about 129.5% over content and 5.7% over collaborative filtering. A larger neighborhood may incorporate less relevant interests; the observed pattern does not establish causality. Alpha=.50 is the best tested weight on this validation split, not a universal optimum.

These results are validation-only and do not establish statistical significance or generalization. The final test remains untouched. Diversity, novelty, coverage, separate cold-start and serving benchmarks remain pending. No source data, historical user identifiers, recommendation lists or generated artifacts are distributed through the repository.

## Reproduction and verification

From the repository root, activate the pinned environment, regenerate M2 data and M3 content artifacts as documented, then run:

```bash
python -m experiments.hybrid_validation
python -m pytest -q
```

Aggregate metrics, configuration, data fingerprints and package versions are recorded in [hybrid_validation.json](../experiments/configs/hybrid_validation.json). Detailed generated results are local and ignored by Git. Automated tests cover hand-computed cosine and weighted votes, self-exclusion, positive-neighbor limits, tie ordering, external query and empty evidence, eligible-only normalization and fallback, candidate exclusion, and fingerprint mismatch. The full available suite passed: 54 tests.
