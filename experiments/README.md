# Experiments

Planned protocol: deterministic per-user 70/10/20 train/validation/test holdout with seed 42; tune on validation via NDCG@10, freeze configurations before test evaluation. Compare popularity, content-based, collaborative and hybrid ranking and the diversity-aware variant over the same eligible catalog with known-paper exclusion. Evaluate cold-start separately using a researcher-disjoint protocol.

Additional quality measures: Precision@10, Recall@10, MAP@10, MRR@10, catalog coverage, intra-list diversity, novelty. System measures: response time, throughput, process memory and scalability. Store configurations, data provenance, seeds, software versions, actual outputs and benchmark conditions.

M3 full-catalog validation has been executed for the training-only popularity baseline and three content mixtures. See [measured validation results and protocol](../docs/content_engine.md) and [aggregate configuration and metrics](configs/content_validation.json). M4 subsequently validated weighted user-based KNN (q in 20, 50, 100), froze q=20 and M3 beta=1.0, then compared normalized hybrid fusion (alpha in 0.25, 0.50, 0.75), selecting alpha=0.50. The same population, catalog and split were used. See [M4 technical record](../docs/hybrid_engine.md) and [aggregate configuration and metrics](configs/hybrid_validation.json). Final test evaluation and advanced strategy evaluation have not yet been run.

M5 validated top-100 MMR reranking at three weights on the M4 split.
See the [selection rule and results](../docs/advanced.md) and
[aggregate metrics](configs/diversity_validation.json). The cold-start
cohort benchmark and final evaluation remain scheduled for M6.
