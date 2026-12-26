# Experiments

Protocol: deterministic per-user 70/10/20 train/validation/test holdout with seed 42; tune on validation via NDCG@10, freeze configurations before test evaluation. Compare popularity, content-based, collaborative and hybrid ranking and the diversity-aware variant over the same eligible catalog with known-paper exclusion. Evaluate cold-start separately using a researcher-disjoint protocol.

Additional quality measures: Precision@10, Recall@10, MAP@10, MRR@10, catalog coverage, intra-list diversity, novelty. System measures: response time, throughput, process memory and scalability. Store configurations, data provenance, seeds, software versions, actual outputs and benchmark conditions.

M3 full-catalog validation has been executed for the training-only popularity baseline and three content mixtures. See [measured validation results and protocol](../docs/content_engine.md) and [aggregate configuration and metrics](configs/content_validation.json). M4 subsequently validated weighted user-based KNN (q in 20, 50, 100), froze q=20 and M3 beta=1.0, then compared normalized hybrid fusion (alpha in 0.25, 0.50, 0.75), selecting alpha=0.50. The same population, catalog and split were used. See [M4 technical record](../docs/hybrid_engine.md) and [aggregate configuration and metrics](configs/hybrid_validation.json). These measurements cover validation only.

M5 validated top-100 MMR reranking at three weights on the M4 split.
See the [selection rule and results](../docs/advanced.md) and
[aggregate metrics](configs/diversity_validation.json). The cold-start
cohort benchmark and final evaluation are recorded below.

## Reproducing M6

Use the pinned Python environment and run from the repository root after the
M2 data pipeline and M3 feature generation. The benchmark uses Linux procfs
and can run under Linux or WSL. Execute the commands sequentially on an idle host.

```bash
python -m pytest -q
python -m experiments.final_evaluation
python -m experiments.benchmark
python -m experiments.verify_final
python -m experiments.figures
```

The versioned [protocol](configs/final_protocol.json) fixes M3–M5 selections.
The [report](../docs/evaluation.md) interprets the [recorded run](records/m6/).
Reproduction overwrites local experiments/results/final outputs. Archive an
earlier run before repeating. Per-user metrics, raw timings, cohort membership,
temporary scale matrices, three PNGs and aggregate CSVs stay local. Never
publish membership, raw histories or generated model files. Compare against
the recorded results without tuning on the held-out partition. Timings vary.
