# Experiments

Planned protocol: deterministic per-user 70/10/20 train/validation/test holdout with seed 42; tune on validation via NDCG@10, freeze configurations before test evaluation. Compare popularity, content-based, collaborative and hybrid ranking and the diversity-aware variant over the same eligible catalog with known-paper exclusion. Evaluate cold-start separately using a researcher-disjoint protocol.

Additional quality measures: Precision@10, Recall@10, MAP@10, MRR@10, catalog coverage, intra-list diversity, novelty. System measures: response time, throughput, process memory and scalability. Store configurations, data provenance, seeds, software versions, actual outputs and benchmark conditions.

No experiments have been run. The protocol will be specified in code before any metrics are reported.
