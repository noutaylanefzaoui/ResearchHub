# M5 — Explanations, cold start and diversity

## How recommendations are produced

Use the M4 training matrix and M3 ContentFeatures with ml.advanced.Recommender.
Read q, alpha and selected_lambda from experiments/configs/diversity_validation.json
and pass them as q, alpha and weight. The selected M3 beta of 1 fixes lexical
content scoring. A different beta requires revisiting this scorer and its explanations.
Call recommend(known, interests, mode="diverse") for an external user.
For historical researchers pass their training IDs and reference_row so KNN excludes self.
Modes are popularity, content, collaborative, hybrid and diverse. Each result
contains a canonical paper ID, the pre-reranking score, evidence and an explanation.
Display results in returned order. Sorting by score would undo MMR.

A seed list forms a temporary bookmark profile. Repeated IDs count once and
selected papers are excluded. Free-text interests use the fitted vectorizer.
When both are present, add the two unit lexical vectors and normalize again.
Equal input influence is a live profile design choice, untested against alternatives.
Interests alone use content. Empty or out-of-vocabulary input without seeds
uses training popularity with paper-ID tie breaking and no diversity penalty.

Shared terms are ranked by the product of profile and paper TF-IDF coordinates.
The three leading displayable terms are reported, excluding stopword-only phrases.
These contributions describe the lexical cosine before hybrid normalization.
Neighbor support counts are separate from the similarity-weighted vote.
No neighbor identities are exposed. Explanations identify popularity or tie
breaking when direct evidence is absent. MMR exposes original rank, lambda
and maximum prior similarity. A redundancy penalty need not change a paper's rank.

## Diversity validation

Run python -m experiments.diversity_validation after M3 and M4, then compare
experiments/results/diversity/validation.json with the tracked aggregate configuration.
Use the pinned M4 environment, seed 42 split, one numerical thread and batches of 64.
Only catalog, train and validation data are required. The script checks input
fingerprints and reproduces all five M4 ranking metrics at lambda 1 within 1e-12.

Start with the first of the 100 highest-ranked eligible hybrid papers.
For each remaining slot maximize lambda times hybrid relevance minus
(1 minus lambda) times maximum similarity to a previously chosen paper.
Ties retain M4 order. Similarity is LSA cosine clipped to [0,1].
ILD is the mean of one minus that similarity over the 45 unordered pairs.
This measures diversity in the same representation used to rerank, so it
cannot establish perceived diversity or user satisfaction.

| Lambda | Precision@10 | Recall@10 | NDCG@10 | MAP@10 | MRR@10 | ILD@10 |
|---|---:|---:|---:|---:|---:|---:|
| 1.00 | .054333 | .215651 | .147570 | .097154 | .173976 | .451230 |
| .85 | .055125 | .219035 | .149277 | .098309 | .174749 | .476068 |
| .70 | .054981 | .218232 | .148605 | .097672 | .174225 | .519546 |

Across 5,551 researchers, lambda .85 led on NDCG. For the diversity variant
maximize ILD subject to improving ILD and retaining at least 95% of baseline
NDCG, breaking ties by higher NDCG then larger lambda. Keep 1 if none qualify.
Lambda .70 qualifies and wins on ILD. Relative to M4, mean ILD rose 15.14%
and NDCG rose 0.70%. These are descriptive validation differences.

## Verification and limits

Run python -m pytest -q. The suite passed 69 tests, including 15 new cases.
Real-catalog smoke checks covered empty input, explicit interests and a historical
profile. Each produced ten distinct eligible papers. The example historical
recommendation shared protein, binding and interfaces with the profile and
had support from four of twenty neighbors.

M6 will evaluate cold start with researcher-disjoint reference and query cohorts,
0/1/3/5 exposed seeds, remaining bookmarks as relevance, and no query researchers
in the reference matrix. Fixture checks establish behavior only. Final test
evaluation, benchmarks and application display remain pending.
