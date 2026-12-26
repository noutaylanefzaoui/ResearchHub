# M6 — Experimental evaluation and benchmarking

Run ID m6-020cc4e-42-01. The [protocol](../experiments/configs/final_protocol.json)
and [aggregate measurements](../experiments/records/m6/) accompany this report.
The M5 base commit is 020cc4e. Model selection ended before final scoring.

## Design and leakage controls

CiteULike-a has no interaction timestamps. The experiment reconstructs M2's
seed-42 per-user split and checks exact set membership and order. The 70/10/20
targets are approximate because validation and test counts are floored with
a one-bookmark minimum. Rebuild all interaction-dependent profiles, popularity
and KNN on 147,698 training plus 18,327 validation bookmarks. Reserve 38,961
test interactions as binary relevance labels. The 204,986 observed pairs are
accounted for. Metadata for the entire catalog is assumed available in advance.
Text artifacts fitted on catalog text are shared across all conditions.

The 5,551 researchers each receive ten distinct recommendations from the same
16,980-paper catalog minus their own reference bookmarks. No negative sampling.
Validation selected lexical weight 1, 20 positive cosine neighbors, equal normalized
hybrid weights and MMR relevance weight .70 on the top 100. MMR uses clipped
LSA cosine for redundancy. Training popularity then ascending ID resolve ranking
ties. No scores or configurations were optimized against test outcomes.

## Held-out results

All ranking metrics are macro means. Precision divides hits by ten, recall by
the researcher's total targets and AP by min(10, target count). NDCG uses binary
gains and log2(position + 1) discounts. MRR@10 assigns zero to misses in the
first ten positions. Full MRR searches every eligible paper. For that measure,
MMR places its ten choices first and retains hybrid order for the remainder.

| Method | P@10 | R@10 | NDCG@10 | MAP@10 | MRR@10 | Full MRR |
|---|---:|---:|---:|---:|---:|---:|
| Popularity | .00733 | .01149 | .01105 | .00476 | .02298 | .02998 |
| Content | .05021 | .10773 | .09186 | .05002 | .14889 | .16589 |
| User KNN | .13720 | .23096 | .23667 | .16561 | .34681 | .35829 |
| Hybrid | .13852 | .24170 | .24420 | .16635 | .36315 | .37528 |
| Hybrid + MMR | .14187 | .24499 | .24747 | .17017 | .36320 | .37546 |

| Method | Papers reached | Coverage | ILD@10 | Novelty (bits) |
|---|---:|---:|---:|---:|
| Popularity | 18 | 0.11% | .72214 | 10.146 |
| Content | 7,968 | 46.93% | .36580 | 14.020 |
| User KNN | 10,353 | 60.97% | .51583 | 13.089 |
| Hybrid | 10,657 | 62.76% | .44562 | 13.315 |
| Hybrid + MMR | 10,993 | 64.74% | .51316 | 13.235 |

Coverage divides distinct recommendations by catalog size. ILD averages one
minus clipped LSA cosine over 45 unordered pairs in each list. Novelty averages
-log2((paper count + 1)/(reference bookmark count + catalog size)) over recommended
items. It describes rarity in the reference data, not the reader's prior knowledge.

Hybrid + MMR led on ranking quality and coverage, averaging 1.419 held-out
bookmarks in ten slots. Compared with plain hybrid, NDCG increased by .00328
and ILD by .06754 while novelty fell by .080 bits. The MRR@10 difference is
only .00005. Popularity combined broad topic differences within lists with
a narrow reach of just 18 papers across the population. Content surfaced the
rarest papers on average. Among personalized methods KNN achieved the highest
ILD, slightly ahead of MMR. The MMR objective and ILD share the same LSA
representation, so this is an internal diversity measure.

## Cold-start simulation

A seeded 20% sample of 1,110 researchers is completely excluded from a reference
of 4,441 researchers with 133,716 training and validation bookmarks. Each query
receives nested random prefixes of its known history. The remaining bookmarks,
including withheld test bookmarks, supply 39,873, 38,763, 36,543 and 34,323
targets respectively. Test bookmarks never become seeds. The training-only
popularity rule uses the reduced reference in all four scenarios.

| Seeds | Popularity NDCG@10 | Content | User KNN | Hybrid | Hybrid + MMR |
|---:|---:|---:|---:|---:|---:|
| 0 | .039645 | .039645 | .039645 | .039645 | .039645 |
| 1 | .038414 | .109672 | .182202 | .188729 | .181381 |
| 3 | .036005 | .153514 | .237360 | .258886 | .249595 |
| 5 | .033731 | .161383 | .260383 | .281569 | .273896 |

All models fall back to popularity with zero evidence. Plain hybrid led every
seeded condition. Its recall rose from .07613 with one seed to .14170 with
five. Asking for a few representative papers is worth testing in onboarding.
The number of targets changes with seed count. Direct comparison with the main
test would be misleading. This is a simulated cohort disjoint from the cold
reference at scoring time. Its members participated in earlier population-wide
validation. The study does not establish performance on a completely independent
population or on real user-entered interests.

## Runtime and scalability

Linux x86-64, AMD EPYC 9V74 host, nine visible logical CPUs, one numerical
thread and one in-flight request. Python 3.12.16, NumPy 2.3.5, pandas 2.2.3,
SciPy 1.17.0 and scikit-learn 1.8.0. One fresh process per scale holds all
ranking resources, including a cached lexical transpose. Nested random user
and paper subsets retain full-catalog feature vectors. Query IDs are identical
across sizes and have nonempty histories at the smallest scale. Histories grow
as more papers become available. Each mode gets 10 warmups and three passes
over the same 100 profiles. Timings exclude data loading, disk I/O and HTTP.
Throughput divides measured requests by serial elapsed time.

| Full-catalog ranking | Median ms | p95 ms | Requests/s |
|---|---:|---:|---:|
| Popularity | .227 | .401 | 3699.1 |
| Content | 5.289 | 9.440 | 175.8 |
| User KNN | 4.045 | 6.176 | 227.7 |
| Hybrid | 7.591 | 12.785 | 121.1 |
| Hybrid + MMR | 7.796 | 12.719 | 119.5 |

| Researchers | Papers | Pairs | MMR median ms | MMR p95 ms | MMR requests/s | Process peak MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 1,388 | 4,245 | 9,749 | 1.893 | 3.185 | 487.8 | 155.9 |
| 2,776 | 8,490 | 40,529 | 2.725 | 4.477 | 345.7 | 168.1 |
| 5,551 | 16,980 | 166,025 | 7.796 | 12.719 | 119.5 | 195.9 |

Full scale process RSS was 140.2 MiB after imports and 194.0 MiB after loading
ranking resources. Linux VmHWM records the peak including runtime and libraries.
The separately measured M5 method, including input processing, scoring, ranking
and evidence generation, took 41.89 ms median and 80.77 ms p95 at 20.68 requests/s.
Its scoring path also differs from the cached benchmark. The timing gap cannot
be attributed to explanations alone. API, database and network overhead remain
unmeasured. Throughput declines as both dimensions grow. These joint subsets
cannot isolate each dimension's effect. Small timing differences may reflect
host scheduling, cache effects and fixed execution order.

## Interpretation limits and checks

Observed bookmarks indicate interest. A missing bookmark is ambiguous. The
split measures reconstruction of hidden historical choices, with no temporal
or causal claim. Differences are descriptive on one split. Neither statistical
significance nor reader satisfaction has been established. Preserve the frozen
settings for reporting. Further model changes require fresh evaluation data.

The clean test suite contains 78 passing cases. The verification script recomputes
per-user metric means, checks cold cohort separation and zero-seed equivalence,
checks latency percentiles and matches all ten IDs in order on 12 real profiles
for five modes across the evaluator, benchmark and M5 method. See the
[reproduction commands](../experiments/README.md#reproducing-m6).
