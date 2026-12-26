# Phase 6.4.13 results and paired comparison

## Populations

| Metric population | N | Notes |
|---|---:|---|
| Primary retrieval claims | 6,590 | Eligible primary claims after the approved duplicate exclusion |
| NEI verifier-only claims | 3,333 | Retrieval not applicable |
| Classification claims | 9,923 | Primary plus NEI |

Ground-truth class supports for classification are 3,289 supported, 3,301
contradicted, and 3,333 unverifiable.

## Retrieval

The hit criterion is complete retrieval of at least one valid alternative
evidence set. “Any reference” means at least one gold document ID from any
valid alternative is present. NEI is excluded from retrieval metrics.

| K | TF-IDF any reference | Embedding any reference | Δ pp | TF-IDF complete alt | Embedding complete alt | Δ pp |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 52.9590% | 61.2747% | +8.3156 | 47.5114% | 55.5539% | +8.0425 |
| 3 | 70.0607% | 76.5554% | +6.4947 | 64.4310% | 70.8346% | +6.4036 |
| 5 | 75.8877% | 81.2747% | +5.3870 | 70.4401% | 75.7511% | +5.3111 |

At K=5, TF-IDF has 4,642 hits and 1,948 misses; embedding has 4,992 hits
and 1,598 misses. Paired primary claims: both hit 4,290; embedding only 702;
TF-IDF only 352; both miss 1,246.

## Classification

| Metric | TF-IDF | Embedding | Embedding − TF-IDF |
|---|---:|---:|---:|
| Accuracy | 50.2771% | 44.9965% | -5.2807 pp |
| Macro precision | 0.5529 | 0.5058 | -0.0470 |
| Macro recall | 0.5031 | 0.4505 | -0.0527 |
| Macro-F1 | 0.4824 | 0.4051 | -0.0774 |
| Balanced accuracy | 50.3132% | 45.0461% | -5.2671 pp |
| Unverifiable rate | 29.9204% | 25.9297% | -3.9907 pp |
| Verification coverage | 70.0796% | 74.0703% | +3.9907 pp |

### Per-class metrics

| System | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| TF-IDF | supported | 0.7871 | 0.3338 | 0.4688 | 3,289 |
| TF-IDF | contradicted | 0.5033 | 0.8476 | 0.6316 | 3,301 |
| TF-IDF | unverifiable | 0.3681 | 0.3279 | 0.3469 | 3,333 |
| Embedding | supported | 0.7699 | 0.2299 | 0.3540 | 3,289 |
| Embedding | contradicted | 0.4705 | 0.9076 | 0.6197 | 3,301 |
| Embedding | unverifiable | 0.2771 | 0.2139 | 0.2414 | 3,333 |

### Confusion matrices

Rows are gold labels; columns are predicted labels. Order:
supported, contradicted, unverifiable.

TF-IDF:

```text
[[1098,  753, 1438],
 [  65, 2798,  438],
 [ 232, 2008, 1093]]
```

Embedding:

```text
[[ 756,  937, 1596],
 [  41, 2996,  264],
 [ 185, 2435,  713]]
```

## Paired outcomes and error strata

The predictions differ on 2,497 claims. TF-IDF is correct and embedding
incorrect on 1,267; embedding is correct and TF-IDF incorrect on 743.
Embedding has 524 fewer correct predictions net.

| Diagnostic | TF-IDF | Embedding |
|---|---:|---:|
| False-supported predictions | 297 | 226 |
| False-contradicted predictions | 2,761 | 3,372 |
| False-unverifiable predictions | 1,876 | 1,860 |
| Classification errors total | 4,934 | 5,458 |
| Errors after complete alternative hit (primary only) | 1,751 | 2,104 |
| Incorrect predictions after a complete-alternative miss (primary only) | 943 | 734 |

The last two rows are errors within disjoint primary retrieval strata; NEI
errors are outside both. The raw retrieval-miss counts (1,948 and 1,598) are
not error counts. A miss can still yield a correct label, and a hit can still
yield a wrong label.

## Interpretation

Embedding improves retrieval under the FEVER alternative-set hit criterion.
It does not improve the final classifier in these saved runs: accuracy,
macro-F1, supported recall, and unverifiable recall are lower, while
contradiction recall is higher. Do not describe embedding as the better
overall system.

Machine-readable paired results are in
[comparison_summary.json](../../results/phase6/4_13_comparison_v1/comparison_summary.json)
and
[paired_claim_comparison.csv](../../results/phase6/4_13_comparison_v1/paired_claim_comparison.csv).
Representative claims and retrieved evidence are embedded in the JSON
summary. Full caveats are in the [final report](RAG_HALLUCINATION_DETECTION_FINAL_REPORT.md).

## Research-integrity qualification

These saved metrics were produced with the original 40,574-row corpus, which
contains 3,080 sentence identities linked exclusively to `paper_test` and
540 identities linked to `paper_test` plus train and/or `paper_dev`. No
`paper_test` claims were evaluated. A separate 37,494-row corpus candidate
excludes the test-exclusive identities and explicitly records the shared
identities; it has not been used to recompute these results. The shared-text
policy requires project-guide approval before further evaluation.

The historical TF-IDF summary records the NLI model name but not an immutable
revision or source-code revision. The cache and later embedding checkpoint
cannot establish those historical values, so this paired comparison does not
prove identical immutable NLI weights or executed source code. See the
[versioned provenance supplement](TFIDF_HISTORICAL_PROVENANCE_SUPPLEMENT_V1.json)
and [remediation report](RESEARCH_INTEGRITY_REMEDIATION.md).
