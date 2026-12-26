# Phase 6.4: Baseline and Combined-System Evaluation Protocol

## Status and approved decisions

The Phase 6.4 protocol decisions are finalized. Schema-v1 Phase 6.4.3 eligibility and duplicate-exclusion manifests are now enforced by verifier evaluation, retrieval evaluation, and saved-ranking protocol analysis. Benchmark evaluation remains pending. This document defines the evaluation; it does not report model performance.

The population filters derive claim identities and counts from the manifests,
not fixed expected totals. For current `paper_dev` manifests, 6,591 primary
claims are evidence-eligible; the approved duplicate `FEVER:198218` is
excluded, leaving 6,590 retrieval/verifier primary claims and 12,253 of the
12,254 prepared evidence alternatives. The separate verifier-only NEI
population remains 3,333 claims. The 75 incomplete-evidence exclusions
remain excluded. The verifier-only track intentionally continues to receive
gold-supplied evidence and applies the approved strict-majority rule. Gold
evidence is used only for verifier-only input and retrieval/verifier scoring;
retrieval queries receive claim text only. Population-enforced outputs use
new directories under `results/phase6/4_12_population_enforced_v1/`; existing
ranking and experiment outputs are not overwritten.

- Compare a newly trained FEVER-specific TF-IDF + Logistic Regression baseline, Phase 4 semantic relevance plus pretrained NLI, and the Phase 5 combined verifier.
- Preserve the Phase 5 behavior: the baseline is a comparison signal and the Phase 4 verdict remains the combined system's final verdict.
- Use verifier-only and retrieval-plus-verification tracks, and report their metrics separately.
- Use strict majority voting across eligible evidence-set predictions at claim level, with `unverifiable` when no class wins more than half.
- Exclude a supported/refuted claim from primary analysis if any annotated alternative evidence set is incomplete or unrecovered.
- Preserve all source records and splits; exclude cross-split duplicate held-out copies under the rules below.
- Keep the NLI model pretrained. Train the new baseline on FEVER train only.
- Do not use test labels for selection or tuning; freeze artifacts and manifests before final test evaluation.

## Evaluation tracks

### Track A: verifier-only

Purpose: compare verifier behavior when supplied FEVER gold evidence, without evaluating retrieval. Compare the baseline, Phase 4, and Phase 5 combined system on a common canonical claim/evidence representation. Preserve passage boundaries, source IDs, and alternative-set membership. The baseline adapter serializes the supplied passages using its required `[EVIDENCE]` delimiter. Do not change production verifier implementations to align interfaces.

Evaluate every eligible complete alternative evidence set independently; never pool alternatives into one context. Produce one prediction per set for each verifier. Do not average scores across verifier implementations. Aggregate each verifier's set predictions with the same strict-majority rule below. This track measures classification conditional on supplied gold evidence; it does not measure retrieval.

FEVER `NOT ENOUGH INFO` claims with legitimate empty evidence annotations remain eligible and are passed empty evidence. They are distinct from failed recovery and are not assigned invented evidence.

### Track B: retrieval plus verification

Purpose: measure retrieval quality separately from end-to-end verification behavior. Use a frozen corpus based on recovered FEVER Wikipedia pages and sentences, with stable document/sentence IDs and provenance. Verify that existing TF-IDF and embedding retrievers can consume the corpus through evaluation adapters without changing production behavior. Query with claim text; evaluate K=1, 3, and 5. Log ranked IDs, scores, K, and configuration.

Primary retrieval metric is Recall@K. A retrieved item matches a gold item by exact stable `(page_id, sentence_id)` reference. For alternative evidence sets, Recall@K is successful when at least one gold reference from any valid alternative set is retrieved; report the denominator and alternatives represented. Secondary evidence-set coverage@K is successful only when all references in at least one complete alternative set are retrieved. Do not pool alternatives into one required set.

For FEVER `NOT ENOUGH INFO` claims without gold evidence, retrieval Recall@K and evidence-set coverage@K are N/A, not zero. Exclude incomplete/unrecovered claims from primary retrieval denominators and list them separately. Recovered FEVER references are not exhaustive ground truth: relevant but unannotated evidence can count as a retrieval miss.

Feed each retriever's top-K evidence into the same verifier configuration for end-to-end comparison. Report retrieval metrics and claim-level verifier metrics separately; do not create a combined headline metric. Distinguish retrieval misses from verification errors, including results stratified by whether annotated gold evidence was retrieved.

## Evidence-set aggregation

For each eligible claim, evaluate every eligible complete alternative evidence set independently. Obtain one categorical prediction per set. Count votes per class and assign a final claim prediction only if that class receives strictly more than 50% of eligible set votes. Otherwise assign `unverifiable`. Record eligible set count, each set prediction, vote counts, and final prediction. Apply this policy independently and identically to all Track A verifier systems.

Examples: `supported, supported, contradicted` → `supported`; `contradicted, contradicted, supported` → `contradicted`; `supported, contradicted` → `unverifiable`; `supported, contradicted, unverifiable` → `unverifiable`. The last case has no class above 50%.

## Inclusion, exclusion, and leakage policy

An alternative evidence set is complete and usable only when it has one or more valid concrete references and every reference has exactly one recovered link with valid provenance and matching text, as defined by the Phase 6.3 audit. For a supported/refuted claim, every annotated alternative set must meet that condition for primary inclusion. If any alternative is incomplete or unrecovered, exclude the whole claim from primary evidence-based evaluation; do not discard only the incomplete alternative. Record source record ID, original split, recovery status, and reason in an exclusion manifest. Report incomplete claim counts and split distribution separately. Never relabel these claims `unverifiable`.

An empty annotation for `NOT ENOUGH INFO` is legitimate, not a recovery failure; include it with empty evidence in Track A. Invalid or malformed records are excluded with reason and preserved in source data. Shared Wikipedia pages or sentences between distinct claims do not trigger claim exclusion.

Preserve all original records and official `train`, `paper_dev`, and `paper_test` assignments. Normalize claim text for exact duplicate detection using Unicode NFKC, case folding, trimming leading/trailing whitespace, and collapsing consecutive whitespace to one space. Preserve punctuation; do not use fuzzy semantic matching. Exclude held-out copies from primary evaluation when the normalized claim occurs in training. Also exclude a test copy that duplicates a development claim in a cross-split duplicate group. Record every exclusion, affected split, record ID, duplicate group, and reason. Do not delete or relabel records. The Phase 6.3 report identifies three groups/six records but implementation must inspect and record actual membership and labels from data; do not infer them from the summary. Shared evidence alone is not a duplicate claim.

## Training and validation controls

Map FEVER `SUPPORTS` → `supported`, `REFUTES` → `contradicted`, and `NOT ENOUGH INFO` → `unverifiable`. Train a new FEVER-specific TF-IDF + Logistic Regression baseline on eligible FEVER training data only, using claim plus recovered evidence text and the baseline adapter's `[EVIDENCE]` format; retain alternative-set membership and apply the documented eligibility policy. Keep the existing prototype baseline available for historical reference, but do not treat it as the FEVER-trained baseline.

Keep development data separate for model and configuration decisions. Do not use test labels for model selection, threshold selection, or tuning. Freeze test manifest, model artifacts, configuration, and evaluation settings before final test evaluation. Keep Phase 4 NLI pretrained; do not fine-tune it. Record model names and immutable revisions where available.

## Metrics and reporting

The evaluation unit is the claim after evidence-set aggregation, not an individual evidence-set row. Primary verifier metrics are macro F1 and balanced accuracy. Also report accuracy, macro precision, macro recall, per-class precision/recall/F1, confusion matrix, unverifiable prediction rate, coverage, and class-wise recall. Report sample counts and class supports. Unverifiable rate is not correctness by itself; interpret it with coverage and recall.

Use a fixed class order: `supported`, `contradicted`, `unverifiable`. Use `zero_division=0` for precision/recall/F1 and state it in every run's metadata. Retrieval reports Recall@1/3/5 and evidence-set coverage@1/3/5, with denominators and exclusions. Do not imply recovered evidence is exhaustive ground truth.

## Reproducibility artifacts

Each run must record dataset source/version and dataset/corpus checksums; original split assignments; inclusion/exclusion manifests; duplicate groups; evidence recovery statuses; model names/revisions; config and thresholds; seed 42; Python and relevant package versions; device; exact commands; per-claim predictions; per-set predictions and vote counts; Track B rankings and scores; aggregate metrics and confusion matrices; timestamp and status. Store machine-readable outputs, config snapshots, logs, and manifests under a Phase 6.4 results location separate from Phase 5 outputs.

## Known limitations and dependencies

Evidence recovery is incomplete, and excluding a claim when any alternative is incomplete can reduce the population or introduce selection bias. FEVER references are not exhaustive retrieval judgments. Strict majority voting can produce `unverifiable` even when individual sets support or refute a claim; this is the preapproved aggregation rule. Retrievers' corpus adapters and stable ID handling require implementation-time verification. Dataset duplicate group membership must be inspected from the actual files. All FEVER domains are `general`; this protocol cannot establish cross-domain generalization. Noverifier `none` mode emits no classification verdict and is not a classifier baseline.

## Implementation steps pending

1. **Completed:** Inspect actual duplicate groups and define the split-aware schema-v1 inclusion and exclusion manifests; apply them to the evaluation loaders and saved-ranking analysis.
2. Confirm normalized record, evidence-link, retriever corpus, and stable ID schemas.
3. Implement isolated adapters and manifest validation for the two tracks.
4. Build and checksum the frozen recovered-evidence corpus and gold-reference mapping.
5. Train the FEVER baseline on eligible train records only; save separately from the prototype.
6. Validate adapters and make permitted decisions using train/dev only.
7. Freeze manifests, model artifacts, configs, commands, and environment metadata.
8. Run final test evaluation once per track and produce documented machine-readable outputs.
9. Review results, limitations, denominators, and deviations. Phase 6.4 implementation/evaluation remains incomplete until these steps are performed.
