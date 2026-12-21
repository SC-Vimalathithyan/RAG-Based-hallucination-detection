# Phase 6.4.2: FEVER Alternative Evidence-Set Completeness Audit

## Scope and method

This read-only audit analyzes normalized FEVER `train`, `paper_dev`, and `paper_test` records alongside `evidence_links.jsonl`, `evidence_pages.jsonl`, and `evidence_sentences.jsonl`. It preserves original labels and splits and creates no evaluation manifest. Script schema version 2 generated the full record-level JSON report at `results/phase6/4/evidence_set_completeness_report.json` on 2026-12-21. The complete report contains 165,447 claim records and is retained locally. A compact version, `results/phase6/4/evidence_set_completeness_summary.json`, is committed for repository-level reproducibility. It preserves all aggregate audit results, validation details, input SHA-256 values, and upstream report comparisons while omitting the detailed `claim_records` inventory. Input SHA-256 values are recorded in both reports.

Claim records provide `example_id`, `source_record_id`, `split`, `source_label`, and nested `evidence_sets`. Evidence links are keyed by split, example ID, alternative-set index, and item index and retain source reference, page/sentence IDs, recovery status, sentence text, and archive member. Page and sentence files provide the targets and archive provenance used for validation.

For each alternative, the analyzer checks the nested reference shape; exact one-link mapping; claim, split, source ID, set/item indices; source reference and page/sentence identity; allowed recovery status; and, for recovered evidence, page/sentence existence, exact sentence text, page title, and archive-member agreement. Unexpected link positions and orphan links are structural errors.

## Classifications and eligibility

- `complete`: nonempty concrete set, every reference has one valid matching recovered link, with text and provenance checked.
- `partial`: at least one recovered item and at least one missing/unrecovered/invalid item.
- `entirely_unrecovered`: nonempty set with no recovered evidence.
- `malformed_or_ambiguous`: malformed structure or identity/link ambiguity. Such sets are not treated as ordinary recovery failures.
- `empty_annotation`: legitimate all-empty FEVER `NOT ENOUGH INFO` annotation. It is not recovered evidence and its retrieval measures are N/A.

Supported/refuted claims are primary-evidence eligible only if every alternative set is complete. A claim with any incomplete alternative is excluded as a whole. NEI claims with legitimate empty annotations remain verifier-only eligible. This audit reports eligibility only; it does not create an inclusion/exclusion manifest or run evaluation.

## Results

The audit read 165,447 claims, 288,506 alternatives, and 348,997 evidence links. Zero structural errors and zero malformed alternatives were found. Set counts and claim counts are separate.

| Split | Complete sets | Partial sets | Entirely unrecovered sets | Empty annotations | Supported/refuted eligible | Incomplete-alt claims | No-complete-alt claims | NEI verifier eligible |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 219,697 | 476 | 1,303 | 35,639 | 108,771 | 117 | 922 | 35,639 |
| paper_dev | 12,287 | 30 | 125 | 3,333 | 6,591 | 6 | 69 | 3,333 |
| paper_test | 12,167 | 15 | 101 | 3,333 | 6,602 | 3 | 61 | 3,333 |

| Split / original label | Claims | Complete sets | Partial sets | Entirely unrecovered sets | Primary eligible claims | Incomplete-alternative claims | No-complete-alternative claims | NEI verifier eligible |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train / SUPPORTS | 80,035 | 159,959 | 346 | 944 | 79,277 | 84 | 674 | 0 |
| train / REFUTES | 29,775 | 59,738 | 130 | 359 | 29,494 | 33 | 248 | 0 |
| train / NOT ENOUGH INFO | 35,639 | 0 | 0 | 0 | 0 | 0 | 0 | 35,639 |
| paper_dev / SUPPORTS | 3,333 | 6,130 | 16 | 61 | 3,290 | 2 | 41 | 0 |
| paper_dev / REFUTES | 3,333 | 6,157 | 14 | 64 | 3,301 | 4 | 28 | 0 |
| paper_dev / NOT ENOUGH INFO | 3,333 | 0 | 0 | 0 | 0 | 0 | 0 | 3,333 |
| paper_test / SUPPORTS | 3,333 | 6,237 | 9 | 45 | 3,304 | 1 | 28 | 0 |
| paper_test / REFUTES | 3,333 | 5,930 | 6 | 56 | 3,298 | 2 | 33 | 0 |
| paper_test / NOT ENOUGH INFO | 3,333 | 0 | 0 | 0 | 0 | 0 | 0 | 3,333 |

Across all splits, 130,825 claims have one alternative, 14,943 have two, and 5,017 have three; the distribution for larger set counts and maximum (251) is in JSON. All-alternatives-complete claims equal primary eligible supported/refuted claims. `at least one complete alternative` is not used as the eligibility criterion.

## Consistency with prior reports

The acquisition report and Phase 6.3 quality report show 165,447 claims and 348,997 links. Reconstruction reports 290,316 recovered link occurrences, 56,550 empty-source occurrences, and 2,131 missing-page occurrences; quality reports zero structural errors. This audit independently validates link targets and provenance and found zero structural errors. The set-level totals partition to 244,151 complete, 521 partial, 1,529 entirely unrecovered, zero malformed, and 42,305 empty annotations (288,506 total). Primary eligible supported/refuted claims total 121,964; 126 have an incomplete alternative while 1,052 have no complete alternative. NEI verifier-only eligible claims total 42,305. The historical claim-level `all concrete refs recovered` counts are 108,771 / 6,591 / 6,602; these exactly match this stricter all-alternatives-complete eligibility. Historical `at least one complete alternative` values (108,888 / 6,597 / 6,605) are larger and are not eligibility counts. The difference reflects claims with a complete alternative plus another incomplete alternative.

## Tests and limitations

The focused test file contains 24 individually named scenario tests, including the original 20 required scenarios and four index/link regression cases, plus three original regression tests (27 tests total). The large generated report includes per-claim set classifications and input hashes. Manual review is not needed for actual data because no malformed alternatives were found, but test coverage and source-label/category edge cases remain unresolved.

Reproduce with:

```powershell
.venv\Scripts\python.exe scripts\phase6\analyze_fever_evidence_sets.py
$pytestBase = Join-Path $env:TEMP ("fever-pytest-" + [guid]::NewGuid().ToString("N"))
.venv\Scripts\python.exe -m pytest tests\test_phase6_evidence_sets.py -v --basetemp="$pytestBase"
```

No model behavior, raw data, processed source data, labels, or split assignments were changed. Phase 6.4 evaluation was not run.


## Upstream report comparisons

Rows below are generated from the same JSON comparison records. `difference` is Phase 6.4.2 minus upstream when units are directly comparable; otherwise it is `null`. `not_comparable` rows explicitly identify unlike units or absent metrics.

### acquisition_report.json

| Upstream metric | Upstream value | Phase 6.4.2 metric | Phase 6.4.2 value | Difference | Unit | Status | Explanation |
|---|---:|---|---:|---:|---|---|---|
| splits.train.records | 145449 | by_split.train.claims | 145449 | 0 | claims/records | expected | Both count claim records in the named official split. |
| splits.train.label_distribution.supported | 80035 | by_split_and_original_label.train/SUPPORTS.claims | 80035 | 0 | claims per original label | expected | Acquisition normalized-label counts mapped to preserved original FEVER labels. |
| splits.train.label_distribution.contradicted | 29775 | by_split_and_original_label.train/REFUTES.claims | 29775 | 0 | claims per original label | expected | Acquisition normalized-label counts mapped to preserved original FEVER labels. |
| splits.train.label_distribution.unverifiable | 35639 | by_split_and_original_label.train/NOT ENOUGH INFO.claims | 35639 | 0 | claims per original label | expected | Acquisition normalized-label counts mapped to preserved original FEVER labels. |
| splits.paper_dev.records | 9999 | by_split.paper_dev.claims | 9999 | 0 | claims/records | expected | Both count claim records in the named official split. |
| splits.paper_dev.label_distribution.supported | 3333 | by_split_and_original_label.paper_dev/SUPPORTS.claims | 3333 | 0 | claims per original label | expected | Acquisition normalized-label counts mapped to preserved original FEVER labels. |
| splits.paper_dev.label_distribution.contradicted | 3333 | by_split_and_original_label.paper_dev/REFUTES.claims | 3333 | 0 | claims per original label | expected | Acquisition normalized-label counts mapped to preserved original FEVER labels. |
| splits.paper_dev.label_distribution.unverifiable | 3333 | by_split_and_original_label.paper_dev/NOT ENOUGH INFO.claims | 3333 | 0 | claims per original label | expected | Acquisition normalized-label counts mapped to preserved original FEVER labels. |
| splits.paper_test.records | 9999 | by_split.paper_test.claims | 9999 | 0 | claims/records | expected | Both count claim records in the named official split. |
| splits.paper_test.label_distribution.supported | 3333 | by_split_and_original_label.paper_test/SUPPORTS.claims | 3333 | 0 | claims per original label | expected | Acquisition normalized-label counts mapped to preserved original FEVER labels. |
| splits.paper_test.label_distribution.contradicted | 3333 | by_split_and_original_label.paper_test/REFUTES.claims | 3333 | 0 | claims per original label | expected | Acquisition normalized-label counts mapped to preserved original FEVER labels. |
| splits.paper_test.label_distribution.unverifiable | 3333 | by_split_and_original_label.paper_test/NOT ENOUGH INFO.claims | 3333 | 0 | claims per original label | expected | Acquisition normalized-label counts mapped to preserved original FEVER labels. |

### evidence_reconstruction_report.json

| Upstream metric | Upstream value | Phase 6.4.2 metric | Phase 6.4.2 value | Difference | Unit | Status | Explanation |
|---|---:|---|---:|---:|---|---|---|
| evidence_link_records | 348997 | evidence_links | 348997 | 0 | link records | expected | Both count evidence-link records. |
| recovered_sentence_reference_occurrences | 290316 | recovered_links | 290316 | 0 | reference occurrences | expected | Link records and source-reference occurrences are distinct counting units. |
| empty_source_reference_items | 56550 | empty_link_occurrences | None | None | different: source reference items vs alternative sets | not_comparable | The Phase 6.4.2 set summary does not count empty link occurrences as a separate aggregate; these are not alternative-set counts. |
| claims_by_split.train.claims_total | 145449 | by_split.train.claims | 145449 | 0 | claims | expected | Claim-level counts; all-alternatives-complete eligibility is comparable to all concrete references recovered only for supported/refuted claims. |
| claims_by_split.train.claims_with_all_annotated_evidence_recovered | 108771 | by_split.train.claims_primary_eligible | 108771 | 0 | claims | expected | Claim-level counts; all-alternatives-complete eligibility is comparable to all concrete references recovered only for supported/refuted claims. |
| claims_by_split.train.claims_with_partially_recovered_evidence | 364 | by_split.train.claims_with_partial_item_recovery | None | None | claims | not_comparable | Claim-level counts; all-alternatives-complete eligibility is comparable to all concrete references recovered only for supported/refuted claims. |
| claims_by_split.train.claims_with_no_recovered_evidence | 675 | by_split.train.claims_with_no_recovered_items | None | None | claims | not_comparable | Claim-level counts; all-alternatives-complete eligibility is comparable to all concrete references recovered only for supported/refuted claims. |
| claims_by_split.paper_dev.claims_total | 9999 | by_split.paper_dev.claims | 9999 | 0 | claims | expected | Claim-level counts; all-alternatives-complete eligibility is comparable to all concrete references recovered only for supported/refuted claims. |
| claims_by_split.paper_dev.claims_with_all_annotated_evidence_recovered | 6591 | by_split.paper_dev.claims_primary_eligible | 6591 | 0 | claims | expected | Claim-level counts; all-alternatives-complete eligibility is comparable to all concrete references recovered only for supported/refuted claims. |
| claims_by_split.paper_dev.claims_with_partially_recovered_evidence | 25 | by_split.paper_dev.claims_with_partial_item_recovery | None | None | claims | not_comparable | Claim-level counts; all-alternatives-complete eligibility is comparable to all concrete references recovered only for supported/refuted claims. |
| claims_by_split.paper_dev.claims_with_no_recovered_evidence | 50 | by_split.paper_dev.claims_with_no_recovered_items | None | None | claims | not_comparable | Claim-level counts; all-alternatives-complete eligibility is comparable to all concrete references recovered only for supported/refuted claims. |
| claims_by_split.paper_test.claims_total | 9999 | by_split.paper_test.claims | 9999 | 0 | claims | expected | Claim-level counts; all-alternatives-complete eligibility is comparable to all concrete references recovered only for supported/refuted claims. |
| claims_by_split.paper_test.claims_with_all_annotated_evidence_recovered | 6602 | by_split.paper_test.claims_primary_eligible | 6602 | 0 | claims | expected | Claim-level counts; all-alternatives-complete eligibility is comparable to all concrete references recovered only for supported/refuted claims. |
| claims_by_split.paper_test.claims_with_partially_recovered_evidence | 11 | by_split.paper_test.claims_with_partial_item_recovery | None | None | claims | not_comparable | Claim-level counts; all-alternatives-complete eligibility is comparable to all concrete references recovered only for supported/refuted claims. |
| claims_by_split.paper_test.claims_with_no_recovered_evidence | 53 | by_split.paper_test.claims_with_no_recovered_items | None | None | claims | not_comparable | Claim-level counts; all-alternatives-complete eligibility is comparable to all concrete references recovered only for supported/refuted claims. |
| unique_referenced_page_ids | 14533 | unique_referenced_page_ids_not_computed | None | None | different: unique reference IDs vs set classifications | not_comparable | Unique page/reference-pair totals are not calculated as alternative-set metrics. |
| unique_referenced_page_ids_recovered | 14363 | unique_referenced_page_ids_recovered_not_computed | None | None | different: unique reference IDs vs set classifications | not_comparable | Unique page/reference-pair totals are not calculated as alternative-set metrics. |
| unique_referenced_page_ids_missing | 170 | unique_referenced_page_ids_missing_not_computed | None | None | different: unique reference IDs vs set classifications | not_comparable | Unique page/reference-pair totals are not calculated as alternative-set metrics. |
| unique_referenced_sentence_reference_pairs | 40930 | unique_referenced_sentence_reference_pairs_not_computed | None | None | different: unique reference IDs vs set classifications | not_comparable | Unique page/reference-pair totals are not calculated as alternative-set metrics. |
| unique_sentence_reference_pairs_recovered | 40574 | unique_sentence_reference_pairs_recovered_not_computed | None | None | different: unique reference IDs vs set classifications | not_comparable | Unique page/reference-pair totals are not calculated as alternative-set metrics. |
| unique_sentence_reference_pairs_missing | 356 | unique_sentence_reference_pairs_missing_not_computed | None | None | different: unique reference IDs vs set classifications | not_comparable | Unique page/reference-pair totals are not calculated as alternative-set metrics. |

### quality_report.json

| Upstream metric | Upstream value | Phase 6.4.2 metric | Phase 6.4.2 value | Difference | Unit | Status | Explanation |
|---|---:|---|---:|---:|---|---|---|
| evidence.links | 348997 | evidence_link_records_or_missing | 348997 | 0 | link records | expected | Both count link records. |
| evidence.expected_evidence_link_records | 348997 | evidence_link_records_or_missing | 348997 | 0 | expected link records | expected | Both count link records. |
| evidence.missing_evidence_link_records | 0 | evidence_link_records_or_missing | None | None | missing link records | not_comparable | Analyzer counts actual link rows; missing expected rows are represented by structural errors. |
| evidence.per_split.train.claims_with_empty_evidence_annotations | 35639 | by_split.train.claims_nei_verifier_eligible | 35639 | 0 | claims | expected | At-least-one-complete counts claims with one or more complete sets; Phase 6.4.2 eligibility requires every alternative complete. Difference is precisely claims with an incomplete alternative. |
| evidence.per_split.train.claims_with_at_least_one_complete_alternative_set | 108888 | by_split.train.claims_primary_eligible | 108771 | -117 | claims | expected | At-least-one-complete counts claims with one or more complete sets; Phase 6.4.2 eligibility requires every alternative complete. Difference is precisely claims with an incomplete alternative. |
| evidence.per_split.paper_dev.claims_with_empty_evidence_annotations | 3333 | by_split.paper_dev.claims_nei_verifier_eligible | 3333 | 0 | claims | expected | At-least-one-complete counts claims with one or more complete sets; Phase 6.4.2 eligibility requires every alternative complete. Difference is precisely claims with an incomplete alternative. |
| evidence.per_split.paper_dev.claims_with_at_least_one_complete_alternative_set | 6597 | by_split.paper_dev.claims_primary_eligible | 6591 | -6 | claims | expected | At-least-one-complete counts claims with one or more complete sets; Phase 6.4.2 eligibility requires every alternative complete. Difference is precisely claims with an incomplete alternative. |
| evidence.per_split.paper_test.claims_with_empty_evidence_annotations | 3333 | by_split.paper_test.claims_nei_verifier_eligible | 3333 | 0 | claims | expected | At-least-one-complete counts claims with one or more complete sets; Phase 6.4.2 eligibility requires every alternative complete. Difference is precisely claims with an incomplete alternative. |
| evidence.per_split.paper_test.claims_with_at_least_one_complete_alternative_set | 6605 | by_split.paper_test.claims_primary_eligible | 6602 | -3 | claims | expected | At-least-one-complete counts claims with one or more complete sets; Phase 6.4.2 eligibility requires every alternative complete. Difference is precisely claims with an incomplete alternative. |
| evidence.missing_evidence_link_records | 0 | analyzer_structural_errors | 0 | 0 | validation errors | expected | Quality audit and independent analyzer structural validations should both be zero; differences need investigation. |
| structural_errors | 0 | analyzer_structural_errors | 0 | 0 | validation errors | expected | Quality audit and independent analyzer structural validations should both be zero; differences need investigation. |
