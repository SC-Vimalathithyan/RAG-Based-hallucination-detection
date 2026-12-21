# Phase 6.3 – Dataset Quality and Split Validation

## Purpose and scope

Phase 6.3 checks the normalized FEVER claims and reconstructed evidence artifacts before experimental evaluation. The audit does not rewrite, deduplicate, merge, relabel or reassign any source or processed records. It reports structural errors separately from dataset quality warnings. It does not run Phase 6.4 model evaluation.

The implementation is `scripts/validate_fever_quality.py`; fixture-based tests are in `tests/test_fever_dataset_quality.py`. The generated full-corpus report is `data/processed/fever/quality_report.json`, excluded from Git by the existing FEVER processed-data ignore rule.

## Validation rules

The validator checks JSONL parsing, exact claim/page/sentence/link field sets, claim IDs, source label mapping, labels, split consistency and nested evidence structure. It checks links against the original reference contents and their exact split, example ID, source record ID, evidence-set index and evidence-item index. Indexes must be nonnegative integers; booleans and strings are rejected.

For each recovered link, it checks the link page and sentence IDs, exact recovered text, link archive member against the sentence record, sentence archive member against the page record, and agreement between sentence and page titles. Archive provenance is compared with stored corpus records; it is not inferred from a page ID.

Recovery statuses follow `scripts/reconstruct_fever_evidence.py`:

- `recovered`: the reference contains a valid page ID and nonnegative integer sentence ID, and both page and sentence are present.
- `page_not_found`: the page ID is valid but absent from the recovered page corpus.
- `sentence_id_not_found`: the page exists but the requested sentence does not.
- `invalid_source_reference`: the source set/reference structure or concrete page/sentence values are invalid.
- `empty_source_reference`: both extracted page ID and sentence ID are null.

Every expected evidence-link record, including empty source references represented by the reconstruction script, must have exactly one corresponding link. Duplicate and missing link records are structural errors. Malformed JSONL records and malformed nested annotations are reported while the audit continues through other valid records.

An alternative evidence set is **complete and usable** only when it contains one or more valid concrete source references and every reference has exactly one recovered link with valid provenance and matching text. Empty/null annotations are counted separately from concrete references that fail recovery. A set mixing empty and concrete references is malformed, is reported as a quality warning, and cannot count as complete. The original source annotations are left unchanged.

## Structural errors and quality warnings

Structural errors mean the stored records disagree with expected schemas, identifiers, references, statuses or provenance, or contain malformed structures. The `structural_validation_passed` flag is true only when this error list is empty.

Quality warnings describe review conditions without declaring the data structurally invalid. Duplicate claim-text groups, including groups with multiple labels, are warnings. Different labels inside a duplicate group are not automatically considered annotation errors: FEVER records may have distinct source annotations and evidence contexts. Mixed empty/concrete sets are also warnings and are excluded from complete-set counts.

The duplicate normalizer applies Unicode NFKC normalization, case folding and whitespace collapsing. It is deterministic, but normalization does not establish semantic equivalence. Normalized duplicate groups are candidate matches for manual review. Exact and normalized matches are reported; no records are removed, merged or relabeled.

## Full-corpus audit results

The audit completed with **zero structural errors**. It read 165,447 claims, 14,363 recovered pages, 40,574 recovered sentences and 348,997 evidence-link records. All 348,997 expected link records were present exactly once. Recovered links passed the archive-member, page-title, page/sentence identity and sentence-text consistency checks.

| Split | Claims | Supported | Contradicted | Unverifiable | Claims with at least one complete alternative set |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 145,449 | 80,035 | 29,775 | 35,639 | 108,888 |
| paper_dev | 9,999 | 3,333 | 3,333 | 3,333 | 6,597 |
| paper_test | 9,999 | 3,333 | 3,333 | 3,333 | 6,605 |

| Split | Empty/no concrete evidence annotations | Concrete-reference claims: all recovered | Partial recovery | No concrete reference recovered | Mixed empty/concrete sets |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 35,639 | 108,771 | 364 | 675 | 0 |
| paper_dev | 3,333 | 6,591 | 25 | 50 | 0 |
| paper_test | 3,333 | 6,602 | 11 | 53 | 0 |

Evidence-link status counts were 290,316 `recovered`, 56,550 `empty_source_reference`, and 2,131 `page_not_found`. No `sentence_id_not_found` or `invalid_source_reference` links were found in this acquired corpus. “All recovered”, “partial” and “none recovered” partition claims with concrete page/sentence references. The complete-alternative count can exceed “all recovered” because one alternative may be complete while another is incomplete.

## Duplicate candidates and split overlap

The audit found 6,232 exact duplicate claim-text groups (10,308 rows beyond the first) and 6,255 normalized candidate groups (10,338 rows beyond the first). Exact duplicates had 807 groups with multiple labels; normalized candidate groups had 808. Those groups are review flags, not automatic annotation errors.

There are **three** exact cross-split duplicate groups affecting **six unique records**. The normalized analysis reports the same three groups and six records:

- “Warren Beatty co-wrote Reds.” — train and paper_test.
- “Floyd Mayweather Jr. is a professional boxer.” — train and paper_test.
- “Saturn is a planet in the Solar System.” — train and paper_dev.

All six records have the supported label. These are claim-level cross-split duplicate candidates and are a potential evaluation contamination risk. No split assignments were changed.

Source-document overlap is reported separately: train–paper_dev share 451 pages / 485 page-sentence pairs; train–paper_test share 499 / 519; paper_dev–paper_test share 67 / 59. Shared Wikipedia pages or sentences are not automatically claim leakage. They may matter for a source-document holdout design, so the experimental protocol should state its split unit.

## Readiness and Phase 6.4 considerations

The data is **partially ready** for Phase 6.4. Structural and provenance checks pass, and the official train/dev/test files remain intact. The three claim-level cross-split duplicate pairs, 778 concrete-reference claims with no recovered sentence, and 400 partially recovered claims require a documented evaluation inclusion policy. Apply any exclusion rule consistently across comparable configurations and decide it without test-result-driven tuning.

The 42,305 claims with no concrete page/sentence reference are separate from failed evidence recovery and include the FEVER unverifiable class. Evidence-based configurations need an explicit policy for these examples. All examples use the `general` domain value, so this corpus alone cannot establish cross-domain performance. Dataset quality validation is not a model-performance result, and Phase 6.4 evaluation has not been run here.

## Running the audit

From the repository root:

```powershell
.venv\Scripts\python.exe scripts\validate_fever_quality.py
.venv\Scripts\python.exe -m pytest -p no:cacheprovider tests\test_fever_dataset_quality.py -v
```

The validator prints a JSON report and writes the ignored report to `data/processed/fever/quality_report.json`. Use `--data-dir` and `--output` to target a fixture or a separate report path. The script does not write to claim or evidence JSONL inputs.
