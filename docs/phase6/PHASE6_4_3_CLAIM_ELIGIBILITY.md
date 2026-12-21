# Phase 6.4.3: Claim Eligibility and Duplicate-Exclusion Manifests

## Policy and inputs

This phase converts the accepted Phase 6.4.2 set-completeness audit into reproducible eligibility and exclusion manifests. It reads the audit JSON and processed FEVER split JSONL. It does not alter source rows, labels, or split assignments.

Supported/refuted records are evidence-eligible only when the audit marks every alternative set `complete`. Any incomplete or malformed alternative excludes the claim. Legitimately empty NEI claims remain eligible for verifier-only use, carry no evidence sets, and mark retrieval recall and evidence coverage `not_applicable`.

Duplicate keys use NFKC, case folding, whitespace trim/collapse, and preserve punctuation. Cross-split duplicate groups retain the earliest split by fixed precedence `train`, `paper_dev`, `paper_test`, with source ID as tie-breaker. Held-out copies are listed with retained IDs and exact reasons. Shared evidence alone is not used for duplicate detection. Same-split repeated claims do not create duplicate exclusions.

## Outputs

Under `results/phase6/4/`:

- `primary_verifier_eligible.json`: eligible supported/refuted claims with source identity, split, original label, original text, normalized key, all evidence references, and set classifications.
- `nei_verifier_only_eligible.json`: legitimate empty NEI claims; no evidence references; retrieval measures N/A.
- `incomplete_evidence_exclusions.json`: supported/refuted claims failing evidence eligibility, with set classifications and reasons.
- `duplicate_claim_exclusions.json`: excluded cross-split copies and the retained claim identity.
- `phase6_4_3_manifest_summary.json`: counts by split and label, manifest totals, precedence, audit checksum, and filenames.

Evidence and duplicate exclusions are separate and may overlap; they are not added together. Primary evidence eligibility is reported before applying duplicate exclusions, so a downstream evaluation population must subtract duplicate exclusions without changing the evidence audit.

## Generated counts

| Split | Input | Primary evidence eligible | NEI verifier-only | Incomplete evidence excluded | Duplicate excluded |
|---|---:|---:|---:|---:|---:|
| train | 145,449 | 108,771 | 35,639 | 1,039 | 0 |
| paper_dev | 9,999 | 6,591 | 3,333 | 75 | 1 |
| paper_test | 9,999 | 6,602 | 3,333 | 64 | 2 |

Manifest totals: 121,964 primary evidence-eligible records, 42,305 NEI verifier-only records, 1,178 incomplete-evidence exclusions, and three duplicate exclusions. The evidence categories partition all 165,447 source claims: 121,964 + 42,305 + 1,178 = 165,447. Duplicate exclusions are separately counted and can overlap those categories.

Duplicate records: `FEVER:198218` in paper_dev is excluded in favor of train `FEVER:142165` (Saturn); paper_test `FEVER:154383` is excluded in favor of train `FEVER:216752` (Warren Beatty); paper_test `FEVER:36399` is excluded in favor of train `FEVER:57807` (Floyd Mayweather). All are `SUPPORTS`.

## Validation and limitations

The generator checks audit/source ID, split, and label consistency; emits stable split/source-ID ordering; and has 18 synthetic tests for eligibility, NEI, normalization, duplicate retention, and summary reconciliation. Run it with:

```powershell
.venv\Scripts\python.exe scripts\phase6\build_fever_eligibility_manifests.py
```

Manifest regeneration must be compared byte-for-byte using an alternate output directory before claiming deterministic validation. Current test/full-suite and regeneration status should be recorded only after running those checks. The manifests do not run Track A or Track B, train models, or apply model predictions. Duplicate exclusions can overlap incomplete-evidence exclusions; the summary explicitly keeps these counts separate.

## Eligibility by split and original label

| Split / original label | Input claims | Primary evidence eligible | NEI verifier-only eligible | Incomplete evidence excluded |
|---|---:|---:|---:|---:|
| paper_dev|NOT ENOUGH INFO | 3333 | 0 | 3333 | 0 |
| paper_dev|REFUTES | 3333 | 3301 | 0 | 32 |
| paper_dev|SUPPORTS | 3333 | 3290 | 0 | 43 |
| paper_test|NOT ENOUGH INFO | 3333 | 0 | 3333 | 0 |
| paper_test|REFUTES | 3333 | 3298 | 0 | 35 |
| paper_test|SUPPORTS | 3333 | 3304 | 0 | 29 |
| train|NOT ENOUGH INFO | 35639 | 0 | 35639 | 0 |
| train|REFUTES | 29775 | 29494 | 0 | 281 |
| train|SUPPORTS | 80035 | 79277 | 0 | 758 |

Validation: 18 focused Phase 6.4.3 tests passed; the full suite passed 143 tests. Compilation, JSON/manifest count reconciliation, byte-identical comparison of all five outputs, and `git diff --check` passed. One existing pytest cache warning was emitted.
