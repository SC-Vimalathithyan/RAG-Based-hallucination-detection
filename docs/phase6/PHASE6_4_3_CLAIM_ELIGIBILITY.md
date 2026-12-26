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

## Downstream evaluation enforcement

The schema-v1 manifests under `results/phase6/4/` are authoritative for
Phase 6.4 verifier evaluation, retrieval evaluation, and saved-ranking
protocol analysis. The shared loader validates the manifest schema and
record identities; it does not regenerate or modify these manifests.

For each evaluation split, retrieval claims are selected from
`primary_verifier_eligible.json` after removing records listed in
`duplicate_claim_exclusions.json`. Claims in
`incomplete_evidence_exclusions.json` are not accepted into the frozen
retrieval mapping. NEI records remain a separate verifier-only population and
are not included in retrieval denominators. The verifier input filter also
checks the exact approved alternative indices and preserves the gold-supplied
evidence payload for the verifier-only experiment. The saved-ranking analysis
accepts and reports only explicitly manifested exclusions; unknown extra or
missing eligible rankings fail validation.

Counts are derived from the loaded manifests rather than constants. In the
current manifests, `paper_dev` has 6,591 primary-eligible claims, of which
one duplicate (`FEVER:198218`) is excluded, leaving 6,590 retrieval claims.
The 12,254 prepared verifier alternatives become 12,253 after removing that
claim's alternative. The separate NEI verifier population remains 3,333
claims, and 75 incomplete-evidence claims remain excluded. The analogous
primary retrieval populations after duplicate exclusion are 108,771 for
train and 6,600 for paper_test; paper_test remains blocked from default
evaluation.

Corrected retrieval, saved-ranking protocol, and verifier-only outputs use
new subdirectories under `results/phase6/4_12_population_enforced_v1/`.
Previous rankings and experiment outputs are input-only and are not
overwritten. This implementation changes population selection, not the
approved strict-majority rule or Phase 4 model settings.
