# Phase 6.4.4: Evaluation Evidence Adapter

## Purpose and boundaries

The adapter resolves accepted Phase 6.4.3 eligibility manifests into per-alternative verifier inputs. It is evaluation preparation only: no models, retrieval benchmark, or final evaluation are run. Source datasets and production modules are read-only.

## Output schema

Outputs are under `results/phase6/4_4/`:

- `primary_verifier_inputs.jsonl`: one JSON object per eligible claim alternative. Fields: `input_type`, `claim_id`, `source_record_id`, `split`, `source_label`, `claim`, `evidence_set_index`, `evidence`, and `retrieval_metrics`. The evidence array follows source item order and contains stable `evidence_document_id` (`FEVER-WIKI:<page_id>:<sentence_id>`), page/sentence IDs, exact sentence text, archive member, source claim/record, set/item indices, and original source reference.
- `nei_verifier_inputs.jsonl`: one JSON object per empty NEI claim, with original identity/text/label, an empty `evidence` array, and retrieval recall/coverage set to `not_applicable`.
- `adapter_summary.json`: input manifest checksums and record counts by split.

Each alternative creates one separate record. Alternatives are never pooled. The adapter fails on missing or duplicate link targets, source/index/reference mismatch, unrecovered status, missing page/sentence, text mismatch, or provenance inconsistency.

## Actual corpus counts

The adapter generated 243,212 primary alternative inputs from 121,964 eligible claims, plus 42,305 NEI verifier inputs:

| Split | Primary claims | Primary alternative inputs | NEI verifier inputs |
|---|---:|---:|---:|
| train | 108,771 | 218,819 | 35,639 |
| paper_dev | 6,591 | 12,254 | 3,333 |
| paper_test | 6,602 | 12,139 | 3,333 |

The total alternative input count exceeds primary claim count because eligible claims can have multiple alternatives. All NEI records have empty evidence and retrieval measures N/A.

## Validation and limitations

Sixteen named synthetic tests exercise separation, ordering, provenance, safe failures, NEI handling, and determinism. Full suite/compile/diff validation results are recorded after execution. Adapter generation validates actual records as it resolves them. The adapter does not apply duplicate exclusions to remove records from the eligibility set; duplicate exclusions remain a separate Phase 6.4.3 manifest for downstream population selection. Recovered FEVER evidence annotations are not exhaustive retrieval judgments.

### Repository artifact note

The generated `primary_verifier_inputs.jsonl` contains 243,212 primary alternative inputs and is approximately 230 MB. It is retained locally and excluded from Git because of its size. It can be regenerated using `scripts/phase6/build_fever_evidence_adapter.py` from the Phase 6.4.3 eligibility manifests and the recovered FEVER evidence data. The adapter summary and NEI verifier inputs are included in the repository. Excluding this generated artifact does not change the evaluation protocol or its eligibility decisions.