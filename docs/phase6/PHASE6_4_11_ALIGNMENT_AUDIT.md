# Phase 6.4.11: Gold-label and evidence alignment audit

## Purpose and scope

This audit checks whether each saved page-title false-support diagnostic is
traceable to the exact original FEVER primary-verifier evidence-set input.
It only reads the saved Phase 6 artifacts; it does not run retrieval or model
inference and does not alter source corpora or prior experiment outputs.

The corrected audit writes to
`results/phase6/4_11_alignment_audit_v2/`. The prior
`results/phase6/4_11_alignment_audit/` results are not overwritten.

## Lineage and identity

The page-title comparison JSONL and NLI-passage diagnostic JSONL are checked
row-by-row for matching claim ID, claim text, and normalized gold label.
False-support examples are selected by their comparison row index and joined
to the diagnostic at that same index. The diagnostic's `evidence_set_index`
is preserved rather than inferred from `claim_id` or from the old diagnostic
case list.

The source input is resolved by the exact pair
`(claim_id, evidence_set_index)`, then checked for `split=paper_dev`,
`input_type=primary_verifier`, matching claim, and the original source label.
The recovered output retains `claim_id`, `source_record_id`,
`evidence_set_index`, `split`, and `input_type`.

The old 47-case file is read-only. Its passage payloads are reconciled as
per-claim multisets against the selected comparison/diagnostic rows. This
check is only a validation of lineage and does not choose an evidence-set
alternative.

## Passage and label checks

Each diagnostic passage must have a distinct source evidence item with the
same exact document ID and the same normalized full sentence. Text comparison
uses Unicode NFKC, casefolding, FEVER bracket-token decoding, and whitespace
collapse. For source evidence only, tab-delimited FEVER link metadata after
the sentence is excluded. No substring or fuzzy match is accepted, and
duplicate passages must be accounted for with one-to-one multiplicity.

The audit reports exact evidence-set matches, document mismatches,
passage-text mismatches, missing source records, ambiguous matches, and gold
label disagreements separately. Label disagreement is unresolved even when
passage alignment is exact.

## Outputs and reruns

The v2 directory contains:

* `false_support_cases_aligned.jsonl` — corrected per-record provenance and
  match results.
* `record_alignment_audit.jsonl` — per-record audit rows for direct review.
* `audit_summary.json` — counts for diagnostic records, unique claims,
  match-status classes, label disagreements, and unresolved records.

The script is deterministic. If the output directory already contains the
same complete outputs, a rerun is a no-op. If it contains different or
incomplete files, the script fails rather than overwriting them.

Run with:

```powershell
python scripts\phase6\audit_false_support_alignment.py
```

The focused regression tests are:

```powershell
python -m unittest tests.test_phase6_4_11_alignment_audit -v
```

The original v2 `unresolved_record_count` remains 2 under its strict
full-text definition. The separate versioned disposition closes the
investigation of those two cases, but does not change the v2 count or make the
records exact full-text matches. Report the result as 45 exact matches plus
two explained non-exact segments. This audit establishes provenance/alignment
only; it does not establish that the NLI verdicts or the broader end-to-end
RAG system are accurate.

## Current saved-artifact result

The v2 audit selected and audited 47 diagnostic records representing 38
unique claims. It aligned 45 records exactly and found no missing source
records, ambiguous identities, document mismatches, or gold-label
disagreements. Two records remain unresolved as strict passage-text
mismatches:

* `FEVER:209093`, source record `209093`, evidence set `0`: the diagnostic
  ends with `Warner Bros.` while the source evidence has `Warner Bros. .`.
* `FEVER:65790`, source record `65790`, evidence set `0`: the diagnostic
  passage ends at `Oooh yeah !`, while the source sentence continues with a
  closing quotation mark before its tab-delimited link metadata.

These are not treated as exact full-text matches: no punctuation trimming,
substring matching, or inferred equivalence is used to force alignment.

## Versioned mismatch dispositions

The source records and the corresponding recovered Wikipedia archive
sentences were checked. Both authoritative source texts match the clean
verifier inputs exactly. The saved NLI passages instead match the first
sentence segment emitted by `Phase4Verifier._split_into_sentences`:

* For `FEVER:209093`, the splitter ends the first segment after
  `Warner Bros.` and emits the final `.` separately.
* For `FEVER:65790`, the splitter ends the first segment after `Oooh yeah !`
  and emits the closing `''` separately.

The separate
`results/phase6/4_11_mismatch_dispositions_v1/` output records the source
reference, archive member, full source text, diagnostic text, exact segmented
texts, and the matching segment index. It does not change the v2 audit or
diagnostic files, and it does not claim that either diagnostic is an exact
full-sentence match. The disposition reports two explained non-exact
segmentations and zero unexplained target mismatches.

Accordingly, the strict exact count remains 45/47. Both mismatch
investigations have evidence-backed dispositions; do not describe them as
corrected source text or as additional exact matches. See
[`RESEARCH_INTEGRITY_REMEDIATION.md`](../report/RESEARCH_INTEGRITY_REMEDIATION.md)
for source-record details and validation.
