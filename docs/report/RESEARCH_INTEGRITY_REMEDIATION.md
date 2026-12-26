# Research integrity remediation

## Scope and safeguards

This versioned remediation addresses only corpus split provenance, the two
Phase 6.4.11 evidence-text discrepancies, and historical TF-IDF provenance.
It did not modify the original frozen corpus, FEVER data, manifests,
configurations, experiment predictions, summaries, comparison outputs, or
finalized audit directories. No model inference, FEVER evaluation, or
`paper_test` claim evaluation was run.

## Issue 1 — FEVER corpus split isolation

### Investigation

`scripts/phase6/freeze_fever_retrieval_corpus.py` freezes the recovered
sentence records and builds mappings from the split-specific inputs in
`results/phase6/4_4/primary_verifier_inputs.jsonl`. The frozen input includes
`train`, `paper_dev`, and `paper_test`. Unlike the corpus, the reconstruction
file `data/processed/fever_clean_reconstruction/evidence_links.jsonl`
preserves each evidence link's source split, FEVER example ID, evidence-set
and item indexes, page/sentence identity, recovered sentence text, and
archive-member provenance. This makes reliable split-level identification
possible without guessing from document IDs.

The original frozen corpus contains 40,574 recovered sentence identities.
Split membership counts are 34,510 train, 3,467 paper_dev, and 3,620
paper_test. The train/paper_dev union contains 37,494 identities. Of the
paper_test-linked identities, 3,080 are paper_test-only and 540 also have
train and/or paper_dev provenance. Pairwise overlaps are 483 train/paper_dev,
519 train/paper_test, and 59 paper_dev/paper_test; overlaps are not additive
because some identities occur in more than two splits.

### Correction and policy

A separate corpus was created at
`results/phase6/4_5_paper_test_isolated_v1/`. Its policy retains an identity
only when a recovered train or paper_dev evidence link independently supports
its inclusion. It excludes all 3,080 paper_test-only rows. The 540 shared
rows are retained because their train/paper_dev provenance independently
justifies them; the sidecar records all source splits and marks each
paper_test-shared identity. All 231,073 train and paper_dev gold-mapping
records are preserved, and all their evidence IDs resolve in the new corpus.

The new corpus has 37,494 rows and includes standard corpus, provenance, and
gold-mapping files, an `evidence_split_membership.jsonl`, an independent
`validation_report.json`, and an `isolation_manifest.json` with input/output
SHA-256 hashes. The report validates that no paper_test-only ID is present and
that every included ID has train or paper_dev provenance.

This is **not a corpus with zero paper_test links**: the 540 shared identities
remain. The original paper_dev comparison still used the original
40,574-row corpus, and its results were not recomputed on the new corpus. The
new corpus is a separate candidate for a future, explicitly approved run.
Project-guide approval is still required on whether independent train/dev
provenance is sufficient for retaining shared text or whether all
paper_test-linked identities must be excluded, accepting the resulting
loss of 540 train/dev evidence identities.

**Status: PARTIALLY FIXED.** Test-exclusive recovered evidence has been
removed in a separately versioned candidate, with shared evidence disclosed.
The old results remain development results with their original corpus
limitation; no held-out evaluation is authorized by this change.

## Issue 2 — Phase 6.4.11 evidence-text discrepancies

### Source trace and root cause

Both references were verified against the raw FEVER `paper_dev` record, the
split-aware recovered link, the clean verifier input, and the corresponding
member of the acquired Wikipedia archive:

* `FEVER:209093`, source record `209093`, evidence set 0, reference
  `[247519, 247808, "Stadium_Arcadium", 1]`, archive member
  `wiki-pages/wiki-093.jsonl`. The authoritative sentence is
  `The album was released on May 9 , 2006 , on Warner Bros. .`
* `FEVER:65790`, source record `65790`, evidence set 0, reference
  `[82364, 94136, "Randy_Savage", 4]`, archive member
  `wiki-pages/wiki-082.jsonl`. The authoritative sentence is
  `He was recognizable by wrestling fans for his distinctively deep and raspy voice , his flamboyant ring attire , intensity exhibited in and out of the ring , using `` Pomp and Circumstance '' as his entrance music , and his signature catch phrase , `` Oooh yeah ! ''`

In both cases the diagnostic text is an exact output segment of
`Phase4Verifier._split_into_sentences`, not an altered source record. Its
regex splits after whitespace following `.`, `!`, or `?`. In the first case
the terminal `.` becomes a second punctuation-only segment. In the second,
the closing `''` markup becomes a second quote-only segment. The saved NLI
diagnostic retained the first segment only. No corpus extraction or
serialization corruption was found.

### Versioned disposition

The original v2 audit and NLI outputs remain unchanged. The new
`results/phase6/4_11_mismatch_dispositions_v1/` output records the exact
source text, diagnostic text, source reference, archive member, sentence
segments, and the exact segment index for each case. It does not normalize,
fuzzily match, or rewrite either text. The strict result remains 45/47
full-text matches; the two cases are explicitly classified as explained,
non-exact sentence-segmentation outputs. The new output reports two
defensible dispositions and zero unexplained target mismatches.

No NLI inference was rerun and no source or diagnostic text was corrected.
This resolves the uncertainty about the two discrepancies, but must not be
reported as 47/47 exact full-sentence matches.

**Status: FIXED by versioned disposition.** Both source sentences and
transformation causes are established; exact text alignment remains 45/47.

## Issue 3 — Historical TF-IDF run provenance

The saved TF-IDF summary identifies
`cross-encoder/nli-deberta-v3-small`, records the config, corpus, provenance,
mapping and manifest hashes, and timestamps the run at
`2026-12-25T07:04:06.343255+00:00`. Its summary and prediction hashes are
recorded in
[`TFIDF_HISTORICAL_PROVENANCE_SUPPLEMENT_V1.json`](TFIDF_HISTORICAL_PROVENANCE_SUPPLEMENT_V1.json).
It does not contain immutable model revisions, a source commit, or a
source-tree hash. There is no TF-IDF checkpoint or run-specific
model-loading log.

The current local cache points to NLI snapshot
`fa2804872c3b4bd748f38c0185cc85775361e735`. The later embedding checkpoint
also records this revision, but neither establishes which snapshot the earlier
TF-IDF process loaded. The latest prior commit is
`8c2e42bfbc187279f1175cb9c90ed4af899b8815`; the Phase 6.4.13 runner and
evaluation module have no committed history and are untracked in this
worktree. That commit is therefore not a source identity for the run.

The supplement records both the immutable NLI revision and the exact executed
source-code revision as **NOT RECOVERABLE**. It does not substitute the
current cache ref, embedding-run revision, or current commit, and it does not
claim that the two backends used identical weights or code.

**Status: NOT RECOVERABLE.** No historical experiment was rerun.

## Files created or modified

Created:

* `scripts/phase6/build_paper_test_isolated_fever_corpus.py`
* `scripts/phase6/disposition_phase6_4_11_mismatches.py`
* `tests/test_phase6_research_integrity.py`
* `results/phase6/4_5_paper_test_isolated_v1/` and its versioned corpus,
  mapping, provenance, split-membership, validation, and manifest artifacts
* `results/phase6/4_11_mismatch_dispositions_v1/` and its two versioned
  disposition artifacts
* `docs/report/TFIDF_HISTORICAL_PROVENANCE_SUPPLEMENT_V1.json`
* `docs/report/RESEARCH_INTEGRITY_REMEDIATION.md`

Updated: the Phase 6.4.11 audit documentation, Phase 6.4.13 documentation,
final report, results comparison, methodology/reproducibility appendix,
limitations, and Phase 6 roadmap.

## Validation and preserved artifacts

Focused deterministic tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider --basetemp .pytest-tmp-research-integrity tests\test_phase6_research_integrity.py tests\test_phase6_4_11_alignment_audit.py -q
```

That focused invocation passed 13 tests. The broader relevant regression
invocation also passed 83 tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider --basetemp .pytest-tmp-research-integrity tests\test_phase6_research_integrity.py tests\test_phase6_4_11_alignment_audit.py tests\test_phase6_4_13_end_to_end.py tests\test_phase6_4_5_corpus.py -q
```

Tests cover exclusion of test-only IDs, explicit retention and labeling of
shared IDs, non-test mapping integrity, exact sentence-segmentation
dispositions, rejection of a non-exact diagnostic, and regressions for the
existing Phase 6.4.13 evaluation/checkpoint and frozen-corpus builders.
`py_compile`, Pylance syntax checks, and `git diff --check` passed.

The TF-IDF summary and per-claim output retain SHA-256 values
`72b2a27f40b83ca39b2524cffd2f2d0f5b31e2aaa330e2e0b4d7b94ea01750ac` and
`6f35398ebc5ef767e6d4a7fe10dad4177dd6b6c9605885cb75491526a986a46f`.
The original corpus, mapping, provenance, freeze manifest, eligibility
manifests, retrieval configuration, Phase 4 configuration, embedding output,
and comparison output were not written by the remediation scripts.

No paper_test claims were evaluated, no expensive model inference was
performed, and no commit or push was made.

## Guide decisions and next step

The guide should decide whether the 540 sentences independently linked to
train/paper_dev and paper_test may remain in the candidate corpus. It should
also review the historical TF-IDF reproducibility limitation before using
the paired comparison as evidence of identical model/code conditions.

**Recommended next step:** obtain guide approval for the shared-evidence
policy, then run only a separately named `paper_dev` validation using the
new corpus and its exact mapping. Do not use `paper_test` until a final
held-out protocol is separately approved.
