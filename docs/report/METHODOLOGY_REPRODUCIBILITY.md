# Methodology and reproducibility appendix

## Experiment identity

* Experiment: Phase 6.4.13 end-to-end retrieval plus verification.
* Split: `paper_dev` only.
* Retrieval K: 5.
* Verifier K: 5.
* TF-IDF and embedding runs: same manifest-derived ordered population.
* Corpus used by the saved runs: frozen 40,574-sentence corpus under
  `results/phase6/4_5_clean_sentence_text/`.
* Gold mapping: the exact mapping in that same corpus directory.
* Runtime boundary: claim ID/text/split and retrieved passage text/provenance
  only. Gold labels and alternative evidence sets are opened for scoring after
  prediction.

A separate 37,494-row candidate at
`results/phase6/4_5_paper_test_isolated_v1/` was created after those runs. It
excludes 3,080 paper_test-only identities, retains 540 identities that also
have train/paper_dev provenance, and records the shared split memberships.
It preserves train and paper_dev mappings and validates that all their
evidence IDs resolve. It was not used for the reported runs or comparison;
the existing retrieval configuration was not changed.

## Population construction

The schema-v1 Phase 6 eligibility manifests under `results/phase6/4/` are the
population authority. The `paper_dev` primary manifest contains 6,591 claims;
the duplicate-exclusion manifest removes `FEVER:198218`, leaving 6,590.
The separate NEI verifier manifest contributes 3,333 claims. The 75
incomplete-evidence supported/refuted records are excluded. This gives
9,923 evaluated claims. Retrieval metrics use only the 6,590 primary claims.

## Retrieval and hit scoring

Both backends receive the FEVER claim text as query and use the same frozen
corpus, top K=5, and provenance. TF-IDF uses lexical vectors and positive
cosine similarity. Embedding retrieval uses
`sentence-transformers/all-MiniLM-L6-v2`, configured minimum relevance 0.35,
and cached normalized embeddings.

For primary claims, complete-alternative retrieval success at K is true when
all document IDs in at least one valid complete FEVER evidence alternative
appear in top K. Alternatives are kept separate; any one complete alternative
is sufficient. A separate any-reference metric requires only one annotated
reference document from any alternative. Neither measure is exhaustive
retrieval relevance precision/recall.

## Verification

The Phase 4 semantic/NLI verifier is unchanged:

* Semantic similarity threshold: 0.35.
* Entailment threshold: 0.75.
* Contradiction threshold: 0.75.
* Maximum evidence length: 384 tokens.
* Device: CPU.
* Conflict policy: if both entailment and contradiction thresholds are
  crossed, return unverifiable and set evidence conflict.
* Empty usable retrieval: unverifiable.

The CombinedVerifier also calls the FEVER-trained TF-IDF/logistic-regression
baseline for comparison; Phase 4 remains the final verdict. The Phase 6
baseline metadata states training used the `train` split and excluded
evaluation splits from training. Baseline model SHA-256:
`c0bfcfa6d0f83d6d4ba145a570e153a3666a03a056b0868ebbf13515155f9a5e`.

## Integrity and matching checks performed

1. Both required summaries and per-claim JSONL files exist.
2. Both JSONL files parse to 9,923 rows and 9,923 unique IDs.
3. Claim IDs are in the same order, claim texts match, and gold labels match
   row by row.
4. Both summaries state `paper_dev` and `paper_test_used: false`.
5. Population labels/supports are identical.
6. Retrieval configuration, Phase 4 configuration, corpus, provenance, and
   gold-mapping hashes match.
7. The embedding checkpoint is complete for 9,923 claims. Existing loader
   validation accepted its ordered prediction digest, metadata, model
   revisions, and hashes for both final output files.
8. The comparison utility independently recomputes classification and
   retrieval metrics from saved per-claim rows and checks population/order
   against the approved eligibility manifests.
9. The TF-IDF output directory is read-only input to the comparison; the new
   comparison is written separately.

The embedding checkpoint pins model revisions
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (MiniLM) and
`fa2804872c3b4bd748f38c0185cc85775361e735` (NLI DeBERTa). The TF-IDF run
summary does not pin the historical immutable NLI revision or code revision;
exact historical execution identity is therefore not fully auditable. The
current local NLI cache and the later embedding checkpoint identify
`fa2804872c3b4bd748f38c0185cc85775361e735`, but do not prove that the earlier
TF-IDF process loaded that revision. The historical TF-IDF source revision is
also **NOT RECOVERABLE**: the summary has no source hash, and the runner and
evaluation module have no committed history. Do not treat the latest prior
commit as the run's source tree.

## Reproduce the saved-output comparison

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts\phase6\compare_fever_end_to_end_runs.py
```

Default input paths:

```text
results/phase6/4_13_end_to_end_v1/tfidf_k5/
results/phase6/4_13_end_to_end_v1/embedding_k5/
```

Default derived output directory:

```text
results/phase6/4_13_comparison_v1/
```

The command refuses to overwrite an existing output directory. It does not
instantiate a retriever or verifier, load models, or perform inference. It
validates the embedding checkpoint using local cached model identity lookup
and reads saved results only. The output contains
`comparison_summary.json` and `paired_claim_comparison.csv`; source file
hashes are recorded in the JSON.

To run focused synthetic tests:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_phase6_4_13_comparison.py tests\test_phase6_4_13_end_to_end.py -q
```

Current validation for the report/comparison changes:

```powershell
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider --basetemp .pytest-tmp-report-full tests -q
.\.venv\Scripts\python.exe -m compileall -q src tests scripts
git diff --check
```

Result: **330 tests passed**; compilation passed; whitespace check passed
with line-ending warnings from unrelated pre-existing modified files. The
test run did not load transformer models or run a FEVER experiment.

## Metrics

Classification uses all 9,923 claims and fixed label order
`supported`, `contradicted`, `unverifiable`. Per-class precision, recall, and
F1 use zero division set to zero; macro values are unweighted class means.
Balanced accuracy equals macro recall for this three-class single-label
evaluation. Confusion-matrix rows are gold labels and columns are predicted
labels.

Retrieval measures are calculated only for primary claims (N=6,590). NEI
records are excluded from retrieval denominators. Verification coverage is
the fraction predicted supported or contradicted; unverifiable rate is its
complement.

The joint output contains diagnostic counts. A retrieval miss is not
necessarily a classification error, and NEI claims have no retrieval
classification. Do not treat the number of misses plus the hit-group errors
as a full classification-error decomposition.

## Reproducibility limitations

The saved summaries lack wall-clock durations, package versions for the
end-to-end inference environment, a historical source revision, and detailed
model-loading logs. Do not infer runtime from timestamps. The existing
`paper_dev` experiment is not an independent test result.

The original corpus used by the saved runs contains recovered evidence linked
to train, `paper_dev`, and `paper_test`. No `paper_test` claim evaluation was
performed. The separately versioned candidate removes paper_test-only text,
but retains 540 sentence identities with independent train/paper_dev
provenance that are also linked to `paper_test`. The guide must approve this
shared-evidence policy or require a stricter corpus before any final held-out
evaluation. See the
[research-integrity remediation](RESEARCH_INTEGRITY_REMEDIATION.md).
