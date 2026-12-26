# Phase 6.4.13: End-to-end FEVER retrieval and verification

## Status

The leakage-separated pipeline, scoring path, CLI, synthetic regression
tests, checkpoint integrity, and resume support are implemented. Both the
TF-IDF and embedding `paper_dev` experiments are complete and saved under
`results/phase6/4_13_end_to_end_v1/`. Their paired, saved-output comparison
is under `results/phase6/4_13_comparison_v1/`. Embedding improves retrieval
hit rate @5 but has lower classification accuracy and macro-F1 in this
experiment. The evaluation is development-only (`paper_dev`); final
`paper_test` is explicitly unavailable in this runner.

This is a separate retrieval-plus-verification experiment. It does not replace
or modify the existing verifier-only evaluation, which intentionally uses
gold-supplied evidence and strict-majority aggregation.

## Leakage boundary

The runtime claim loader reads the schema-v1 primary, NEI, and
duplicate-exclusion manifests. Eligibility manifest JSON is deserialized, then
each eligible record is immediately projected to a `RuntimeClaim` containing
only `claim_id`, claim text, and split. The runtime list and downstream
inference code cannot access labels, evidence references, or
`evidence_set_index` values. Only the claim string is passed to the retriever.
The retriever loads the selected frozen retrieval corpus and receives no gold
records.

Retrieved passages are reduced to only `document_id` and text before being
passed to the existing `CombinedVerifier`. Retrieval rank, retrieval score,
page/sentence provenance, source archive member, gold labels, and gold
alternatives are not verifier inputs. The frozen corpus CSV contains
`document_id`, `domain`, and `text`; both retriever result schemas include
those fields plus `retrieval_score`. There is no separate `passage_id`. Here
`document_id` is the sentence-level passage identity. Page and sentence
provenance is joined by that ID after prediction and is retained in scored
per-claim output.
`CombinedVerifier` delegates the final verdict to Phase 4; its baseline signal
does not override the Phase 4 result.

The runner resolves the gold mapping inside the same selected corpus directory
as `fever_retrieval_corpus.csv`; with the checked-in retrieval configuration,
this is
`results/phase6/4_5_clean_sentence_text/fever_gold_evidence_mapping.jsonl`.
It fails clearly if the mapping is missing and loads it only after collecting
every prediction. The existing dataset loader validates that every gold
evidence `document_id` is present in that exact frozen corpus. The SHA-256 and
path recorded in metadata refer to the same mapping file used by the scoring
loader. Only after loading does the scoring function join predictions to gold
evaluation records.

The saved TF-IDF and embedding results used the original 40,574-row corpus,
which contains evidence linked to all source splits. A separate
`results/phase6/4_5_paper_test_isolated_v1/` candidate excludes the 3,080
paper_test-only sentence identities and retains 540 identities that also have
train and/or paper_dev provenance. Its mapping includes train and paper_dev
only, and every included mapping ID resolves. The shared-evidence policy
requires project-guide approval. This candidate was not used for the saved
results; the checked-in retrieval configuration remains unchanged.

## Population and retrieval

The development population includes schema-v1 primary-eligible claims after
the approved duplicate exclusions and the separate schema-v1 NEI
verifier population. Incomplete-evidence supported/refuted claims remain
excluded. NEI claims are classified against their gold `unverifiable` label,
but retrieval metrics are N/A for them because they have no gold evidence.

The configured TF-IDF or embedding retriever receives claim text and returns
the top five ranked corpus documents. The verifier may receive top 1, 3, or 5
of those documents (`--verifier-top-k`). Retrieval metrics are scored at
K=1, 3, and 5 using exact frozen document IDs:

* **Any-reference hit:** at least one gold document ID from any valid
  alternative appears in top K.
* **Complete-alternative hit (retrieval success):** every gold document ID
  from at least one complete alternative appears in top K. Alternatives are
  not pooled; one complete alternative is sufficient.

`retrieval_hit_rate_at_verifier_k` uses complete-alternative hits among
retrieval-evaluable supported/refuted claims. The per-claim output also
contains any-reference and complete-alternative metrics at all protocol K
values. Gold references are not treated as exhaustive judgments.

## Verification and joint analysis

The existing Phase 4 semantic/NLI verifier runs through `CombinedVerifier`
with its configured Phase 4 behavior unchanged. If retrieval yields no
non-empty passage, the pipeline emits `unverifiable` without calling the
verifier. Threshold-level entailment/contradiction conflict remains
`unverifiable` with `evidence_conflict=true`, as in the existing NLI policy.

Claim-level classification metrics cover primary and NEI records:
accuracy, macro precision/recall/F1, balanced accuracy, per-class report, and
confusion matrix ordered `supported`, `contradicted`, `unverifiable`.
Verification coverage is the fraction with a supported or contradicted
verdict; the unverifiable rate is reported separately.

The report distinguishes retrieval misses from classification errors:

* `retrieval_misses`: primary claims without a complete alternative hit at
  the verifier K.
* `verifier_errors_after_retrieval_hit`: incorrect final predictions on
  primary claims whose full annotated evidence alternative was retrieved.
* `incorrect_predictions_after_retrieval_miss`: incorrect predictions on
  primary retrieval misses.
* `classification_errors_total`: all incorrect primary and NEI predictions.

These are diagnostic strata, not causal attributions: a hit on non-exhaustive
FEVER evidence does not prove that the verifier had sufficient context.

## Per-claim outputs and reproducibility

The runner writes only under
`results/phase6/4_13_end_to_end_v1/` and refuses to overwrite an existing
output directory. Use distinct subdirectories for separate retriever/K runs.
Embedding runs automatically checkpoint every 100 completed claims by default;
set `--checkpoint-interval` to change that interval. Checkpoints are kept only
inside that embedding run's output directory, at
`.phase6_4_13_checkpoint/checkpoint.json`. TF-IDF runs do not create or use
embedding checkpoints.

Start a fresh embedding run:

```powershell
.\.venv\Scripts\python.exe scripts\phase6\run_fever_end_to_end_evaluation.py `
  --retriever embedding --verifier-top-k 5 `
  --checkpoint-interval 100 `
  --output-dir results\phase6\4_13_end_to_end_v1\embedding_k5
```

Resume that interrupted run using the same output directory:

```powershell
.\.venv\Scripts\python.exe scripts\phase6\run_fever_end_to_end_evaluation.py `
  --retriever embedding --verifier-top-k 5 `
  --checkpoint-interval 100 --resume `
  --output-dir results\phase6\4_13_end_to_end_v1\embedding_k5
```

The checkpoint is an atomically replaced schema-v2 JSON snapshot containing a
validated ordered prefix of predictions, completion count, completion marker,
and run metadata. Every checkpoint stores a SHA-256 digest of the complete
ordered prediction list, using canonical UTF-8 JSON (sorted object keys,
compact separators, and order-preserving arrays). Resume recalculates this
digest and rejects modified verdicts, retrieved text/provenance, or reordered
records even when the changed content is otherwise structurally valid.

Metadata binds the checkpoint to `paper_dev`, the retriever and K values,
ordered claim IDs and runtime population hash, corpus, provenance, gold-mapping,
retrieval/Phase 4 configuration and manifest hashes, and the baseline model
hash. Embedding and NLI model identities include their Hugging Face model IDs
and immutable cached snapshot revisions. These revisions are resolved using
cache-only Hugging Face Hub lookup before inference; if a configured snapshot
is unavailable locally, the run fails clearly rather than downloading a model.
The gold mapping is hashed before inference for checkpoint identity only; its
labels and evidence records are still loaded for scoring only after all
predictions exist. On resume, metadata and prediction content are checked;
only a contiguous prefix of the expected claim order is accepted. Missing
records within that saved prefix, duplicate, reordered, malformed, or
unexpected records fail closed; an absent suffix is treated as pending work.
The verifier and retriever are initialized only after checkpoint validation.

After both final files are atomically written, their SHA-256 hashes are stored
in the completion marker. Every encounter with a completed checkpoint verifies
that both files exist and match those hashes; missing or changed output fails
closed and a completed run is never silently repeated. Successful final output
writing marks the retained checkpoint complete, so a later resume attempt
fails instead of rerunning claims.

Final output files are atomically replaced only when resuming a valid,
incomplete checkpoint, allowing recovery if interruption occurs while final
files are being written. Arbitrary files in the output directory prevent
resume. A complete checkpoint is not resumable.

Use distinct subdirectories for separate TF-IDF retriever/K runs, for example:

```powershell
.\.venv\Scripts\python.exe scripts\phase6\run_fever_end_to_end_evaluation.py `
  --retriever tfidf --verifier-top-k 5 `
  --output-dir results\phase6\4_13_end_to_end_v1\tfidf_k5
```

The per-claim JSONL stores prediction, gold scoring label, complete-alternative
retrieval hit, retrieval metrics, ranked sentence-level `document_id` values,
text/scores and source page/sentence provenance, NLI passage scores, verifier
scores, conflict, and reason. The JSON summary stores aggregate metrics,
counts, configuration hashes, the exact gold mapping path and hash, and
experiment flags.

Do not pass `paper_test`; the runner has no test-split option. Run the
synthetic-only tests with:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_phase6_4_13_end_to_end.py -q
```

## Limitations

Both backends have saved claim-level `paper_dev` results. Per-run runtime and
detailed model-loading logs were not recorded. The embedding checkpoint was
validated against its prediction digest, cached model revisions, and both
final output hashes. The TF-IDF summary does not independently record an
immutable NLI revision or code revision. The comparison and these limitations
are detailed in
[`docs/report/RAG_HALLUCINATION_DETECTION_FINAL_REPORT.md`](../report/RAG_HALLUCINATION_DETECTION_FINAL_REPORT.md).

Checkpointing does not reconstruct progress from runs made before checkpoint
support. FEVER evidence is incomplete/non-exhaustive; retrieval miss and
verifier-error strata must be interpreted accordingly. Results are claim
level; no alternative-set verifier voting is used for this end-to-end track,
because each claim is verified once against its retrieved top-K passages.
