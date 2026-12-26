# Limitations and future work

## What the current results support

The saved `paper_dev` runs support a narrow observation: embedding retrieval
achieved higher FEVER complete-alternative hit rates than TF-IDF, while the
embedding run's claim-level accuracy and macro-F1 were lower under the same
configured Phase 4 verifier. They do not prove that embedding retrieval is
generally better at evidence retrieval or that either complete system
generalizes to other topics.

## Limitations

### Evaluation split and corpus composition

No `paper_test` claims were evaluated. The original corpus used by the saved
development runs includes evidence linked to all source splits, including
3,080 paper_test-only sentence identities. A separate versioned corpus
candidate excludes those 3,080 identities. It retains 540 identities also
linked to `paper_test` because each has independent train and/or `paper_dev`
provenance; this policy is explicit but still requires guide approval. The
saved results were not recomputed on the new corpus. Do not present a future
`paper_test` result as independent until the guide approves the shared
evidence policy or a stricter corpus is created.

### Eligibility and evidence coverage

The experiment uses the documented schema-v1 manifests: one cross-split
duplicate is excluded from the primary paper_dev set, and incomplete-evidence
supported/refuted claims remain excluded. FEVER evidence is not exhaustive.
The retrieval corpus reconstruction also records missing source pages and
sentences. A complete-alternative hit/miss is therefore an annotation-based
measure, not a complete judgment of whether any useful evidence was found.

### Classification errors

Both systems have weak recall for supported and unverifiable claims and a
pronounced contradiction prediction bias. Embedding has higher contradiction
recall but lower supported and unverifiable recall in this run. No threshold
calibration or model tuning was done for this report. Reusing these same
`paper_dev` claims to tune and then claim independent validation would be
invalid.

### Model and run reproducibility

The embedding checkpoint pins immutable embedding and NLI snapshot revisions
and verifies its prediction content and final files. The TF-IDF run summary
does not record an immutable NLI revision or source revision. The current
cache and later embedding checkpoint are not proof of the earlier TF-IDF
model snapshot; its exact model revision and executed source-code revision
are marked **NOT RECOVERABLE** in the versioned provenance supplement. Shared
config and corpus hashes do not prove identical historical code or model
weights.

### Architecture and scope

The FEVER evaluation takes a human-authored claim as input; it does not run
the application's question answering or answer-generation path. The default
application generator is extractive. Optional FLAN-T5 can generate new text
and can introduce claims not present in the evidence. Claim extraction uses
punctuation/clause heuristics and may split compound claims or lose context.

The system does not evaluate source authority, recency, or credibility.
Sentence splitting and the 384-token evidence limit can lose context, and
NLI scores are not calibrated truth probabilities. `Unverifiable` expresses
evidence insufficiency, not falsity.

### Research evidence and citations

The repository contains a verified citation for FEVER and model-card links,
but not a comprehensive scholarly literature review. Add authoritative and
verified references before academic submission; do not infer acceptance or
indexing status from this project work.

## Recommended future work

1. **Guide review:** review the report, metrics, and limitations before
   authorizing held-out evaluation.
2. **Held-out corpus policy:** review the versioned candidate that excludes
   test-exclusive evidence and records 540 shared identities; approve that
   policy or require exclusion of all test-linked identities before any
   held-out run.
3. **Reproducibility:** record immutable model revisions, source revision,
   dependency versions, hardware/device, run duration, and output hashes for
   each backend run.
4. **Alignment audit:** preserve the strict 45/47 exact-text result and review
   the versioned source-segmentation dispositions for both mismatches.
5. **Human review:** inspect representative errors and FEVER annotation
   ambiguity without changing frozen corpus, labels, or saved outputs.
6. **Abstention/calibration:** design validation-only calibration for
   confidence and coverage, then freeze before any final evaluation.
7. **Richer evidence handling:** investigate document context, multi-passage
   reasoning, source quality, and truncation with new versioned experiments.
8. **Broader validation:** after approval, evaluate on an independent,
   leakage-controlled held-out dataset and report class metrics, confidence
   intervals where justified, and paired comparisons.
9. **Frontend integration:** have the teammate implement the web UI against a
   reviewed backend contract; no frontend is included here.
10. **Publication:** add verified literature and choose a venue only after
    guide review. No publication or journal indexing is claimed.
