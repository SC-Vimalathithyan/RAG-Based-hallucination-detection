# Phase 6 roadmap: experimental evaluation and reporting

Phase 6 records dataset preparation, evaluation code, saved experiments, and
research reporting. Implementation tests, development experiments, and
independent held-out evaluation are distinct milestones. The project is **not
complete for final submission** while the held-out protocol, guide review, and
remaining audit disposition are pending.

## 6.1 Experimental design and methodology — documented

The evaluation objectives, label mapping, metrics, split controls, evidence
requirements, and limitations are documented in
[PHASE6_DESIGN.md](PHASE6_DESIGN.md). The design is methodology, not an
experimental result.

## 6.2 Dataset acquisition and restructuring — implemented/documented

FEVER files and referenced evidence were acquired/reconstructed and their
source IDs, split names, evidence sets, provenance, and hashes were retained.
See [FEVER_ACQUISITION.md](FEVER_ACQUISITION.md). The repository does not
contain acquired SciFact, VitaminC, or HaluEval data.

## 6.3 Dataset quality and eligibility — implemented/tested

The FEVER quality checks, completeness audit, schema-v1 eligibility
manifests, incomplete-evidence exclusions, and duplicate exclusions are
available. The `paper_dev` evaluation population is 6,590 primary retrieval
claims plus 3,333 NEI verifier-only claims after applying the approved
manifests. Frozen data and manifests remain unchanged by the report work.
See [PHASE6_3_DATASET_QUALITY.md](PHASE6_3_DATASET_QUALITY.md) and
[PHASE6_4_3_CLAIM_ELIGIBILITY.md](PHASE6_4_3_CLAIM_ELIGIBILITY.md).

## 6.4 Baseline and combined-system evaluation — development experiment saved; audit follow-up pending

Implemented evaluation tracks include the separate verifier-only
gold-evidence protocol and Phase 6.4.13 end-to-end retrieval-plus-verification.
The approved strict-majority rule for verifier-only evaluation is unchanged.
The end-to-end evaluator uses retrieved passages only and opens gold labels
and evidence alternatives after prediction.

Saved TF-IDF and embedding `paper_dev` runs exist under
`results/phase6/4_13_end_to_end_v1/`. Their embedding checkpoint and final
outputs passed the current integrity validation. The two runs contain the
same 9,923 ordered claims and matching common corpus/configuration/gold
mapping hashes. No model inference was performed during the saved-output
comparison/reporting work.

**Remaining issue:** the Phase 6.4.11 strict gold-evidence alignment audit
still has 45/47 exact passage-text matches and no label disagreement. A
versioned artifact now traces the two non-exact passages to exact outputs of
the Phase 4 sentence splitter. Keep them classified as explained non-exact
segments, not exact full-sentence matches. See
[PHASE6_4_11_ALIGNMENT_AUDIT.md](PHASE6_4_11_ALIGNMENT_AUDIT.md).

**Held-out corpus caveat:** the frozen retrieval corpus was built from
recovered evidence associated with train, `paper_dev`, and `paper_test`.
The separate candidate corpus removes 3,080 paper_test-only identities and
retains 540 that also have non-test provenance. No `paper_test` claims were
evaluated, and the new candidate has not been evaluated. The guide must
approve the shared-evidence policy or require stricter exclusion before a
final held-out protocol can proceed.

## 6.5 Metrics, comparison, and error analysis — paper_dev scope completed

Classification metrics, confusion matrices, retrieval-hit rates at K=1, 3,
and 5, paired TF-IDF/embedding differences, and representative saved-record
error analysis are documented in
[the final report](../report/RAG_HALLUCINATION_DETECTION_FINAL_REPORT.md).
The reproducible saved-output comparison writes to the new
`results/phase6/4_13_comparison_v1/` directory and does not overwrite the
experiment outputs.

The result is mixed: embedding improves the complete-alternative retrieval
hit rate @5 by 5.3111 percentage points but lowers classification accuracy
by 5.2807 points and macro-F1 by 0.0774. The comparison is not evidence that
embedding is the better overall system.

## 6.6 Visualizations and research reporting — report delivered; plots pending

The guide-ready report, result tables, methodology/reproducibility appendix,
limitations/future work, demo explanation, and frontend integration guidance
are in `docs/report/`. Tables are present; dedicated plotted visualizations
have not been produced. Guide review and approval remain pending.

## Completion gates and deferred work

* **Guide approval:** pending.
* **Phase 6.4.11 mismatch disposition:** both known cases are source-traced
  and dispositioned as non-exact sentence segments; strict exact matching
  remains 45/47.
* **Held-out corpus policy and final `paper_test` evaluation:** pending and
  must be separately authorized; do not treat as complete.
* **Frontend/API:** no HTTP endpoint or frontend is implemented. Integration
  guidance is available for the teammate.
* **Journal/conference selection, submission, acceptance, and indexing:** not
  performed or claimed.

Do not run `paper_test`, rerun either saved retriever experiment, modify
frozen data/results/configuration, or tune on the same development results
and then describe them as independent validation without explicit approval.
