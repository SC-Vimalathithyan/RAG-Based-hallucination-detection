# Phase 5.1: Decision Logic and Architecture Design

## 1. Phase 5 overview

Phase 5.1 defines a design for presenting the existing Phase 3 baseline classifier beside the Phase 4 evidence-grounded verifier. This document describes the decision policy and output for that combined flow. Phase 5.3 now connects the Phase 5.2 combined verifier to the main RAG pipeline.

The system operates on claims extracted from a generated answer and retrieved contexts. The Phase 4 verdict is authoritative for the combined result. The baseline runs independently and provides a second prediction for comparison, with its class probabilities retained for analysis.

## 2. Motivation for combining baseline and evidence-based verification

Phase 3 provides a trained TF-IDF and Logistic Regression classifier that consumes a claim and evidence text. It produces one of `supported`, `contradicted`, or `unverifiable`, plus class probabilities. Phase 4 uses semantic relevance filtering and pretrained NLI over sentence-level evidence. Keeping both outputs makes it possible to inspect agreement and disagreement while retaining an evidence-grounded final decision.

The baseline is useful as a comparison signal. Its prediction must not change the Phase 4 verdict. This policy avoids treating a small-data classifier prediction as a substitute for evidence-level reasoning.

## 3. Existing components reused from Phase 3 and Phase 4

The design reuses the following existing components without changing their behavior:

- `extract_claims` in `src/rag/claim_extractor.py` applies deterministic sentence and clause heuristics to generated text. It does not guarantee atomic factual claims.
- `BaselineVerifier` in `src/rag/verifier.py` loads the existing serialized classifier and predicts a label and per-class probabilities for a claim and evidence string.
- The pipeline in `src/rag/pipeline.py` offers `none`, `baseline`, `nli`, and `combined` verification modes. Combined mode delegates to `CombinedVerifier` and uses its final verdicts for the summary.
- `SemanticVerifier` in `src/rag/semantic_verifier.py` scores claim-to-evidence similarity and marks items relevant against the configured threshold. Its score represents relevance only.
- `Phase4Verifier` in `src/rag/phase4_verifier.py` filters retrieved documents, splits relevant documents into sentences, filters those sentences by relevance, and passes relevant sentences to NLI. It preserves evidence provenance and returns claim-level results.
- `NLIVerifier` in `src/rag/nli_verifier.py` maps the model labels explicitly, scores evidence-premise and claim-hypothesis pairs, and aggregates threshold-level support and contradiction with a conflict outcome.

The current Phase 4 defaults are configured in `configs/phase4_config.json`. They include a semantic similarity threshold of 0.35, entailment and contradiction thresholds of 0.75, a maximum evidence length of 384 tokens, CPU execution, and the `threshold_conflict` aggregation strategy. These are configurable prototype settings and are not presented as calibrated factual probabilities.

## 4. Proposed combined system architecture

```text
Generated Answer
        |
        v
Claim Extraction
        |
        +------------------------------+
        |                              |
        v                              v
Independent Baseline             Semantic Evidence
Verification                      Relevance Filtering
                                       |
                                       v
                                Sentence-level Evidence
                                Extraction
                                       |
                                       v
                                NLI Verification
                                       |
                                       v
                                Evidence Aggregation
        |                              |
        +--------------+---------------+
                       v
            Combined Claim-level Output
```

The logical workflow is Generated Answer → Claim Extraction → Independent Baseline Verification → Semantic Evidence Relevance Filtering → Sentence-level Evidence Extraction → NLI Verification → Evidence Aggregation → Combined Claim-level Output. The baseline branch is independent of the Phase 4 branch. It need not gate or feed evidence into the Phase 4 decision.

Both prediction paths are compared in the combined output. Only the Phase 4 evidence-based verdict determines the final claim verdict. The pipeline lazily creates and caches the baseline, Phase 4, and combined verifier instances for reuse across calls to `run` on the same pipeline instance.

## 5. Claim-level verification workflow

For each extracted claim:

1. Preserve the claim text and assign a stable claim identifier within the answer.
2. Run the baseline classifier independently using the configured baseline evidence input. The current Phase 3 pipeline supports `top_1` evidence or concatenated `combined` evidence. The combined design should record which evidence input was used.
3. Run Phase 4 against retrieved contexts. Score document relevance, retain relevant documents, split them into traceable sentences, score sentence relevance, then submit relevant sentences to NLI.
4. Aggregate per-sentence NLI results using the Phase 4 threshold-and-conflict policy.
5. Retain the baseline prediction and probabilities, record whether its prediction differs from the Phase 4 verdict, and set the final verdict equal to the Phase 4 verdict.

No claims means no claim-level outputs. Missing or unusable evidence follows Phase 4's unverifiable behavior. Errors that prevent either branch from running should be surfaced as errors and must not be silently converted into a verdict. A combined implementation should distinguish a branch execution error from a valid `unverifiable` prediction.

## 6. Baseline classifier responsibility

The baseline runs independently for each claim and its selected evidence text. Its prediction, maximum class confidence, and class probability mapping are retained. The baseline prediction is used for comparison and diagnostic analysis only. A disagreement flag records whether the baseline prediction differs from the Phase 4 verdict.

The baseline must never override, vote on, or otherwise alter the Phase 4 verdict. The current baseline's confidence is the maximum of its output probabilities. It is not a calibrated confidence in factual truth.

## 7. Semantic verifier responsibility

The semantic verifier ranks evidence by embedding similarity and marks evidence as `relevant` when the score meets its configured threshold. Phase 4 performs this check first at document level and again at sentence level. Evidence below the sentence-level threshold is excluded from the NLI input.

Semantic similarity indicates evidence relevance, not factual truth. A high similarity score alone cannot support or contradict a claim and cannot set the final verdict.

## 8. NLI verifier responsibility

NLI evaluates each selected evidence sentence as the premise and the claim as the hypothesis. Its canonical outcomes are entailment, contradiction, and neutral. An NLI entailment signal supports a claim. An NLI contradiction signal contradicts a claim. Neutral, or a lack of sufficient usable evidence, produces an unverifiable result under the Phase 4 policy.

NLI model scores are outputs of the model and are not calibrated probabilities that a claim is factually true. The configured entailment and contradiction thresholds determine whether an individual sentence crosses a decision threshold.

## 9. Evidence aggregation and conflict handling

The existing `threshold_conflict` behavior is retained. If at least one evaluated sentence reaches the entailment threshold and no sentence reaches the contradiction threshold, the Phase 4 verdict is `supported`. If at least one reaches the contradiction threshold and none reaches the entailment threshold, the verdict is `contradicted`.

If neither threshold is reached, the result is `unverifiable`. Neutral is not interpreted as contradiction. If high-confidence support and contradiction both cross their configured thresholds across evidence passages, the result is `unverifiable` and `evidence_conflict` is `true`. The implementation retains the strongest supporting and contradictory items as evidence used for this conflict case, as well as per-evidence scores.

If there is no retrieved evidence, no usable text, or no sentence passes semantic relevance filtering, the result is `unverifiable` with no forced NLI conclusion. The baseline output does not take part in evidence aggregation.

## 10. Final verdict decision rules

The combined decision policy is:

- The Phase 4 evidence-based verdict determines the final verdict.
- The baseline classifier runs independently.
- Baseline predictions and per-class probabilities are retained.
- Baseline disagreement with the Phase 4 verdict is recorded.
- The baseline must never override the Phase 4 verdict.
- Semantic similarity indicates evidence relevance, not factual truth.
- NLI entailment supports a claim.
- NLI contradiction contradicts a claim.
- NLI neutral or insufficient evidence produces `unverifiable`.
- Conflicting high-confidence support and contradiction produce `unverifiable` with `evidence_conflict: true`.

No model voting, weighted confidence formula, or baseline-based tie-breaker is part of this design.

## 11. Proposed combined output schema

The following is a proposed claim-level schema, not an implemented response format. Names are intended to make the source and role of each result explicit.

```json
{
  "claim_id": "claim_001",
  "claim_text": "Example claim text.",
  "baseline": {
    "prediction": "supported",
    "confidence": 0.81,
    "probabilities": {
      "supported": 0.81,
      "contradicted": 0.08,
      "unverifiable": 0.11
    },
    "evidence_mode": "top_1"
  },
  "phase4": {
    "verdict": "unverifiable",
    "semantic_similarity": 0.72,
    "semantic_evidence_scores": [],
    "sentence_semantic_evidence_scores": [],
    "max_entailment_score": 0.78,
    "max_contradiction_score": 0.82,
    "max_neutral_score": 0.12,
    "evidence_used": [],
    "nli_evidence_scores": [],
    "verification_reason": "Conflicting retrieved evidence crossed thresholds.",
    "evidence_conflict": true
  },
  "baseline_disagrees": true,
  "final_verdict": "unverifiable"
}
```

`phase4` fields preserve the existing Phase 4 evidence details, including source-document and sentence identifiers where available. The `max_*_score` fields are separate maxima across evidence sentences. Each maximum can come from a different sentence, so the three values do not form a probability distribution and need not sum to one. The original per-evidence `entailment_score`, `contradiction_score`, and `neutral_score` fields and the `probabilities` mapping remain in `nli_evidence_scores`. Each per-evidence probability mapping corresponds to one NLI pair and sums to one, subject to floating-point rounding. The example values are illustrative only.

When no sentence is scored, the existing no-evidence fallback is 0.0 for the entailment and contradiction maxima and 1.0 for the neutral maximum. These fallback values are not an observed NLI probability distribution.

## 12. Error handling and edge cases

- Empty answers produce no extracted claims under the current extractor.
- Claims must be non-empty strings for both verifiers.
- Empty retrieved contexts, blank document text, and no relevant sentence result in Phase 4 `unverifiable` outcomes.
- The baseline requires a loadable serialized model exposing the expected classifier classes and `predict_proba`. Load and input errors should remain visible as operational errors.
- The NLI verifier validates its label mapping and thresholds. Model-loading failures and invalid label mappings are errors, not verification verdicts.
- Punctuation-based sentence splitting can separate content incorrectly. Evidence provenance should be retained wherever the split succeeds.
- If one branch errors, the other branch's output may still be useful diagnostically, but the implementation must state the branch error. It must not mark a missing baseline prediction as disagreement, or imply the combined operation completed successfully.
- If the baseline class set differs from the expected verdict labels, comparison should be reported as unavailable or invalid rather than coerced into a Phase 4 class.

## 13. Design limitations

- The current benchmark contains only 44 claim-level examples.
- Baseline evaluation results are based on a very small test set.
- This phase does not train or fine-tune any model.
- Large-scale evaluation is reserved for Phase 6.
- The combined architecture does not guarantee factual correctness in every domain.
- The configured semantic and NLI thresholds have not been calibrated on a sufficiently large, independently annotated held-out dataset.
- The claim extractor and sentence splitter are heuristic and may mishandle compound claims, abbreviations, decimals, or context-dependent statements.
- The system does not assess source authority, reliability, or recency. Multiple evidence passages may be needed to resolve complex claims.
- Similarity and NLI outputs can be wrong, and the current prototype knowledge base is small.

## 14. Relationship with Phase 5.2, 5.3, 5.4 and Phase 6

Phase 5.2 implemented the `CombinedVerifier` class. Phase 5.3 integrates that class into the main pipeline and adds the `combined` CLI verification mode. The existing configuration default remains `baseline`. Combined mode preserves the Phase 4 verdict as authoritative and reports baseline prediction disagreement for analysis.

Phase 5.4 testing and validation has been successfully completed, so Phase 5 is complete. The validation results are documented in `docs/phase5/PHASE5_VALIDATION.md`. The combined architecture does not train or fine-tune models.

Phase 6 is reserved for large-scale and systematic evaluation, including evaluation on independent data and appropriate comparisons. The current small benchmark and prototype tests are not sufficient to establish general performance or improvements from combining the outputs.
