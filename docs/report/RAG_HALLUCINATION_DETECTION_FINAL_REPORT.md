# RAG-Based Hallucination Detection for LLMs

## Final project report

**Project:** RAG-Based Hallucination Detection for Large Language Models Using Evidence-Grounded Claim Verification\
**Evaluation reported:** Phase 6.4.13, FEVER `paper_dev`\
**Status:** Implemented, tested, and evaluated on the documented development population. Final held-out evaluation, guide approval, frontend integration, and publication activity remain pending.

## Abstract

This project implements a claim-level retrieval-augmented generation (RAG)
prototype that retrieves evidence, extracts or accepts factual claims, and
classifies them as supported, contradicted, or unverifiable. The system
combines lexical TF-IDF retrieval, optional sentence-embedding retrieval,
semantic relevance filtering, a pretrained natural-language-inference (NLI)
model, and a TF-IDF/logistic-regression baseline. Phase 6.4.13 evaluates
retrieval followed by the existing verifier on the approved FEVER `paper_dev`
population. The verifier receives retrieved passages only; gold labels and
evidence alternatives are loaded after prediction for scoring.

Both saved runs contain the same 9,923 claims: 6,590 primary claims eligible
for retrieval and 3,333 NEI claims for verifier-only classification. On the
6,590 primary claims, embedding retrieval raises complete-alternative hit
rate at K=5 from 70.4401% to 75.7511% (+5.3111 percentage points). On all
9,923 claims, however, embedding retrieval lowers accuracy from 50.2771% to
44.9965% (-5.2807 points) and macro-F1 from 0.4824 to 0.4051 (-7.7376
points). Contradiction recall is high for both systems, while supported and
unverifiable recall are weak. Better retrieval therefore did not translate
into better overall classification in this experiment.

These are development-split results for one FEVER-based setup. They do not
show that hallucinations are eliminated, establish production readiness, or
validate general performance. `paper_test` was not evaluated. The corpus used
for these runs includes 3,080 evidence identities linked exclusively to
`paper_test` and 540 identities shared with train and/or `paper_dev`. A
separate corpus candidate excludes the test-exclusive identities, but the
shared-evidence policy remains subject to project-guide approval.

**Keywords:** retrieval-augmented generation, claim verification, hallucination
detection, natural-language inference, evidence retrieval, FEVER.

## 1. Introduction and problem statement

Language models can produce fluent answers containing factual claims that
are unsupported or contradicted by available sources. Retrieval can supply
useful context, but retrieving a passage does not itself establish that a
claim is true. This project investigates a more traceable workflow: retrieve
evidence, examine individual claims against that evidence, and retain the
passages and provenance associated with each verdict.

The project distinguishes:

* **Supported:** available evidence supports the claim.
* **Contradicted:** available evidence conflicts with the claim.
* **Unverifiable:** available evidence does not establish support or
  contradiction. This is not equivalent to false.

The research problem is whether a modular RAG system can retrieve potentially
relevant evidence and make a defensible claim-level decision without forcing
a verdict when evidence is missing or conflicting.

## 2. Motivation, objectives, and contributions

The implementation aims to make verification inspectable rather than
returning a single opaque answer-level score. It preserves claim text,
retrieved passages, source document identifiers, retrieval ranks and scores,
provenance, NLI scores, conflict indicators, and explanations.

Implemented contributions are:

1. A configurable prototype with lexical and embedding retrieval.
2. Heuristic claim extraction and an extractive default answer generator,
   with an optional FLAN-T5 generator.
3. A semantic relevance stage followed by NLI-based evidence verification.
4. An explicit support/contradiction conflict policy that returns
   unverifiable when both thresholds are crossed.
5. A combined verifier that retains a baseline classifier signal but keeps
   the Phase 4 evidence-based verdict authoritative.
6. A leakage-separated FEVER end-to-end evaluator, saved per-claim outputs,
   validated embedding checkpoint/resume support, and a reproducible paired
   comparison of saved TF-IDF and embedding runs.

The results establish observed behavior on the saved `paper_dev` population,
not universal effectiveness.

## 3. Related work and references

The repository's verified dataset reference is the FEVER work cited in its
acquisition documentation: Thorne et al., “FEVER: a Large-scale Dataset for
Fact Extraction and VERification,” NAACL-HLT 2018. The repository also links
the model cards for
[all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
and
[cross-encoder/nli-deberta-v3-small](https://huggingface.co/cross-encoder/nli-deberta-v3-small)
in [Phase 4 documentation](../phase4/PHASE4.md).

No broader scholarly bibliography for RAG, NLI, or hallucination evaluation
was found in the repository. No additional citations are invented here.
Before submission, the guide should add a vetted and consistently formatted
literature review.

## 4. Architecture and workflow

### 4.1 Interactive application workflow

The existing application follows:

```text
question
  -> TF-IDF or embedding retrieval
  -> retrieved contexts
  -> extractive or optional FLAN-T5 answer generation
  -> heuristic claim extraction
  -> optional baseline, NLI, or combined verification
  -> claim-level output with evidence and scores
```

The interactive CLI and direct Python function are implemented. There is no
HTTP/REST endpoint or frontend in this repository. The frontend integration
contract and the actual Python response schema are described separately in
[Frontend integration readiness](FRONTEND_INTEGRATION.md).

### 4.2 FEVER end-to-end evaluation workflow

Phase 6.4.13 is a distinct evaluation path. It uses each FEVER claim itself
as the retrieval query and passes only retrieved passages to the verifier.
It does not generate an answer or extract claims from an answer. Gold labels
and alternative evidence sets are kept in scoring records and are joined
after predictions are complete.

The runtime claim type contains only claim identity, text, and split.
Retrieved passages supplied to the verifier contain document IDs and passage
text. Retrieval scores and corpus provenance are retained for output/scoring,
not included in verifier input. Gold evidence is used to score retrieval hits;
it is never supplied to retrieval or verification in this track.

This must not be confused with the separate verifier-only experiment, where
gold-supplied evidence is intentional and the approved strict-majority
alternative-set policy remains in effect.

## 5. Dataset and eligibility

FEVER `paper_dev` contains 9,999 source claims. The approved Phase 6
schema-v1 eligibility manifests yield:

| Population stage | Claims |
|---|---:|
| Primary evidence-eligible before duplicate exclusion | 6,591 |
| Approved duplicate excluded from primary population | 1 |
| Primary retrieval population | 6,590 |
| NEI verifier-only population | 3,333 |
| Incomplete-evidence supported/refuted exclusions | 75 |
| Evaluated classification population | 9,923 |

The one duplicate excluded from the primary paper_dev set is
`FEVER:198218`. The incomplete-evidence exclusions and the duplicate
exclusion are separate categories in the approved manifests; counts are not
added as though the categories were necessarily disjoint.

The classification denominator is **9,923**. The retrieval denominator is
**6,590**. NEI's **3,333** claims are verifier-only, and retrieval is not
applicable to them. Evaluation labels are 3,289 supported, 3,301 contradicted,
and 3,333 unverifiable claims after eligibility filtering.

The retrieval corpus contains 40,574 sentence-level rows with sentence-level
`document_id` identity and separate page/sentence provenance. Its freeze
manifest reports the corpus, mapping, and provenance hashes. The corpus
reconstruction recovered 40,574 sentence pairs; the underlying FEVER
acquisition audit records missing page references, so coverage is not
complete for every source evidence annotation.

A separate 37,494-row candidate corpus at
`results/phase6/4_5_paper_test_isolated_v1/` excludes the 3,080
paper_test-only identities. It retains 540 shared identities only when a
recovered train or paper_dev link independently justifies inclusion, and
records their split memberships. It preserves all train and paper_dev gold
mapping records with resolvable evidence IDs. This candidate was not used for
the reported metrics; the checked-in retrieval configuration and original
corpus remain unchanged.

## 6. Retrieval methodology

The claim text is the retrieval query; top-K is 5 for both runs. Both
retrievers search the same frozen, sentence-granularity corpus.

* **TF-IDF:** lexical word-vector retrieval with English stop words. It
  returns positive-similarity corpus rows in descending cosine-similarity
  order.
* **Embedding:** `sentence-transformers/all-MiniLM-L6-v2`, CPU execution,
  cached normalized corpus embeddings, cosine similarity, and configured
  minimum relevance 0.35.

Retrieval hit scoring is performed after inference. For primary claims, a
retrieval hit at K means at least one valid complete alternative evidence set
is fully represented among the retrieved document IDs. Alternatives are not
pooled together, and not every alternative is required. Any-reference hit
rates are also reported separately. These FEVER annotation-based hit measures
are not generic precision/recall measures over independently annotated
relevance judgments.

## 7. Verification methodology and configuration

The existing Phase 4 semantic/NLI verifier is used without changing its
defaults. The configuration is:

| Setting | Configured value |
|---|---|
| Semantic embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| NLI model | `cross-encoder/nli-deberta-v3-small` |
| Semantic relevance threshold | 0.35 |
| Entailment threshold | 0.75 |
| Contradiction threshold | 0.75 |
| Maximum evidence length | 384 tokens |
| Device | CPU |
| Aggregation | `threshold_conflict` |

Relevant retrieved documents are sentence-split and semantically filtered.
NLI evaluates evidence as premise and claim as hypothesis. If at least one
evidence sentence crosses the entailment threshold and none crosses the
contradiction threshold, the result is supported; the inverse yields
contradicted. If both thresholds are crossed, the result is unverifiable and
`evidence_conflict` is recorded. No usable retrieved evidence also yields
unverifiable in the FEVER evaluator.

NLI scores are not calibrated truth probabilities. Claim-level maximum
entailment, contradiction, and neutral scores are independent maxima and may
come from different passages; they are not one probability distribution.
Per-passage score distributions are retained. The CombinedVerifier's
baseline classification is auxiliary and does not change Phase 4's final
verdict.

## 8. Experimental setup and reproducibility

Both saved runs use `paper_dev`, retrieval K=5, verifier K=5, the same
ordered eligible population, corpus, provenance, gold mapping, retrieval
configuration, and Phase 4 configuration. The summary hashes for these
shared inputs match across the two runs. Both summaries state
`paper_test_used: false`, and both mark gold as not used for retrieval or
verification.

The embedding checkpoint is complete for 9,923 claims. Its schema-v2
prediction digest, immutable cached model revisions, and hashes of the two
final output files were validated. The TF-IDF run has no checkpoint; its
summary and rows were parsed, checked against the manifest-derived ordered
population, and independently rescored.

The embedding checkpoint records immutable revisions:

* MiniLM: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
* NLI DeBERTa: `fa2804872c3b4bd748f38c0185cc85775361e735`

The TF-IDF summary records the same model names and Phase 4 configuration
hash but does **not** record an immutable NLI revision or code revision. Thus
the saved artifacts establish matching configured model identifiers and
configurations, but they do not independently prove that the exact same
immutable NLI weights or source-code revision were used in both historical
runs. The current cache and later embedding checkpoint cannot recover the
historical TF-IDF revision; both it and the exact executed source-code
revision are **NOT RECOVERABLE**. See the
[versioned TF-IDF provenance supplement](TFIDF_HISTORICAL_PROVENANCE_SUPPLEMENT_V1.json).
This qualifies the comparison.

This comparison is specifically **TF-IDF retrieval plus the configured
CombinedVerifier versus embedding retrieval plus the same configured
CombinedVerifier**. It is not a standalone classifier-only baseline versus
an NLI system comparison. The FEVER-trained Logistic Regression branch is
present as an auxiliary CombinedVerifier output; Phase 4 supplies the final
verdict.

The run summaries do not record per-run wall-clock runtime or detailed
model-loading logs. The completed prediction artifacts contain verifier
outputs, so no blocking model-loading failure prevented completion; exact
runtime and warning counts cannot be verified from saved artifacts.

To reproduce the saved-artifact comparison without running inference:

```powershell
.\.venv\Scripts\python.exe scripts\phase6\compare_fever_end_to_end_runs.py
```

This reads the existing summaries and per-claim files, revalidates the
embedding checkpoint against current local metadata and outputs, and writes
only to the new `results/phase6/4_13_comparison_v1/` directory. It refuses to
overwrite an existing comparison directory. Details and commands are in
[Methodology and reproducibility](METHODOLOGY_REPRODUCIBILITY.md).

## 9. Metrics and results

### 9.1 Retrieval results: primary claims only (N=6,590)

| K | TF-IDF any reference | Embedding any reference | Difference | TF-IDF complete alternative | Embedding complete alternative | Difference |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 52.9590% | 61.2747% | +8.3156 pp | 47.5114% | 55.5539% | +8.0425 pp |
| 3 | 70.0607% | 76.5554% | +6.4947 pp | 64.4310% | 70.8346% | +6.4036 pp |
| 5 | 75.8877% | 81.2747% | +5.3870 pp | 70.4401% | 75.7511% | +5.3111 pp |

At K=5, TF-IDF has 4,642 complete-alternative hits and 1,948 misses;
embedding has 4,992 hits and 1,598 misses. In paired results, both hit for
4,290 primary claims, embedding alone hits for 702, TF-IDF alone hits for
352, and both miss for 1,246.

### 9.2 Classification results: all eligible claims (N=9,923)

| Metric | TF-IDF | Embedding | Embedding − TF-IDF |
|---|---:|---:|---:|
| Accuracy | 50.2771% | 44.9965% | -5.2807 pp |
| Macro precision | 0.5529 | 0.5058 | -0.0470 |
| Macro recall | 0.5031 | 0.4505 | -0.0527 |
| Macro F1 | 0.4824 | 0.4051 | -0.0774 |
| Balanced accuracy | 50.3132% | 45.0461% | -5.2671 pp |
| Unverifiable predictions | 2,969 (29.9204%) | 2,573 (25.9297%) | -3.9907 pp |
| Verification coverage | 6,954 (70.0796%) | 7,350 (74.0703%) | +3.9907 pp |

### 9.3 Per-class results

| System | Class | Support | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| TF-IDF | supported | 3,289 | 0.7871 | 0.3338 | 0.4688 |
| TF-IDF | contradicted | 3,301 | 0.5033 | 0.8476 | 0.6316 |
| TF-IDF | unverifiable | 3,333 | 0.3681 | 0.3279 | 0.3469 |
| Embedding | supported | 3,289 | 0.7699 | 0.2299 | 0.3540 |
| Embedding | contradicted | 3,301 | 0.4705 | 0.9076 | 0.6197 |
| Embedding | unverifiable | 3,333 | 0.2771 | 0.2139 | 0.2414 |

### 9.4 Confusion matrices

Rows are gold labels; columns are predicted labels. Order is
`supported`, `contradicted`, `unverifiable`.

**TF-IDF**

| Gold \ Prediction | supported | contradicted | unverifiable |
|---|---:|---:|---:|
| supported | 1,098 | 753 | 1,438 |
| contradicted | 65 | 2,798 | 438 |
| unverifiable | 232 | 2,008 | 1,093 |

**Embedding**

| Gold \ Prediction | supported | contradicted | unverifiable |
|---|---:|---:|---:|
| supported | 756 | 937 | 1,596 |
| contradicted | 41 | 2,996 | 264 |
| unverifiable | 185 | 2,435 | 713 |

Further paired counts, machine-readable metrics, and a claim-level paired CSV
are in [the saved comparison outputs](../../results/phase6/4_13_comparison_v1/).

## 10. Error analysis

The two systems make different predictions on 2,497 claims. TF-IDF is correct
and embedding incorrect on 1,267 claims; embedding is correct and TF-IDF
incorrect on 743. The net difference is 524 fewer correct predictions for
embedding, matching the observed accuracy decrease. These paired counts are
descriptive; they do not establish the cause of an individual error.

The prediction distributions show a contradiction bias:

| System | Predicted supported | Predicted contradicted | Predicted unverifiable |
|---|---:|---:|---:|
| TF-IDF | 1,395 | 5,559 | 2,969 |
| Embedding | 982 | 6,368 | 2,573 |

False-positive prediction counts from the confusion matrices are:

| Wrong predicted class | TF-IDF | Embedding |
|---|---:|---:|
| False supported | 297 | 226 |
| False contradicted | 2,761 | 3,372 |
| False unverifiable | 1,876 | 1,860 |

Both systems have weak supported and unverifiable recall. Embedding's
contradicted recall is 90.7604%, but supported recall falls to 22.9857% and
unverifiable recall to 21.3921%. The classifier's tendency to issue a
contradiction verdict rather than abstain is especially visible for gold NEI:
2,008 TF-IDF and 2,435 embedding NEI records are predicted contradicted.

### 10.1 Representative saved examples

These are illustrative individual records selected from the saved outputs,
not a statistically representative sample.

**False support despite a complete retrieval hit — `FEVER:101212`.**\
Claim: “Aarhus is the ball of Aarhus municipality.” Gold: contradicted.
Both systems predict supported, and both score a complete alternative hit.
Retrieved Aarhus/Aarhus Municipality sentences describe the city and
municipality but do not visibly establish the “ball” relation. Both saved
verifier reasons report threshold-level entailment. This illustrates that a
complete evidence-set hit does not guarantee that the evidence is correctly
interpreted or sufficient for the actual claim.

**False contradiction for an NEI claim — `FEVER:100323`.**\
Claim: “Penélope Cruz has modeled in America's Next Top Model.” Gold:
unverifiable; retrieval metrics are not applicable. TF-IDF retrieves
passages stating that Cruz acted in films; embedding retrieves passages about
Tyra Banks creating the show and a different contestant. Both predict
contradicted. Those passages do not by themselves establish that Cruz never
modeled on the show. This is compatible with over-interpreting absence or
related mentions as contradiction.

**False unverifiable with a retrieval miss — `FEVER:100194`.**\
Claim: “The University of Illinois at Chicago is located in southern Chicago,
Illinois.” Gold: contradicted. Both systems miss every complete annotated
alternative at K=5 and predict unverifiable. Retrieved passages identify UIC
as being in Chicago and say the South Side is part of Chicago; they do not
directly resolve the claim's specific location. This is a case where
retrieved context is related but insufficient for the verifier's thresholds.

**Conflict changes a correct verdict — `FEVER:100083`.**\
Claim: “Kesha was baptized on March 1st, 1987.” Gold: supported. Both systems
retrieve a complete alternative; TF-IDF predicts supported, while embedding
predicts unverifiable with a conflict reason. The embedding top results
include the Kesha biography sentence giving the birth date and a passage
about Ann Richards. The saved per-passage NLI results should be consulted
before attributing the conflict to any particular passage; the example
demonstrates that conflict aggregation can increase abstention even when
gold evidence is present.

**Embedding-only complete hit with the same correct verdict —
`FEVER:100200`.**\
Claim: “Vietnam is a state.” Gold: supported. TF-IDF misses the complete
alternative; embedding hits it; both predict supported. The embedding
ranking includes a passage explicitly describing North Vietnam as a state.
This illustrates retrieval improvement without a classification change.

The exact records and top-two retrieved evidence snippets are also preserved
in the machine-readable comparison summary. Retrieval misses and verifier
errors are reported as separate diagnostics. A retrieval miss is not itself
a classification error, and NEI records do not enter retrieval metrics. The
reported counts must not be added as though they formed a complete
classification-error decomposition.

## 11. Discussion and interpretation

Embedding retrieval improves FEVER annotated-evidence discovery in this
comparison, including at the configured K=5. However, the verifier operates
on the retrieved passages and is sensitive to evidence specificity,
sentence-level relevance filtering, evidence context, and NLI behavior.
Retrieving a complete alternative is only an annotation-based indicator; it
does not guarantee that every passage is relevant, that the claim is
interpreted correctly, or that the NLI model will use the evidence
appropriately.

Embedding may also return semantically related but non-decisive passages.
More retrieved text can expose conflicting signals, and evidence truncation
or sentence splitting may remove context. With the current fixed thresholds,
the conflict policy and high contradiction recall can yield many
contradicted verdicts and low supported/unverifiable recall. These are
plausible mechanisms consistent with the observed outputs, not causal
findings established by this two-run comparison.

The two systems are not different end-to-end model architectures: retrieval
backend is the intended treatment, while the verifier and configs are
configured identically. The saved outputs do not record a TF-IDF-run
immutable NLI revision or source-code revision, so exact historical execution
identity remains partially unverified. No threshold tuning was performed
for this report, and no new inference was run.

## 12. Limitations and threats to validity

1. **Development split only.** `paper_dev` is used for this comparison and
   cannot establish independent held-out performance.
2. **Frozen corpus split composition.** The saved runs used a corpus with
   3,080 paper_test-only identities and 540 shared identities. No test claims
   were scored. A new candidate excludes test-only identities, but retains
   shared text based on non-test provenance; guide approval is needed before
   any held-out evaluation.
3. **FEVER evidence incompleteness.** Missing source pages/sentences and
   incomplete annotations can affect both corpus coverage and hit scoring.
4. **Annotation-based retrieval criterion.** A complete alternative hit is
   not an exhaustive relevance judgment, and a miss does not prove that no
   useful evidence was retrieved.
5. **No runtime record.** Per-run wall-clock runtime and detailed loading
   logs are absent from saved summaries.
6. **Model revision metadata asymmetry.** The embedding checkpoint pins
   model revisions; the TF-IDF summary does not independently pin its
   historical NLI revision or code revision. Those TF-IDF fields are marked
   NOT RECOVERABLE rather than inferred from the current cache or Git state.
7. **No source reliability assessment.** The verifier does not assess
   authority, recency, or credibility of the retrieved page.
8. **Heuristic application claim extraction.** Sentence and clause splitting
   can miss compound statements, pronoun dependencies, or non-factual text.
9. **Extractive default generation.** The default application returns
   retrieved text rather than synthesizing a concise answer. FLAN-T5 is
   optional and may introduce additional unsupported statements.
10. **No calibration or uncertainty intervals.** NLI outputs are not
    calibrated probabilities; no confidence calibration or uncertainty
    interval is reported.
11. **Single dataset and settings.** This report describes one FEVER
    development comparison and cannot generalize to other domains.

See [Limitations and future work](LIMITATIONS_FUTURE_WORK.md) for action items.

## 13. Conclusion and future work

The implementation demonstrates an auditable claim-level RAG pipeline and
produces distinct retrieval and classification measures. On this saved
`paper_dev` comparison, embedding retrieval finds complete annotated
evidence alternatives more often, but the final verifier/classifier achieves
lower accuracy and macro-F1 than TF-IDF retrieval. The evidence therefore
does not support describing embedding as the better overall system.

The system has not eliminated hallucinations and is not production-ready.
Before a held-out evaluation, the corpus's test-linked evidence provenance,
historical model identity, and reproducibility gaps must be addressed.
Future work includes independently reviewing examples and labels, auditing
corpus split leakage, measuring runtime, evaluating calibrated abstention,
adding source reliability and richer context handling, and conducting a
pre-registered held-out evaluation only after guide approval.

## 14. Project and approval status

* **Implemented:** core Phase 3–5 components and Phase 6.4.13 end-to-end
  evaluator/checkpointing.
* **Tested:** focused unit tests and the local deterministic regression
  suite as reported in the completion summary.
* **Experimentally evaluated:** saved TF-IDF and embedding `paper_dev` runs.
* **Documented:** this report, results, reproducibility, limitations, and
  frontend integration guidance.
* **Current quality checks:** full suite `330 passed`; `compileall` and
  `git diff --check` passed. Tests use synthetic transformer/retriever mocks
  and a lightweight local sklearn baseline test; no end-to-end retriever/NLI
  experiment or transformer model load was run for this report.
* **Pending:** guide review/approval of the shared-evidence corpus policy and
  Phase 6.4.11 non-exact segment dispositions; a defensible independent
  held-out evaluation protocol; final `paper_test` evaluation; frontend
  implementation/integration; journal or conference selection/submission.
* **Not claimed:** journal acceptance, indexing, publication, production
  readiness, or elimination of hallucinations.

## References

1. Thorne et al. “FEVER: a Large-scale Dataset for Fact Extraction and
   VERification.” NAACL-HLT 2018. Citation details as recorded in
   [FEVER acquisition documentation](../phase6/FEVER_ACQUISITION.md).
2. `sentence-transformers/all-MiniLM-L6-v2` model card, linked from
   [Phase 4 documentation](../phase4/PHASE4.md).
3. `cross-encoder/nli-deberta-v3-small` model card, linked from
   [Phase 4 documentation](../phase4/PHASE4.md).

## Companion deliverables

* [Concise guide summary](PROJECT_GUIDE_SUMMARY.md)
* [Methodology and reproducibility appendix](METHODOLOGY_REPRODUCIBILITY.md)
* [Results table and paired interpretation](END_TO_END_RESULTS.md)
* [Limitations and future work](LIMITATIONS_FUTURE_WORK.md)
* [Frontend integration readiness](FRONTEND_INTEGRATION.md)
* [Presentation/demo explanation](PRESENTATION_DEMO.md)
