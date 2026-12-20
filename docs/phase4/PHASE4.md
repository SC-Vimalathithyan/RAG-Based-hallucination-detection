# Phase 4: Semantic Retrieval and Evidence-Grounded Verification

## 1. Objectives and architecture

Phase 4 extends Phase 3 without replacing its existing functionality.

The original TF-IDF retriever and TF-IDF + Logistic Regression
`BaselineVerifier` remain available. Phase 4 adds embedding-based retrieval,
semantic evidence relevance filtering, and pretrained Natural Language
Inference (NLI) verification.

The architecture is:

```text
User Question
     |
     v
TF-IDF or Embedding Retrieval
     |
     v
Top-K Retrieved Documents
     |
     v
Existing Answer Generator
     |
     v
Generated Answer
     |
     v
Claim Extraction
     |
     v
Semantic Relevance Filtering
     |
     v
Sentence-Level Evidence Extraction
     |
     v
NLI Evidence Verification
     |
     v
supported / contradicted / unverifiable
```

Generation and verification are separate stages.

Embedding similarity identifies potentially relevant evidence. It does
not establish factual truth. NLI evaluates whether an evidence sentence
supports or contradicts a generated claim.

An `unverifiable` verdict means that the available evidence does not
provide sufficient support for either conclusion. It does not mean that
the claim is necessarily false.

## 2. Components and models

### 2.1 Embedding retriever

`src/rag/embedding_retriever.py`

- Loads and validates the existing knowledge-base CSV.
- Uses a sentence-transformer model to encode knowledge-base documents.
- Encodes documents once per retriever instance.
- Ranks retrieved documents using cosine similarity.
- Uses CPU by default.
- Keeps embeddings in memory rather than creating a persistent embedding
  cache.

The embedding model is
[`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).

### 2.2 Semantic verifier

`src/rag/semantic_verifier.py`

- Computes semantic similarity between claims and evidence.
- Returns evidence IDs, text, similarity scores, and relevance status.
- Uses the configured similarity threshold to filter potentially
  relevant evidence.
- Treats similarity as a relevance signal, not a truth score.

### 2.3 NLI verifier

`src/rag/nli_verifier.py`

Uses the pretrained model
[`cross-encoder/nli-deberta-v3-small`](https://huggingface.co/cross-encoder/nli-deberta-v3-small).

The verifier:

- Loads the tokenizer and sequence-classification model.
- Reads the model's `id2label` mapping instead of assuming class order.
- Evaluates evidence as the premise and the generated claim as the
  hypothesis.
- Calculates entailment, contradiction, and neutral scores.
- Applies configurable confidence thresholds.
- Preserves per-evidence scores for inspection.

The model labels used during the Colab integration test were:

- 0: contradiction
- 1: entailment
- 2: neutral

### 2.4 Phase 4 verifier

`src/rag/phase4_verifier.py`

Combines semantic relevance filtering and NLI verification.

The implementation first identifies relevant retrieved documents.
It then splits those documents into individual sentences and evaluates
the relevant sentence-level evidence against each claim.

Sentence-level verification was introduced after controlled experiments
showed that the NLI model could return a neutral prediction for a
multi-sentence passage even when an individual sentence directly
supported the claim.

Using the individual evidence sentence improved the behavior on the
tested examples.

The verifier also preserves the original source-document ID and
sentence-level ID so that evidence can be traced back to its source.

### 2.5 Retrieval comparison

`src/rag/retrieval_comparison.py`

Supports comparison of TF-IDF and embedding retrieval.

It measures retrieval latency at different values of K and calculates
Precision@K, Recall@K, and MRR only when valid query-document relevance
annotations are available.

The existing benchmark does not contain query-to-document relevance
judgments. Therefore, ranking metrics must not be reported as measured
results until those annotations are created and reviewed.

## 3. Configuration

Configuration is stored in:

`configs/phase4_config.json`

The current configuration is:

| Parameter | Value |
|---|---|
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |
| NLI model | cross-encoder/nli-deberta-v3-small |
| Default retrieval method | tfidf |
| Top K | 3 |
| Semantic similarity threshold | 0.35 |
| Entailment threshold | 0.75 |
| Contradiction threshold | 0.75 |
| Maximum evidence length | 384 |
| Device | CPU |
| Aggregation strategy | threshold_conflict |

These are initial configurable operating thresholds. They have not
been calibrated against a sufficiently large, independently annotated
held-out dataset.

NLI scores are model outputs, not calibrated probabilities of factual
truth.

## 4. Verdict logic and evidence aggregation

The verifier evaluates each relevant evidence sentence.

### Supported

At least one evidence sentence reaches the configured entailment
threshold, and no evidence sentence reaches the contradiction
threshold.

### Contradicted

At least one evidence sentence reaches the configured contradiction
threshold, and no evidence sentence reaches the entailment threshold.

### Unverifiable

The claim remains unverifiable when:

- No evidence is available.
- No evidence passes the semantic relevance threshold.
- Neither NLI threshold is reached.
- Both entailment and contradiction thresholds are reached across
  different evidence passages.

When both support and contradiction signals cross their thresholds,
the verifier marks:

`evidence_conflict: true`

This avoids forcing a supported or contradicted verdict when the
retrieved evidence conflicts.

Neutral predictions are not treated as contradictions.

The claim-level fields `max_entailment_score`, `max_contradiction_score`,
and `max_neutral_score` are independent maxima across evaluated evidence.
Each maximum can come from a different passage, so these three values are
not one probability distribution and must not be summed or interpreted as
one. The per-evidence `probabilities` mapping in `nli_evidence_scores`
contains the entailment, contradiction, and neutral distribution for that
individual evidence sentence. Those probabilities sum to one, subject to
floating-point rounding.

When no evidence sentence is scored, the existing fallback is 0.0 for the
entailment and contradiction maxima and 1.0 for the neutral maximum. This is
a no-evidence sentinel, not a measured NLI distribution.

## 5. Sentence-level evidence and provenance

The Phase 4 verifier preserves evidence provenance.

The sentence-level evidence records include:

- `document_id`: sentence-level evidence identifier.
- `source_document_id`: original knowledge-base document identifier.
- `sentence_index`: sentence position within the source document.
- `text`: extracted evidence sentence.

The verification output also retains the evidence used, individual
NLI scores, verification reason, and conflict status.

Sentence splitting currently uses punctuation-based heuristics.
Abbreviations, decimal numbers, and context-dependent pronouns may
cause incorrect segmentation or loss of context.

This is a known limitation and an area for future improvement.

## 6. Dependencies and model downloads

Install Phase 4 dependencies from the project root:

```bash
pip install -r requirements-phase4.txt
```

Phase 4 builds on Phase 3 dependencies and adds:

- sentence-transformers
- transformers
- torch
- numpy

The models are downloaded when first loaded. Model weights are not
bundled with the repository.

The configured device is CPU. A GPU is not required for the tested
prototype.

## 7. Commands

Run the existing Phase 3 pipeline:

```bash
python src/rag/run_rag.py
```

Use embedding retrieval without verification:

```bash
python src/rag/run_rag.py --retrieval-method embedding --verification-mode none
```

Use embedding retrieval with NLI verification:

```bash
python src/rag/run_rag.py --retrieval-method embedding --verification-mode nli
```

Use embedding retrieval with the original baseline classifier:

```bash
python src/rag/run_rag.py --retrieval-method embedding --verification-mode baseline
```

Run retrieval comparison:

```bash
python -m src.rag.retrieval_comparison
```

## 8. Experimental validation

Phase 4 was integrated and tested in Google Colab using the actual
pretrained embedding and NLI models.

### 8.1 Model loading

Successfully loaded:

- `sentence-transformers/all-MiniLM-L6-v2`
- `cross-encoder/nli-deberta-v3-small`

The embedding model generated vectors with 384 dimensions.

A controlled embedding sanity check produced:

- Similarity between related Python-creator statements: approximately
  0.933.
- Similarity between a Python-creator statement and an unrelated
  astronomy statement: approximately -0.046.

These values demonstrate embedding behavior on the tested examples.
They do not establish retrieval accuracy.

### 8.2 NLI sanity checks

Three controlled evidence-and-claim examples were evaluated using
the actual pretrained NLI model.

| Evidence and claim relationship | Observed prediction |
|---|---|
| Evidence supports the claim | Entailment |
| Evidence contradicts the claim | Contradiction |
| Evidence is unrelated or does not establish the claim | Neutral |

All three controlled examples produced their expected predictions.

The model also correctly identified a direct contradiction in a
separate test involving the capital of India.

These tests validate selected model behaviors, not general
classification performance.

### 8.3 End-to-end pipeline test

The complete pipeline was tested with:

- Retrieval method: embedding
- Verification mode: NLI
- Question: "Who created Python?"

The pipeline extracted three claims and returned:

| Metric | Result |
|---|---:|
| Total claims | 3 |
| Supported | 3 |
| Contradicted | 0 |
| Unverifiable | 0 |
| Potentially unsupported | 0 |

The supported claims retained their corresponding source-document
and sentence-level evidence identifiers.

This is a controlled end-to-end example, not a general accuracy
measurement.

### 8.4 Evidence conflict test

A claim about the capital of India was evaluated against two
conflicting evidence sentences:

- "The capital of India is New Delhi."
- "The capital of India is Mumbai."

The verifier returned:

- Verdict: `unverifiable`
- `evidence_conflict`: `true`
- Both supporting and contradicting evidence scores were retained.

This confirms that the configured conflict aggregation behavior
works on the controlled example.

### 8.5 No-evidence test

A claim was evaluated with an empty retrieved-context list.

The verifier returned:

- Verdict: `unverifiable`
- Evidence list: empty
- Reason: no evidence sentence met the configured semantic
  relevance threshold.

No NLI verdict was forced in the absence of evidence.

### 8.6 Automated tests

The complete test suite was executed in Colab:

```bash
python -m pytest tests/ -v
```

Result:

**26 tests passed.**

The tests cover the existing baseline and Phase 3 functionality,
embedding retrieval, semantic verification, NLI verification,
Phase 4 pipeline integration, and retrieval comparison.

Unit-test success demonstrates that the tested software behavior
works as expected. It does not establish factual accuracy or
generalization to unseen domains.

## 9. Dataset and retrieval annotation limitations

The current controlled benchmark contains:

- 35 benchmark records.
- 44 claim-level samples.
- 11 knowledge-base documents.
- 9 domains.

It is a development prototype, not a publication-ready benchmark.

The benchmark does not yet provide independently reviewed
query-to-document relevance annotations. Consequently, retrieval
ranking metrics such as Precision@K, Recall@K, and MRR cannot yet
be reported as validated results.

The existing annotation-template workflow should be used to create
and review relevance judgments before calculating those metrics.

### Retrieval relevance annotation procedure

The retrieval comparison generates:

`results/phase4/retrieval_comparison/annotation_template.csv`

Annotators should:

1. Evaluate each query against the existing knowledge base.
2. Use only existing knowledge-base document IDs.
3. Record relevant document IDs and a short rationale.
4. Have a second annotator independently review the judgments.
5. Resolve disagreements before calculating retrieval metrics.

Do not invent relevance labels or use held-out test labels to tune
retrieval thresholds.

## 10. Limitations

The current Phase 4 implementation has several limitations:

1. The knowledge base and benchmark are small.
2. Controlled examples do not establish general hallucination-detection
   effectiveness.
3. NLI thresholds have not been calibrated on a sufficiently large
   held-out dataset.
4. NLI model scores are not calibrated factual probabilities.
5. Semantic similarity indicates relevance, not truth.
6. Sentence splitting may lose context from pronouns or neighboring
   sentences.
7. The verifier does not assess source authority, reliability, or
   publication date.
8. Complex claims requiring multiple evidence passages may remain
   difficult to verify.
9. Retrieval ranking metrics remain unavailable without relevance
   annotations.

## 11. Next steps

Phase 5 will investigate combining the existing baseline classifier
with the evidence-grounded verification pipeline.

The existing Phase 3 and Phase 4 implementations will be preserved.
The combined approach must expose disagreement and uncertainty rather
than allowing a classifier score to override contradictory evidence
without justification.

Phase 6 will focus on systematic experimental evaluation, including
appropriate metrics, controlled comparisons, and evaluation on
independent test data.

No claim of general performance improvement is made at this stage.
