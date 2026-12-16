# Phase 4: Semantic Retrieval and Evidence-Grounded Verification

## Objectives and architecture

Phase 4 extends Phase 3 without replacing it. TF-IDF retrieval and the
TF-IDF + Logistic Regression `BaselineVerifier` remain available; embedding
retrieval and pretrained NLI are opt-in.

```text
Question -> TF-IDF or sentence embeddings -> top-K evidence
          -> existing generator -> claim extraction
          -> semantic relevance -> NLI over evidence/claim pairs
          -> supported / contradicted / unverifiable
```

Generation and verification are separate. Embedding similarity identifies
potentially relevant passages, not factual truth. NLI uses evidence as premise
and the generated claim as hypothesis.

## Components and models

- `embedding_retriever.py` validates and loads the existing knowledge-base
  CSV, embeds its documents once per instance, and ranks queries with cosine
  similarity. CPU is the default. Results with zero similarity or below the
  configured minimum relevance threshold are omitted. Embeddings are cached
  in memory only, so no stale persistent embedding cache is created.
- `semantic_verifier.py` returns the best evidence ID, text, similarity, and
  relevance status for a claim. This is a relevance signal only.
- `nli_verifier.py` evaluates each relevant evidence/claim pair and reads
  `id2label` from the loaded model config rather than assuming class order.
- `phase4_verifier.py` combines claim extraction, semantic relevance, and NLI,
  retaining evidence used for each verdict.
- `retrieval_comparison.py` measures retrieval latency at K = 1, 3, and 5 and
  calculates Precision@K, Recall@K, and MRR only when relevance annotations
  exist.

The embedding model is
[`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
a compact general-purpose sentence encoder appropriate for a CPU-capable
prototype. The NLI model is
[`cross-encoder/nli-deberta-v3-small`](https://huggingface.co/cross-encoder/nli-deberta-v3-small).
Its published [configuration](https://huggingface.co/cross-encoder/nli-deberta-v3-small/blob/main/config.json)
currently maps label IDs 0, 1, 2 to contradiction, entailment, and neutral.
Runtime code reads the loaded config's mapping.

## Verdict logic and thresholds

The semantic similarity threshold defaults to 0.35 and is used only to filter
evidence relevance. Entailment and contradiction thresholds default to 0.75.
These are initial, configurable operating thresholds; they have not been
calibrated or tuned on the held-out test split. NLI probabilities are model
scores, not factual certainty. Neutral maps to unverifiable, never
contradicted.

NLI evaluates every retrieved passage that meets the semantic threshold. A
supported verdict requires at least one entailment score over threshold and
no threshold-level contradiction. Contradicted requires the reverse. If both
signals cross their thresholds across documents, the result is unverifiable
with `evidence_conflict: true` and both passages are retained. If neither
threshold is reached, the result is unverifiable. Headline per-class scores
are maxima across passages; inspect `nli_evidence_scores` for each passage's
probability distribution.

## Claim extraction

The existing `extract_claims` interface remains. It strips common headings and
answer prefaces, handles bullets, splits sentences and semicolons, and splits
some clear coordinated independent clauses while preserving wording. This is
a deterministic heuristic, not a guarantee of atomic claims. Abbreviations,
complex grammar, and implicit claims remain limitations.

## Dependencies and model downloads

From the project root:

```powershell
pip install -r requirements-phase4.txt
```

Phase 4 requirements include Phase 3 dependencies and add
`sentence-transformers`, `transformers`, `torch`, and `numpy`. Models download
on first use into `.cache/huggingface`, which is ignored by Git. Budget
additional disk space for package/runtime files and several hundred MB of
model weights. Both models default to CPU and do not require a GPU. Model
weights are not bundled with this repository.

## Commands

The existing Phase 3 behavior remains the default:

```powershell
python src/rag/run_rag.py
```

Embedding retrieval only:

```powershell
python src/rag/run_rag.py --retrieval-method embedding --verification-mode none
```

Embedding retrieval plus semantic relevance and NLI:

```powershell
python src/rag/run_rag.py --retrieval-method embedding --verification-mode nli
```

Embedding retrieval with the original classifier:

```powershell
python src/rag/run_rag.py --retrieval-method embedding --verification-mode baseline
```

Create/reuse the relevance template and run retrieval comparisons:

```powershell
python -m src.rag.retrieval_comparison
```

## Relevance annotations and retrieval comparison

The existing benchmark has question/context/claim labels but no mapping from
queries to relevant knowledge-base document IDs. Therefore, ranking metrics
are undefined until such annotations are made. The comparison creates
`results/phase4/retrieval_comparison/annotation_template.csv` with blank
relevance fields. Annotators should judge each query against the existing
knowledge base, use only its existing `document_id` values, and document their
rationale. A second annotator should review judgments and disagreements should
be resolved before scoring. Do not use held-out test labels to tune thresholds.

## Validation status

- **Unit tests:** 24 passed with `python -m unittest discover -s tests -v`.
  Embedding and NLI model behavior is mocked in unit tests.
- **Phase 3 CLI compatibility:** passed for “Who created Python?” using the
  existing TF-IDF retriever, extractive generator, and baseline classifier.
- **TF-IDF latency:** measured over 35 existing benchmark questions: mean
  0.627 ms at K=1, 0.675 ms at K=3, and 0.611 ms at K=5 in the latest saved
  run. These measurements vary between runs and are not a general performance
  claim.
- **Ranking metrics:** not calculated because no query-document relevance
  judgments exist.
- **Real model integration:** not run. The active interpreter has no
  `sentence-transformers`, `transformers`, or `torch` installation and no model
  cache was present. Both Phase 4 CLI paths were invoked and produced the
  documented missing-dependency error. No pretrained scores are claimed.
- **Mocked Phase 4 pipeline:** passed, including supported, contradicted,
  neutral/unverifiable, missing evidence, multiple evidence, and conflicting
  evidence cases.

Outputs are in `results/phase4/retrieval_comparison/`: CSV/JSON comparison,
blank annotation template, and configuration snapshot. No generated answer or
real NLI score is fabricated.

## Limitations and next steps

The knowledge base contains 11 documents and the benchmark contains 35
records and 44 claims. The dataset is a controlled prototype, not a
publication-ready benchmark. NLI can fail on negation, dates, domain-specific
claims, and multi-hop evidence. The conservative conflict rule does not assess
source authority or time. Extractive answers may combine snippets, and claim
splitting is heuristic. A later phase may add human-reviewed relevance labels,
validation-set threshold calibration, source-aware evidence handling, and a
larger controlled evaluation. Phase 5 is not implemented.
