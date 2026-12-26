# Project guide summary

## RAG-Based Hallucination Detection for LLMs

This project builds a research prototype that evaluates individual factual
claims against retrieved evidence. It can classify claims as **supported**,
**contradicted**, or **unverifiable**. Unverifiable means the available
evidence does not settle the claim; it does not mean false.

### What is implemented

* TF-IDF and sentence-embedding retrieval.
* Extractive answer generation by default, with optional FLAN-T5 generation.
* Heuristic claim extraction.
* A TF-IDF/logistic-regression baseline classifier.
* Semantic evidence filtering and pretrained NLI verification.
* Explicit conflict handling and evidence provenance.
* A combined verifier where Phase 4's evidence-based result is authoritative.
* A separate FEVER end-to-end evaluator that verifies retrieved passages,
  scores gold evidence only after prediction, and checkpoints embedding
  progress safely.

The repository currently offers a command-line app and direct Python
interface. **It does not contain a web API or frontend.** A proposed
frontend-facing response mapping is documented in
[Frontend integration readiness](FRONTEND_INTEGRATION.md).

### Development evaluation

Two saved `paper_dev` runs contain the same 9,923 eligible claims: 6,590
primary retrieval claims and 3,333 NEI verifier-only claims.

| Metric | TF-IDF | Embedding |
|---|---:|---:|
| Complete alternative evidence hit rate @5 (N=6,590) | 70.4401% | 75.7511% |
| Classification accuracy (N=9,923) | 50.2771% | 44.9965% |
| Macro-F1 | 0.4824 | 0.4051 |
| Supported recall | 33.3840% | 22.9857% |
| Contradicted recall | 84.7622% | 90.7604% |
| Unverifiable recall | 32.7933% | 21.3921% |

Embedding improved evidence retrieval but did **not** improve overall
classification. It had lower accuracy and macro-F1 and a stronger
contradiction prediction bias. This is a result on one development population,
not evidence of general performance.

### Research status

The end-to-end runs and saved-artifact comparison were validated. `paper_test`
was not evaluated. The frozen retrieval corpus does contain recovered
evidence associated with all source splits, including `paper_test`; an
independent held-out evaluation must explicitly address this. Phase 6.4.11
also has two unresolved strict passage-text mismatches.

The project has not demonstrated hallucination elimination or production
readiness. The saved metrics use the original corpus containing 3,080
paper_test-only identities and 540 identities shared with train and/or
paper_dev. A separate candidate excludes the test-only identities, but its
shared-evidence policy needs guide approval. The two Phase 6.4.11 text
mismatches now have source-traced, non-exact segmentation dispositions; the
strict full-text result remains 45/47. The historical TF-IDF model revision
and executed code revision are not recoverable. Guide approval, a held-out
evaluation protocol, frontend work, and publication decisions remain
pending. See the
[full report](RAG_HALLUCINATION_DETECTION_FINAL_REPORT.md).
