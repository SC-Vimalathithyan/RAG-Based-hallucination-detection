# RAG-Based Hallucination Detection for LLMs

## Current Project State

This folder contains the Phase 2 prototype dataset and baseline detector, plus
the incremental Phase 3 and Phase 4 RAG prototypes.

### Phase 2 — Dataset & Evaluation Benchmark
- Controlled RAG hallucination benchmark
- Claim-level labels: supported, contradicted, unverifiable
- Train/validation/test splits
- Initial knowledge base

### Baseline Model
- TF-IDF + Logistic Regression
- Trained only on the prototype claim-level dataset
- Inputs: claim + evidence
- Outputs: supported / contradicted / unverifiable

## Phase 3 and Phase 4

Phase 3 provides the TF-IDF retrieval and extractive-answer baseline. Phase 4
adds optional sentence-embedding retrieval and NLI-based claim verification
while keeping the original TF-IDF and classifier paths available. See
[Phase 3 documentation](docs/phase3/PHASE3.md) and
[Phase 4 documentation](docs/phase4/PHASE4.md).

Install Phase 4 dependencies with `pip install -r requirements-phase4.txt`.
The models download on first use and support CPU execution. The default CLI
remains the Phase 3 flow:

```powershell
python src/rag/run_rag.py
```

Run embedding retrieval or NLI verification explicitly:

```powershell
python src/rag/run_rag.py --retrieval-method embedding --verification-mode none
python src/rag/run_rag.py --retrieval-method embedding --verification-mode nli
```

## Important
The current dataset is a prototype development dataset and the current
model is a baseline. Neither should be treated as publication-ready
research evidence yet.

## Research status

The project currently contains the controlled Phase 2 dataset and Phase 3/4
prototype pipelines. It is not a production-ready hallucination detector or
publication-ready benchmark.
