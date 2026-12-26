# RAG-Based Hallucination Detection for LLMs

## Current Project State

This repository contains the Phase 2 prototype dataset, the Phase 3–5 RAG
implementation, and Phase 6 FEVER evaluation tooling. The supported,
development-split end-to-end results and their limitations are documented in
the [final project report](docs/report/RAG_HALLUCINATION_DETECTION_FINAL_REPORT.md).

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

## Streamlit research demo

Install the frontend dependencies from the project root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-frontend.txt
```

Launch the local application:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The app uses the configured TF-IDF retriever and verification mode by default.
Embedding retrieval and Phase 4 NLI modes require the optional dependencies and
local model weights described in
[frontend integration instructions](docs/report/FRONTEND_INTEGRATION.md).

## Important
The system and datasets remain research prototypes. Results are limited to
the documented FEVER `paper_dev` evaluation and do not establish production
readiness or general hallucination-detection effectiveness.

## Research status

Saved TF-IDF and embedding end-to-end runs were compared on the same eligible
`paper_dev` population. Embedding retrieval improved complete evidence-set
hit rate, but classification accuracy and macro-F1 were lower than TF-IDF.
`paper_test` was not evaluated. The frozen retrieval corpus does include
recovered evidence associated with all source splits, which must be addressed
before an independent final held-out evaluation. No HTTP API is provided; the
local Streamlit interface and its limitations are documented in
[frontend integration instructions](docs/report/FRONTEND_INTEGRATION.md).
