# Backend and Streamlit frontend integration

## Current backend status

The repository contains a Python command-line interface and callable
`run_question` function in `src/rag/run_rag.py`, plus a local Streamlit app in
`app.py`. The Streamlit frontend calls the Python backend directly through
`frontend/services/backend.py`; it does not add FastAPI, Flask, an HTTP route,
authentication, sessions, or streaming. The JSON below is either the actual
Python result shape or an explicitly proposed HTTP adapter contract; it must
not be presented as an already available endpoint.

## User workflow

1. The user submits a non-empty question.
2. `BaselineRAG` retrieves contexts from the configured knowledge-base CSV
   using TF-IDF by default or embedding retrieval when selected.
3. The generator returns retrieved text verbatim by default. Optional
   `flan-t5` generation uses retrieved evidence in a prompt.
4. `extract_claims` splits the answer into sentence-like statements and
   selected clauses. It is heuristic and does not guarantee atomic claims.
5. Verification can be disabled, use the baseline classifier, use Phase 4
   semantic/NLI verification, or use the combined verifier.
6. Results include evidence IDs/text, semantic/NLI scores, verdict reasons,
   conflict state, and summary counts where available.

The live frontend verifies claims extracted from the backend's generated
answer. It does **not** classify the submitted question itself as
supported/contradicted/unverifiable.

The saved Phase 6.4.13 FEVER experiment is separate: it accepts the FEVER
claim directly, retrieves passages, and verifies them. It is not the live
question → answer-generation path.

## Existing defaults

From `configs/rag_config.json`:

| Setting | Default |
|---|---|
| Knowledge base | `data/processed/knowledge_base.csv` |
| Retrieval top K | 3 |
| Generator | `extractive` |
| Retrieval method | `tfidf` |
| Verification mode | `baseline` |
| Baseline evidence mode | `top_1` |

`configs/phase4_config.json` configures the optional embedding and NLI models,
semantic threshold 0.35, entailment/contradiction thresholds 0.75, maximum
evidence length 384, CPU, and `threshold_conflict` aggregation. Do not change
these defaults solely for frontend integration.

## Actual Python interface

The existing callable interface is:

```python
from src.rag.run_rag import (
    PHASE4_CONFIG_PATH,
    load_config,
    run_question,
)

app_config = load_config()
phase4_config = load_config(PHASE4_CONFIG_PATH)
result = run_question(
    "Who created Python?",
    app_config,
    retrieval_method="tfidf",
    verification_mode="combined",
    phase4_config=phase4_config,
)
```

`result` is a mapping with:

```text
question
retrieval_method
retrieved_contexts
generated_answer
answer
extracted_claims
claim_verification_results
overall_summary
verification_mode
```

Each retrieved context contains `document_id`, `domain`, `text`, and
`retrieval_score`. A combined claim result contains `claim_id`, `claim_text`,
`final_verdict`, `baseline_result`, `phase4_result`, `evidence`, and
`verification_reason`. The Phase 4 result retains semantic scores, NLI
per-evidence scores, evidence provenance, conflict state, and explanation.
Baseline-only and NLI-only results have their own distinct shapes; consumers
should discriminate by `verification_mode`.

### Proposed HTTP adapter contract (not implemented)

The frontend teammate may propose an HTTP endpoint such as
`POST /api/v1/questions`, subject to backend review. Example request:

```json
{
  "question": "Who created Python?",
  "retrieval_method": "tfidf",
  "verification_mode": "combined"
}
```

An adapter should serialize the actual `run_question` result rather than
inventing scores or flattening provenance:

```json
{
  "question": "Who created Python?",
  "retrieval_method": "tfidf",
  "generated_answer": "Python was created by Guido van Rossum.",
  "extracted_claims": ["Python was created by Guido van Rossum."],
  "retrieved_contexts": [
    {
      "document_id": "actual-id-from-result",
      "domain": "actual-domain-from-result",
      "text": "actual retrieved text",
      "retrieval_score": 0.0
    }
  ],
  "claim_verification_results": [
    {
      "claim_id": "claim_001",
      "claim_text": "Python was created by Guido van Rossum.",
      "final_verdict": "supported",
      "verification_reason": "Actual result explanation.",
      "evidence": {
        "document_id": "actual-source-id",
        "sentence_id": "actual-sentence-id",
        "text": "actual evidence text"
      },
      "baseline_result": {
        "prediction": "supported",
        "confidence": 0.0,
        "probabilities": {
          "supported": 0.0,
          "contradicted": 0.0,
          "unverifiable": 0.0
        },
        "disagreement": false
      },
      "phase4_result": {
        "verdict": "supported",
        "evidence_conflict": false,
        "verification_reason": "Actual result explanation.",
        "nli_evidence_scores": []
      }
    }
  ],
  "overall_summary": {
    "total_claims": 1,
    "supported": 1,
    "contradicted": 0,
    "unverifiable": 0,
    "potentially_unsupported": 0
  }
}
```

The zeros and text above are schema placeholders, not observed predictions.
The adapter must pass through the actual values and additional Phase 4
fields; it must not label arbitrary score values as calibrated confidence.

## Empty results and errors

* CLI rejects an empty question before calling the pipeline.
* Empty retrieval with the default extractive generator produces an empty
  answer and no extracted claims; consequently, there may be no individual
  verdict to display. The app should show “No relevant evidence was
  retrieved” and “No claims to analyze” rather than inventing a verdict.
* In the Phase 6.4.13 evaluator, empty usable retrieved evidence is explicitly
  classified as unverifiable; that FEVER behavior should not be assumed to
  change the live application response shape.
* Invalid retrieval/verification options and missing knowledge-base files are
  surfaced as exceptions.
* The CLI turns `ImportError` and model `RuntimeError` into a dependency/model
  loading message and exit code 2. Other exceptions may propagate.
* No HTTP error schema exists. A future adapter should map validation errors
  to 400-class responses and dependency/model operational failures to
  service errors, preserving diagnostic details only in logs.

## Startup and dependencies

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-phase3.txt
```

Optional Phase 4 model-backed modes require dependencies in
`requirements-phase4.txt`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-phase4.txt
```

The first model-backed run may need local model weights. Do not trigger model
downloads during frontend tests or CI without explicit environment setup.
The default Phase 3 baseline CLI is:

```powershell
.\.venv\Scripts\python.exe src\rag\run_rag.py
```

Explicit modes are selected with `--retrieval-method` and
`--verification-mode` (`none`, `baseline`, `nli`, or `combined`). The CLI is
interactive; it prompts for one question and prints results. The Streamlit app
is intended for local research demonstrations, not deployment. A web service,
request timeouts, rate limits, authentication, and deployment configuration
would require separate design and implementation.

## Streamlit application

Install the base project requirements and Streamlit from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-frontend.txt
```

Start the application:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The question page uses the existing `BaselineRAG` class and its `run` method.
`RagService` preserves the values from `configs/rag_config.json` and
`configs/phase4_config.json`; it lazily caches one pipeline per selected
retriever, and serializes calls to the shared pipeline. This avoids reloading
models on Streamlit reruns without changing retrieval, generation, extraction,
or verification logic.

TF-IDF, the configured generator, and the configured verification mode remain
the defaults. The default generator is extractive, so the interface identifies
the returned answer as retrieved text rather than LLM-generated text. Optional
embedding retrieval and NLI/combined verification use the configured Phase 4
models and may download model weights on first use. To install those optional
dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-phase4.txt
```

The app displays retrieval scores and source IDs, generated answer text,
extracted claims, mode-specific verdict details, per-passage NLI scores, and
conflict state when the backend returns them. Empty retrieval is displayed as
no retrieved evidence and no claims to analyze; the UI does not invent an
unverifiable verdict for a question that produced no claim.
Baseline classifier probabilities are displayed as model scores, not as
calibrated confidence estimates.

The evaluation page reads only the saved Phase 6.4.13 `paper_dev` evaluation
summaries and paired comparison report. It does not rerun inference or
recalculate metrics. It explicitly warns that these development results used
a corpus containing evidence associated with multiple source splits.

The home page separates live question prompts from saved FEVER claim examples.
The latter are labeled as historical TF-IDF `paper_dev` outputs, show gold and
predicted labels separately, and are not represented as predictions from the
live knowledge base.

There is no HTTP API. The following items remain out of scope for this local
frontend:

* HTTP API, authentication, or multi-user deployment support.
* Explicit timeouts, rate limits, or a production concurrency policy.
* A guarantee that heuristic claim extraction produces atomic factual claims.
