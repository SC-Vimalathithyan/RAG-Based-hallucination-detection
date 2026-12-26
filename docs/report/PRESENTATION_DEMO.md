# Streamlit frontend presentation and demo

## Launch

From the repository root in PowerShell, install the frontend requirements and
start Streamlit:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-frontend.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The app opens on the **Question & evidence** page. TF-IDF, the configured
generator, and the configured verification mode are selected by default.
Embedding retrieval and NLI/combined verification need the optional packages
from `requirements-phase4.txt` and may load model weights on first use. For a
short presentation, stay with the default TF-IDF/baseline settings unless
those local models have already been checked and warmed up.

## Eight-minute demonstration sequence

### 0:00-1:00 - Frame the research prototype

"This prototype retrieves passages from a small configured knowledge base,
forms an answer, extracts claim-like statements, and optionally verifies
those answer claims against the retrieved evidence. It is a research demo,
not a production hallucination detector."

Emphasize that the submitted question is **not** itself classified. The live
pipeline verifies claims extracted from its answer.

### 1:00-3:00 - Run one live question

Use the sample question **"Who created Python?"** or enter it manually.
Keep TF-IDF and the configured baseline verification mode selected. Show:

1. The submitted question.
2. Retrieved passages, document IDs, domains, and retrieval scores.
3. The answer, labeled **extractive**: by default, retrieved text is combined
   verbatim; it is not an LLM-generated answer.
4. The sentence-like claims extracted from that answer.
5. The backend's verdict, source evidence, and baseline class scores.

In the current local knowledge-base/model setup, a verified smoke run for
this prompt retrieved Python passages and the baseline labeled its extracted
claims supported. Treat that as the observed run, not a guaranteed result for
other model versions or data. The baseline's maximum class probability is a
model score and is not presented as calibrated confidence.

### 3:00-4:00 - Explain evidence and verdicts

Open a retrieved passage and point out its provenance. Explain that
`unverifiable` means the available evidence did not establish the claim; it
does not mean false. If using NLI or combined mode, explain that per-passage
probabilities are distinct from the independent maximum scores, and that
evidence conflict can produce an unverifiable verdict.

The live question path may not reliably demonstrate all three verdict
categories: with the default extractive generator, claims are drawn from
retrieved passages, and outcomes depend on the trained verifier. Do not alter
thresholds or invent a live output to force a category.

### 4:00-5:00 - Show saved FEVER examples

Point out the three cards labeled **Saved FEVER demonstration cases**:
`FEVER:100038` (supported), `FEVER:100280` (contradicted), and `FEVER:100428`
(unverifiable). These are historical TF-IDF `paper_dev`, K=5 records copied
from the saved per-claim output. They show gold labels and saved predictions
separately. They are **not** predictions from the live knowledge base and
must not be described as a live inference.

### 5:00-7:00 - Explain the saved evaluation dashboard

Navigate to **Evaluation dashboard**. Explain that it reads the frozen
Phase 6.4.13 `paper_dev` summaries only; it performs no inference and does
not recalculate the metrics. The classification population is 9,923 claims;
retrieval-hit scoring applies to 6,590 primary retrieval-evaluable claims,
while NEI verifier-only claims have retrieval marked not applicable.

At K=5, the saved complete-alternative retrieval hit rate is **70.44% for
TF-IDF** and **75.75% for embedding**. On the full classification population,
TF-IDF accuracy/macro-F1 are **50.28% / 0.482**, while embedding
accuracy/macro-F1 are **45.00% / 0.405**. Explain the result carefully:
embedding retrieval improved this retrieval measure, but classification
accuracy and macro-F1 were lower in these saved runs. These are development
results, not a held-out comparison.

Point to the per-class metrics and confusion matrices. The retrieval-hit
denominator differs from the classification denominator; do not compare
those rates as if they were measured on the same set of claims.

### 7:00-8:00 - State limitations

The historical `paper_dev` experiment used a frozen corpus containing
recovered evidence associated with multiple source splits. `paper_test` was
not evaluated. The saved results do not establish independent held-out
performance, generalization, or production readiness.

## Points not to overstate

* Do not say the system eliminates hallucinations or is production-ready.
* Do not call the default extractive answer LLM-generated.
* Do not describe the submitted question as directly verified; extracted
  answer claims are verified.
* Do not call baseline class scores calibrated confidence.
* Do not treat a retrieval hit as proof that the verifier interpreted the
  evidence correctly.
* Do not conflate an unverifiable claim with a contradicted claim.
* Do not present saved FEVER example cards as live application results.
* Do not claim any `paper_test` evaluation or independent held-out result.

For backend interfaces and environment requirements, see
[FRONTEND_INTEGRATION.md](FRONTEND_INTEGRATION.md).
