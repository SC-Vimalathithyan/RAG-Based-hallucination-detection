# Short presentation and demo explanation

## One-minute project explanation

“This project is a research prototype for checking factual claims against
retrieved evidence. It retrieves passages from a knowledge base, verifies
claims using semantic relevance and natural-language inference, and reports
supported, contradicted, or unverifiable outcomes with evidence provenance.
Unverifiable means the evidence is insufficient, not that the claim is false.
The live command-line application has a TF-IDF/logistic-regression baseline,
optional embedding retrieval, and optional NLI verification. A separate FEVER
experiment tested claim retrieval followed by verification on a controlled
development split.”

## Results to present

“On 6,590 retrieval-eligible FEVER `paper_dev` claims, embedding retrieval
increased complete-alternative hit rate at K=5 from 70.44% to 75.75%. On the
full 9,923-claim classification population, embedding decreased accuracy
from 50.28% to 45.00% and macro-F1 from 0.482 to 0.405. Thus improved evidence
retrieval did not translate into better overall classification for this
experiment. Both runs show high contradiction recall and weaker supported
and unverifiable recall. These results do not show generalization or
production readiness.”

## Suggested demo sequence

1. Show the CLI command and `configs/rag_config.json` defaults.
2. Ask a small, evidence-covered question from the project knowledge base.
3. Show retrieved document IDs, text, and retrieval scores.
4. Show extracted claims and one combined verdict with its evidence and
   conflict/explanation fields.
5. Explain that the interface is CLI/Python only; a frontend/API is not yet
   implemented.
6. Show the saved `paper_dev` comparison table and explain the separate
   retrieval and classification denominators.
7. State that `paper_test` was not evaluated and identify the
   test-linked-corpus caveat before making any held-out claim.

## Safe wording

Say “the system produced these measured results on this eligible FEVER
`paper_dev` population.” Do not say that the system eliminates hallucinations,
is production-ready, outperforms all alternatives, has been accepted or
published, or is Scopus/WoS indexed.

For a longer report, see
[RAG_HALLUCINATION_DETECTION_FINAL_REPORT.md](RAG_HALLUCINATION_DETECTION_FINAL_REPORT.md).
