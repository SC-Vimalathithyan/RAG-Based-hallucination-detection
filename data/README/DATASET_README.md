# RAG Hallucination Detection — Initial Prototype Dataset

This folder contains an initial controlled benchmark for the final-year project
"RAG-Based Hallucination Detection for Large Language Models Using Evidence-Grounded Claim Verification".

## Files
- `rag_hallucination_benchmark.jsonl` — master record-level dataset
- `train.jsonl` — 70% record-level split
- `validation.jsonl` — 15% record-level split
- `test.jsonl` — 15% record-level split
- `claim_level_dataset.csv` — one row per claim, useful for ML experiments
- `knowledge_base.csv` — initial evidence documents for the RAG prototype

## Labels
- `supported`: evidence supports the claim
- `contradicted`: evidence conflicts with the claim
- `unverifiable`: the supplied evidence does not establish the claim

## Important research note
This is a controlled prototype dataset created for pipeline development.
It is NOT yet a publication-ready gold-standard benchmark. Before using it
for final reported research results, the factual evidence and every label
should be independently validated, expanded, and preferably human-annotated.
