# RAG-Based Hallucination Detection for LLMs

## Current Project State

This folder contains the outputs from Phase 2 and the first baseline model.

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

## Important
The current dataset is a prototype development dataset and the current
model is a baseline. Neither should be treated as publication-ready
research evidence yet.

## Planned next phase
Phase 3 will build the baseline RAG pipeline:
document ingestion → chunking → embeddings → vector database →
retrieval → LLM generation.
