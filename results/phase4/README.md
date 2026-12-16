# Phase 4 experimental outputs

The retrieval comparison outputs are under `retrieval_comparison/`. The
annotation template includes benchmark queries but intentionally leaves
relevant-document labels blank. Precision@K, Recall@K, and MRR are undefined
until relevance judgments are supplied. Embedding latency and NLI scores are
not claimed because pretrained dependencies/models are unavailable in the
active interpreter.

The comparison currently records TF-IDF latency over 35 existing benchmark
questions and marks embedding retrieval as not run because
`sentence-transformers` is not installed in the active interpreter. The
configuration snapshot records the settings used. NLI unit-test outputs are
mock scenarios, not experimental results.

## Annotation procedure

For each query, review documents in `data/processed/knowledge_base.csv`. Add
only relevant existing `document_id` values in `relevant_document_ids`,
separated by commas, and explain the judgment in `annotation_notes`. Have a
second annotator review the labels, resolve disagreements, and freeze the
annotation set before scoring. Do not use test-set judgments to tune retrieval
thresholds.
