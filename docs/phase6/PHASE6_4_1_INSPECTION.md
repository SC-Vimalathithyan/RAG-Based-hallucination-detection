# Phase 6.4.1: FEVER Dataset and Evaluation Readiness Inspection

**Inspection date:** 2026-12-21
**Scope:** Read-only inspection of checked-in/locally available FEVER data, existing quality and reconstruction reports, retrieval/verifier interfaces, and tests. No model was loaded or trained.

## Files inspected and availability

Available: raw `train.jsonl`, `paper_dev.jsonl`, `paper_test.jsonl`, `wiki-pages.zip`; processed split JSONL files, `evidence_pages.jsonl`, `evidence_sentences.jsonl`, `evidence_links.jsonl`, `evidence_reconstruction_report.json`, `quality_report.json`; Phase 6 acquisition, quality, protocol, and design docs; `src/rag/{retriever,embedding_retriever,verifier,semantic_verifier,nli_verifier,phase4_verifier,combined_verifier,pipeline}.py`; retrieval and verifier tests; `configs/rag_config.json` and `configs/phase4_config.json`.

The wiki archive remains unextracted. No inspection script or exclusion manifest was created. The acquisition and quality report counts below were read from their existing local JSON files; they were not regenerated.

## Actual FEVER structures

Processed claim records expose `id`/`example_id` and `source_record_id`, `claim`, mapped `label`, original `source_label`, `source_verifiable`, `split`, `evidence_sets`, `evidence_text` (null), and `evidence_text_status`. The split is also identified by the containing file (`train`, `paper_dev`, `paper_test`). Original `evidence_sets` preserve nested alternative sets and items; items contain source annotation/page/sentence reference fields. Do not treat `evidence_text: null` as the recovery signal.

`evidence_links.jsonl` maps each item with `example_id`, `source_record_id`, `split`, `evidence_set_index`, `evidence_item_index`, `source_reference`, `page_id`, `sentence_id`, `text`, `source_member`, and `recovery_status`. `evidence_pages.jsonl` has `page_id`, `page_title`, `source_archive_member`. `evidence_sentences.jsonl` has page/sentence identity, text, and archive provenance. Archive `lines` stores tab-separated sentence ID and text; page `id` is the title. Statuses include `recovered`, `empty_source_reference`, and `page_not_found`; the audit also defines invalid and missing-sentence statuses. Each evidence link is checked against its original nested set/item position and recovered text/provenance.

## Duplicate inventory

All three processed split files were read. Claim normalization was exactly NFKC, casefold, whitespace collapse/trim, with punctuation preserved. There are **three cross-split normalized duplicate groups affecting six records**, confirming the Phase 6.3 count:

| Group | Claim | Split / source record ID / original label | Policy relevance |
|---|---|---|---|
| D1 | Floyd Mayweather Jr. is a professional boxer. | train / 57807 / SUPPORTS; paper_test / 36399 / SUPPORTS | Test copy duplicates train; exclude held-out copy from primary evaluation. |
| D2 | Saturn is a planet in the Solar System. | train / 142165 / SUPPORTS; paper_dev / 198218 / SUPPORTS | Dev copy duplicates train; exclude held-out copy from primary evaluation. |
| D3 | Warren Beatty co-wrote Reds. | train / 216752 / SUPPORTS; paper_test / 154383 / SUPPORTS | Test copy duplicates train; exclude held-out copy from primary evaluation. |

The actual record IDs correspond to `FEVER:<id>` example IDs. No group spans dev and test directly. This identifies claim text contamination only; the separately reported cross-split shared pages/sentences do not establish duplicate claims and are not exclusion grounds.

## Evidence recovery and completeness

Existing reports agree: 165,447 claims, 14,363 pages, 40,574 recovered sentence pairs, 348,997 links; 290,316 links recovered, 56,550 legitimately empty references, and 2,131 references to missing pages. There are 170 missing page IDs and 356 unique missing page/sentence pairs. No missing sentence ID on an otherwise recovered page was reported. Structural audit errors: zero; expected link rows: 348,997, missing: zero.

| Split | Claims | Empty annotations | Concrete: all refs recovered | Partial | None recovered | At least one complete alternative set |
|---|---:|---:|---:|---:|---:|---:|
| train | 145,449 | 35,639 | 108,771 | 364 | 675 | 108,888 |
| paper_dev | 9,999 | 3,333 | 6,591 | 25 | 50 | 6,597 |
| paper_test | 9,999 | 3,333 | 6,602 | 11 | 53 | 6,605 |

By label, the reports give counts of empty annotations as 35,639 / 3,333 / 3,333 for train/dev/test; these are the `unverifiable` class counts. Concrete evidence label-wise: train supported 80,035, contradicted 29,775; dev and test each 3,333 supported and 3,333 contradicted. The reports do **not** provide all-recovered/partial/none counts cross-tabulated by label. Do not infer those values without inspecting records.

The quality report's “all recovered” is claim-level all concrete references recovered, while “at least one complete alternative set” can be larger: train 108,888 vs 108,771, dev 6,597 vs 6,591, test 6,605 vs 6,602. Thus some claims have one complete alternative and another incomplete one. Phase 6.4's stricter policy (exclude if any alternative is incomplete) requires per-set analysis; the aggregate “at least one complete set” field alone is insufficient.

Alternative sets are retained in source claim records and link rows preserve their set/item indices. The existing summary reports do not give counts of claims with one versus multiple alternatives, nor set-level complete/partial/unrecovered counts. These are not reported as verified here. Set-level malformed structures were absent in the quality audit; no mixed empty/concrete sets were found. Legitimate all-empty annotations are distinct from failed recovery.

## Retriever interfaces and corpus adapter

Both production retrievers read CSV requiring `document_id`, `domain`, and `text`; drop rows with missing text; and return dictionaries with `document_id`, `domain`, `text`, and `retrieval_score`. Both sort descending by score and use stable input row order for ties. TF-IDF uses scikit-learn `TfidfVectorizer(stop_words="english")` and cosine similarity, omitting scores `<=0`. Embedding retrieval defaults to `sentence-transformers/all-MiniLM-L6-v2`, CPU, normalized embeddings/cosine dot product, and `minimum_relevance=0.35`; it omits nonpositive and below-threshold results. It does not pad to K. Existing tests exercise CSV rows and IDs; embedding tests inject a fake model, so no model download was performed in this inspection.

The recovered corpus JSONL schemas are page records (`page_id`, title, source member), sentence records (page/sentence IDs, text, source member), and link records (claim/set/item, reference, recovery state, text/provenance). A nonproduction adapter can write one CSV row per sentence with `document_id` as a collision-safe encoding of `(page_id, sentence_id)`, `domain="general"`, and `text`; retain a sidecar mapping to page ID/title, sentence ID, source member, and source-link occurrences. This preserves stable provenance without changing retrievers. CSV export must escape text normally. Compare retriever results under their declared preprocessing/thresholds; TF-IDF and embeddings are not score-comparable. TF-IDF stop-word filtering and embedding minimum-relevance filtering can yield different candidate counts, so record actual returned count and use ranks, not raw cross-model score comparisons.

## Verifier interfaces

| Component | Input | Output / adapter need |
|---|---|---|
| Baseline (`BaselineVerifier.verify`) | claim string, evidence string | prediction, confidence, probabilities. Internally serializes `claim + " [EVIDENCE] " + evidence`. Adapter must deterministically join the selected set's passage text and preserve set membership externally. Existing adapter loads a pickle; evaluation should use a separate FEVER-trained artifact. |
| Phase 4 (`Phase4Verifier.verify_answer`) | answer string, list of `{document_id,text}`, optional explicit claims | list of claim results including verdict, semantic/NLI scores, evidence IDs/text, conflict. Supply claim explicitly and a single alternative set as contexts; its internal semantic document/sentence filtering and NLI aggregation remain in effect. |
| Phase 5 (`CombinedVerifier.verify_answer`) | answer, contexts, explicit claims, `baseline_evidence_mode` (`top_1`/`combined`) | baseline comparison/prediction/probabilities/disagreement plus Phase 4 result; `final_verdict` equals Phase 4 verdict. Adapter must serialize gold set for baseline consistently and run one set at a time. |
| Pipeline (`BaselineRAG.run`) | query, mode and retrieval settings | retrieves, generates, extracts claims, then invokes selected verifier. Not suitable as Track A's direct gold-evidence interface without generation; Track B can reuse retriever components through an evaluation adapter. |

No adapters were implemented. Gold-set passage boundaries and alternative IDs must be kept in evaluation records even where a verifier accepts only concatenated text. Phase 4's sentence splitting is punctuation-based and may change supplied passage segmentation; this is existing behavior to record.

## Dependencies and Phase 6.4.2 recommendations

1. Compute and review set-level completeness by label/split from original annotations and link positions; produce no exclusions until the approved manifest stage.
2. Add counts for claims with one/multiple alternatives and complete/partial/unrecovered sets; distinguish empty `NOT ENOUGH INFO` from recovery failures.
3. Implement a read-only corpus/evidence adapter with stable encoded sentence IDs and provenance sidecar; validate it against link records.
4. Freeze CSV encoding, retriever thresholds, K, and score/rank logging in configuration; do not compare raw TF-IDF and embedding scores.
5. Create split/duplicate and exclusion manifests under the approved protocol, preserving originals.
6. Define Track A adapters for each alternative set and the same strict-majority aggregation; train the distinct FEVER baseline only in the authorized later phase.

No apparent schema blocker prevents adapter construction. Set-level completeness counts, adapter validation, the actual evaluation manifests, FEVER baseline training, and all evaluation implementation remain pending. Existing retriever interfaces can consume sentence rows through CSV adapters without production changes.

## Repository safety and validation

Initial Git status was recorded before inspection. Existing staged additions and untracked Phase 6 files were preserved; no stage/index operations were performed. The inspection read source datasets and reports only. No dataset, model, configuration, production module, or evaluation behavior was changed. No checksums were recomputed in this document, so unchanged hashes are not claimed.
