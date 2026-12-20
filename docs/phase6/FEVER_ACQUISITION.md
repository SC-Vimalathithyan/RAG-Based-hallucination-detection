# FEVER Dataset Acquisition and Initial Restructuring

## Acquisition summary

The official FEVER 2018 files were acquired on 2026-12-20 from the [FEVER dataset page](https://fever.ai/dataset/fever.html). Original filenames and source splits are preserved under `data/raw/fever/`. Three normalized claim JSONL files and the separately reconstructed evidence corpus are under `data/processed/fever/`. The existing project prototype data was not changed.

The download host advertised the following content lengths. The acquisition script independently checked received lengths, parsed every JSONL record, verified the archive CRCs, and recorded SHA-256 hashes in `data/processed/fever/acquisition_report.json`.

| Original file | Source split | Records | Unique IDs | Duplicate IDs | Missing claims | Missing/invalid labels | Label distribution (supported / contradicted / unverifiable) | Records with concrete page/sentence evidence references | Size (bytes) | SHA-256 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| `train.jsonl` | `train` | 145,449 | 145,449 | 0 | 0 | 0 | 80,035 / 29,775 / 35,639 | 109,810 | 33,024,303 | `eba7e8f87076753f8494718b9a857827af7bf73e76c9e4b75420207d26e588b6` |
| `paper_dev.jsonl` | `paper_dev` | 9,999 | 9,999 | 0 | 0 | 0 | 3,333 / 3,333 / 3,333 | 6,666 | 2,168,767 | `41158707810008747946bf23471e82df53e77a513524b9e3ec1c2e674ef5ef8c` |
| `paper_test.jsonl` | `paper_test` | 9,999 | 9,999 | 0 | 0 | 0 | 3,333 / 3,333 / 3,333 | 6,666 | 2,181,168 | `fb7b0280a0adc2302bbb29bfb7af37274fa585de3171bcf908f180642d11d88e` |

All three files had zero malformed JSONL lines. The source-ID overlaps were zero for train/paper_dev, train/paper_test, and paper_dev/paper_test. The paper_test file acquired from its official URL contains labels and evidence references; the separate blind test format described on the FEVER site is not this file.

## Sources and original files

- Training: `https://fever.ai/download/fever/train.jsonl`
- Paper development: `https://fever.ai/download/fever/paper_dev.jsonl`
- Paper test: `https://fever.ai/download/fever/paper_test.jsonl`
- Wikipedia pages archive: `https://fever.ai/download/fever/wiki-pages.zip`
- Dataset description and schema: `https://fever.ai/dataset/fever.html`

## Wikipedia evidence corpus

Before download, HTTP metadata reported `wiki-pages.zip` at 1,713,485,474 bytes (about 1.60 GiB). The F: drive had 108,230,762,496 bytes available at the disk-space check. The archive was acquired to `data/raw/fever/wiki-pages.zip`; SHA-256 is `4b06d95da6adf7fe02d2796176c670dacccb21348da89cba4c50676ab99665f2`. ZIP CRC verification passed. The archive has 224 members and reports 7,615,259,879 uncompressed bytes. It has **not** been extracted. Its advertised download plus uncompressed size fit the available disk budget, but extraction is deferred so disk use can be reviewed before expanding the corpus.

FEVER evidence annotations reference Wikipedia page IDs and sentence IDs. The archive was not extracted. Its 109 Wikipedia JSONL members were streamed through `zipfile`; only pages and sentence text matching source references were written to the processed evidence corpus. The existing normalized claim files remain unchanged: their `evidence_text` remains `null` with status `unavailable_not_reconstructed`. Reconstructed text is linked through `evidence_links.jsonl`. No evidence text was fabricated.

## Normalized representation

One JSONL file is written for each original split under `data/processed/fever/`, retaining the official split names. The common fields are:

| Field | FEVER representation |
|---|---|
| `example_id` | `FEVER:` followed by the original record ID. |
| `source_dataset` | `FEVER`. |
| `source_record_id` | Original `id`, preserving its JSON value. |
| `domain` | `general`, reflecting FEVER's general-domain Wikipedia claim verification purpose. |
| `claim` | Original claim text. |
| `evidence_text` | Remains `null` in the unchanged normalized claim records; reconstructed sentence text is in the linked evidence files. |
| `label` | Mapped project label. |
| `evidence_id` | `null`; no single evidence ID represents the source's alternative evidence sets. |
| `split` | Original `train`, `paper_dev`, or `paper_test` value. |

Four additional fields preserve source semantics and provenance: `source_label` retains the original label; `source_verifiable` retains the FEVER `verifiable` field; `evidence_sets` copies the complete nested source evidence structure, including all alternative sets and every annotation ID, evidence ID, page reference, and sentence ID; and `evidence_text_status` records the state of the claim-level field. Reconstructed text is stored separately and does not replace or collapse the original alternatives.

The mappings applied to these records are:

- `SUPPORTS` → `supported`
- `REFUTES` → `contradicted`
- `NOT ENOUGH INFO` → `unverifiable`

Every record in the three acquired files had one of these source labels. Label semantics and source records were retained, and no split was reassigned.

## Validation

Run the acquisition/restructuring and read-only validation commands from the repository root:

```powershell
python scripts/acquire_fever.py
python scripts/reconstruct_fever_evidence.py
python scripts/validate_fever.py
```

The acquisition script streams files, retries failed downloads, resumes/range-downloads the Wikipedia archive, refuses to overwrite existing valid raw files, and accepts a download only after length and format checks. The reconstruction script reads normalized FEVER evidence sets, streams the archive members, and writes only referenced pages, sentences, and source-to-evidence links. The read-only validation command checks raw file sizes and hashes, JSONL parsing, unique and non-overlapping IDs, label mapping, source IDs, claims, split names, evidence-reference preservation, recovered-link consistency, and absence of fabricated sentence text.

Observed validation: all 165,447 records parsed; every normalized label mapped to the expected three-class set; all IDs were unique within each split and disjoint across the three splits; every source claim and nested evidence reference matched its normalized record; recovered links matched the sentence corpus; no unsupported evidence text was added; all raw-file hash checks passed; and the Wikipedia archive size/hash check passed. The archive remains unextracted.

## Archive structure and extraction approach

The ZIP contains 224 members. The page corpus is split across `wiki-pages/wiki-001.jsonl` through `wiki-pages/wiki-109.jsonl`; these JSONL members use ZIP compression method 8 (Deflate). The archive also contains directory and `__MACOSX` metadata entries. Each page record exposes an `id`, page-level `text`, and a `lines` string. The `id` is the FEVER Wikipedia page identifier and serves as the page title; there is no separate title field in these records. `lines` contains tab-separated sentence IDs and sentence text. The reconstruction reads each JSONL member directly from the ZIP and writes only requested page metadata and sentence pairs. It does not extract member files or unreferenced pages.

## Evidence reconstruction schema

The reconstruction created three separate JSONL artifacts:

- `evidence_pages.jsonl`: one record for each recovered referenced page, with `page_id`, `page_title`, and `source_archive_member`.
- `evidence_sentences.jsonl`: one record for each recovered unique `(page_id, sentence_id)` pair, with exact archive sentence text and source member.
- `evidence_links.jsonl`: one row per source evidence item, retaining `example_id`, `source_record_id`, split, evidence-set and item indices, the original `source_reference`, page and sentence IDs, recovered sentence text where present, source member, and `recovery_status`.

Alternative evidence sets and multi-page/multi-sentence sets remain separate in the link file. No single alternative is selected. `empty_source_reference` means the FEVER annotation has null page/sentence IDs (as for unverifiable claims); it is not counted as a missing page. `page_not_found` means the source supplied a page/sentence reference but the page ID was absent from the archive. `sentence_id_not_found` is reserved for a page found in the archive whose requested sentence ID is absent.

## Reconstruction results

The scan read all 109 page JSONL members. It found 14,533 unique referenced page IDs and 40,930 unique `(page_id, sentence_id)` pairs. It recovered 14,363 pages and 40,574 sentence pairs. Thus page recovery was 98.83% and pair recovery was 99.13%. There were 170 missing page IDs and 356 unique missing sentence-reference pairs; all 356 pairs belonged to missing pages. No sentence ID was missing from a page that was otherwise recovered. There are 65 distinct numeric sentence IDs across pages, so sentence references are counted by page/sentence pair, not by the numeric ID alone.

| Split | Unique pages referenced / recovered / missing | Page recovery | Unique page/sentence pairs referenced / recovered / missing | Pair recovery | Claims all annotated references recovered | Partial | No references recovered | Empty evidence annotation claims |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 12,549 / 12,408 / 141 | 98.88% | 34,796 / 34,510 / 286 | 99.18% | 108,771 | 364 | 675 | 35,639 |
| `paper_dev` | 1,460 / 1,447 / 13 | 99.11% | 3,493 / 3,467 / 26 | 99.26% | 6,591 | 25 | 50 | 3,333 |
| `paper_test` | 1,499 / 1,480 / 19 | 98.73% | 3,666 / 3,620 / 46 | 98.75% | 6,602 | 11 | 53 | 3,333 |

Across all splits, 292,447 annotated reference occurrences had valid page/sentence IDs; 290,316 were recovered and 2,131 point to missing pages. The link file also preserves 56,550 null/null source-reference items. These appear in 42,305 claims with empty evidence annotations and are not counted as missing data. Of claims with at least one concrete annotation, 121,964 had every reference in every evidence set recovered, 400 were partially recovered, and 778 had no annotated sentence recovered. “All recovered” is deliberately strict across all alternatives; it does not mean that every alternative evidence set is required to verify a claim.

The reconstruction report at `data/processed/fever/evidence_reconstruction_report.json` contains exact counts and rates. The archive has zero duplicate records for referenced page IDs.

## Licensing and attribution

The [official FEVER license notice](https://fever.ai/download/fever/license.html) states that annotations incorporate Wikipedia material, which is subject to the applicable Wikipedia article-page terms; where Wikipedia terms are unavailable, the notice identifies the Creative Commons Attribution-ShareAlike 3.0 license. Use and redistribution must follow the applicable source terms. Cite the FEVER paper: Thorne et al., “FEVER: a Large-scale Dataset for Fact Extraction and VERification,” NAACL-HLT 2018. Preserve source provenance and attribution when distributing derived records.

## Known limitations and pending work

- 170 referenced page IDs and 356 unique page/sentence pairs were not recovered because their referenced pages were absent from the acquired archive. The link file records these cases as `page_not_found`; no text was inferred.
- The page-level archive record has no distinct title field, so `page_title` uses the archive's page `id`.
- The archive remains unextracted. Reconstruction is limited to sentence references present in the acquired FEVER splits.
- The normalized claim records retain `evidence_text: null`; consumers requiring evidence text should join `evidence_links.jsonl` or `evidence_sentences.jsonl` by page/sentence IDs.
- FEVER label meanings are mapped only because the source labels describe support, refutation, and insufficient information for a claim. Dataset-specific evaluation should retain the original labels and identifiers.
- The FEVER train split is intended for model training in its source task. This project's evaluation plan must keep its source split intact and define any permitted use before evaluation; this acquisition does not train or fine-tune a model.
- No SciFact, VitaminC, or HaluEval data was acquired.
