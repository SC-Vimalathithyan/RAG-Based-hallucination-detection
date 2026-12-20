"""Validate downloaded and normalized FEVER files without changing them."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from acquire_fever import LABELS, PROCESSED_DIR, RAW_DIR, SOURCES, file_metadata, iter_jsonl


REPORT_PATH = PROCESSED_DIR / "acquisition_report.json"


def validate() -> dict[str, Any]:
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    all_ids: dict[str, set[str]] = {}
    claim_lookup: dict[str, tuple[str, Any]] = {}
    result: dict[str, Any] = {"splits": {}, "raw_file_integrity": {}}
    for split, url in SOURCES.items():
        raw_path = RAW_DIR / f"{split}.jsonl"
        normalized_path = PROCESSED_DIR / f"{split}.jsonl"
        expected_meta = report["files"][split]
        actual_meta = file_metadata(raw_path, url)
        if actual_meta != expected_meta:
            raise ValueError(f"Raw file metadata/hash mismatch for {split}")
        result["raw_file_integrity"][split] = "passed"

        raw_iter = iter_jsonl(raw_path)
        normalized_iter = iter_jsonl(normalized_path)
        ids: set[str] = set()
        labels: Counter[str] = Counter()
        count = 0
        for raw_item, normalized_item in zip(raw_iter, normalized_iter):
            raw = raw_item[1]
            normalized = normalized_item[1]
            count += 1
            source_id = raw.get("id")
            if source_id is None:
                raise ValueError(f"Missing source ID in {split} record {count}")
            id_text = str(source_id)
            if id_text in ids:
                raise ValueError(f"Duplicate source ID {source_id!r} in {split}")
            ids.add(id_text)
            claim_lookup[normalized["example_id"]] = (split, source_id)
            expected_label = LABELS.get(raw.get("label"))
            if raw.get("label") not in LABELS:
                raise ValueError(f"Missing or invalid source label in {split}: {source_id}")
            if normalized.get("label") not in {
                "supported", "contradicted", "unverifiable"
            }:
                raise ValueError(f"Invalid normalized label in {split}: {source_id}")
            if normalized["label"] != expected_label:
                raise ValueError(f"Label mapping mismatch in {split}: {source_id}")
            if normalized.get("source_dataset") != "FEVER":
                raise ValueError(f"Source dataset was not preserved in {split}")
            if normalized.get("source_verifiable") != raw.get("verifiable"):
                raise ValueError(f"Source verifiable field changed in {split}")
            if normalized.get("source_record_id") != source_id:
                raise ValueError(f"Source ID changed in {split}: {source_id}")
            if normalized.get("example_id") != f"FEVER:{source_id}":
                raise ValueError(f"Normalized example ID changed in {split}: {source_id}")
            if normalized.get("split") != split:
                raise ValueError(f"Split was not preserved in {split}: {source_id}")
            if (
                not isinstance(normalized.get("claim"), str)
                or not normalized["claim"].strip()
                or normalized.get("claim") != raw.get("claim")
            ):
                raise ValueError(f"Claim changed in {split}: {source_id}")
            if normalized.get("evidence_sets") != raw.get("evidence"):
                raise ValueError(f"Evidence references changed in {split}: {source_id}")
            if normalized.get("evidence_text") is not None:
                raise ValueError(f"Unsupported evidence text was added in {split}")
            if normalized.get("evidence_text_status") != "unavailable_not_reconstructed":
                raise ValueError(f"Evidence status missing in {split}")
            labels[normalized["label"]] += 1
        if next(raw_iter, None) is not None or next(normalized_iter, None) is not None:
            raise ValueError(f"Record-count mismatch in {split}")
        all_ids[split] = ids
        if count != report["splits"][split]["records"]:
            raise ValueError(f"Record count differs from acquisition report: {split}")
        result["splits"][split] = {
            "records": count,
            "unique_id_count": len(ids),
            "duplicate_id_count": 0,
            "normalized_label_distribution": dict(labels),
            "source_id_split_label_evidence_checks": "passed",
        }

    result["overlapping_ids"] = {}
    names = list(all_ids)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            overlap = len(all_ids[left] & all_ids[right])
            result["overlapping_ids"][f"{left}:{right}"] = overlap
            if overlap:
                raise ValueError(f"Source IDs overlap across {left} and {right}")

    archive = RAW_DIR / "wiki-pages.zip"
    if archive.exists():
        meta = file_metadata(archive, report["files"]["wiki_pages"]["url"])
        if meta != report["files"]["wiki_pages"]:
            raise ValueError("Wikipedia archive size/hash mismatch")
        result["wikipedia_archive"] = {
            "size_sha256_check": "passed",
            "extracted": False,
        }

    reconstruction_report = json.loads(
        (PROCESSED_DIR / "evidence_reconstruction_report.json").read_text(
            encoding="utf-8"
        )
    )
    page_records = [
        record
        for _, record in iter_jsonl(PROCESSED_DIR / "evidence_pages.jsonl")
    ]
    page_lookup = {record["page_id"]: record for record in page_records}
    if len(page_lookup) != len(page_records):
        raise ValueError("Duplicate page ID in compact evidence page corpus")
    sentence_records = [
        record
        for _, record in iter_jsonl(PROCESSED_DIR / "evidence_sentences.jsonl")
    ]
    sentence_lookup = {
        (record["page_id"], record["sentence_id"]): record
        for record in sentence_records
    }
    if len(sentence_lookup) != len(sentence_records):
        raise ValueError("Duplicate page/sentence ID in evidence sentence corpus")
    link_count = 0
    status_counts: Counter[str] = Counter()
    for _, link in iter_jsonl(PROCESSED_DIR / "evidence_links.jsonl"):
        link_count += 1
        status = link["recovery_status"]
        status_counts[status] += 1
        if link["example_id"] not in claim_lookup:
            raise ValueError("Evidence link references an unknown FEVER example")
        if claim_lookup[link["example_id"]] != (link["split"], link["source_record_id"]):
            raise ValueError("Evidence link changed claim ID or source split")
        key = (link.get("page_id"), link.get("sentence_id"))
        if status == "recovered":
            sentence = sentence_lookup.get(key)
            if sentence is None or sentence["sentence_text"] != link.get(
                "recovered_sentence_text"
            ):
                raise ValueError("Recovered evidence link does not match sentence corpus")
            if key[0] not in page_lookup:
                raise ValueError("Recovered sentence has no recovered page record")
        elif link.get("recovered_sentence_text") is not None:
            raise ValueError("A missing or empty reference has fabricated sentence text")
        if status == "page_not_found" and key[0] in page_lookup:
            raise ValueError("Page-not-found link points to a recovered page")
        if status == "sentence_id_not_found" and key[0] not in page_lookup:
            raise ValueError("Sentence-not-found link points to a missing page")
    if link_count != reconstruction_report["evidence_link_records"]:
        raise ValueError("Evidence link count differs from reconstruction report")
    if len(page_lookup) != reconstruction_report["unique_referenced_page_ids_recovered"]:
        raise ValueError("Recovered page count differs from reconstruction report")
    if len(sentence_lookup) != reconstruction_report["unique_sentence_reference_pairs_recovered"]:
        raise ValueError("Recovered sentence count differs from reconstruction report")
    result["evidence_reconstruction"] = {
        "pages": len(page_lookup),
        "sentences": len(sentence_lookup),
        "links": link_count,
        "recovery_status_counts": dict(status_counts),
        "checks": "passed",
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


if __name__ == "__main__":
    validate()
