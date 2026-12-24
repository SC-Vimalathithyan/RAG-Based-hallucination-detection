"""Reconstruct FEVER evidence sentences by streaming only referenced pages."""

from __future__ import annotations

import json
import os
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
FEVER_DIR = ROOT / "data" / "processed" / "fever"
CLEAN_OUTPUT_DIR = ROOT / "data" / "processed" / "fever_clean_reconstruction"
ARCHIVE_PATH = ROOT / "data" / "raw" / "fever" / "wiki-pages.zip"
SPLITS = ("train", "paper_dev", "paper_test")


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON at {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            yield value


def evidence_items(claim: dict[str, Any]) -> list[dict[str, Any]]:
    """Return every item, retaining set and item indices, including nulls."""
    result: list[dict[str, Any]] = []
    sets = claim.get("evidence_sets")
    if not isinstance(sets, list):
        return result
    for set_index, evidence_set in enumerate(sets):
        if not isinstance(evidence_set, list):
            result.append(
                {
                    "evidence_set_index": set_index,
                    "evidence_item_index": None,
                    "source_reference": evidence_set,
                    "page_id": None,
                    "sentence_id": None,
                    "recovery_status": "invalid_source_reference",
                }
            )
            continue
        for item_index, item in enumerate(evidence_set):
            page_id = item[2] if isinstance(item, list) and len(item) > 2 else None
            sentence_id = item[3] if isinstance(item, list) and len(item) > 3 else None
            if page_id is None and sentence_id is None:
                status = "empty_source_reference"
            elif (
                not isinstance(page_id, str)
                or not page_id
                or not isinstance(sentence_id, int)
                or isinstance(sentence_id, bool)
                or sentence_id < 0
            ):
                status = "invalid_source_reference"
            else:
                status = "pending"
            result.append(
                {
                    "evidence_set_index": set_index,
                    "evidence_item_index": item_index,
                    "source_reference": item,
                    "page_id": page_id,
                    "sentence_id": sentence_id,
                    "recovery_status": status,
                }
            )
    return result


def parse_page_lines(page: dict[str, Any]) -> dict[int, str]:
    """Parse FEVER's tab-separated sentence IDs and text from ``lines``."""
    lines = page.get("lines")
    if not isinstance(lines, str):
        return {}
    sentences: dict[int, str] = {}
    for line in lines.splitlines():
        sentence_id, separator, remainder = line.partition("\t")
        text = remainder.split("\t", 1)[0]  
        if not separator:
            continue
        try:
            index = int(sentence_id)
        except ValueError:
            continue
        sentences[index] = text
    return sentences


def collect_claims() -> tuple[list[dict[str, Any]], dict[str, set[int]], dict[str, Any]]:
    claims: list[dict[str, Any]] = []
    requested: dict[str, set[int]] = defaultdict(set)
    split_stats: dict[str, Any] = {}
    for split in SPLITS:
        split_claims: list[dict[str, Any]] = []
        for record in iter_jsonl(FEVER_DIR / f"{split}.jsonl"):
            items = evidence_items(record)
            for item in items:
                if item["recovery_status"] == "pending":
                    requested[item["page_id"]].add(item["sentence_id"])
            record["_split"] = split
            record["_evidence_items"] = items
            split_claims.append(record)
        claims.extend(split_claims)
        split_stats[split] = {"claims": len(split_claims)}
    return claims, requested, split_stats


def resolve_evidence(
    claims: list[dict[str, Any]],
    recovered: dict[tuple[str, int], dict[str, str]],
    recovered_pages: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    links: list[dict[str, Any]] = []
    by_split: dict[str, Counter[str]] = {split: Counter() for split in SPLITS}
    claim_state: dict[str, Counter[str]] = {split: Counter() for split in SPLITS}
    unique_missing: set[tuple[str, int]] = set()
    unique_missing_pages: set[str] = set()
    unique_missing_sentence_ids: set[tuple[str, int]] = set()
    unique_recovered: set[tuple[str, int]] = set()
    occurrence_counts: Counter[str] = Counter()
    all_empty_claims: Counter[str] = Counter()
    for claim in claims:
        split = claim["_split"]
        items = claim["_evidence_items"]
        valid_items = [item for item in items if item["recovery_status"] == "pending"]
        if not valid_items:
            if not items or all(
                item["recovery_status"] == "empty_source_reference" for item in items
            ):
                all_empty_claims[split] += 1
                by_split[split]["claims_with_empty_evidence_annotation"] += 1
                claim_state[split]["empty_annotation_not_applicable"] += 1
            else:
                claim_state[split]["claims_with_no_recovered_evidence"] += 1
                by_split[split]["claims_with_source_reference_errors"] += 1
        recovered_count = 0
        for item in items:
            page_id = item["page_id"]
            sentence_id = item["sentence_id"]
            sentence = None
            source_member = None
            status = item["recovery_status"]
            if status == "pending":
                key = (page_id, sentence_id)
                occurrence_counts["annotated_sentence_reference_occurrences"] += 1
                found = recovered.get(key)
                if found is None:
                    if page_id not in recovered_pages:
                        status = "page_not_found"
                        unique_missing_pages.add(page_id)
                        occurrence_counts["missing_page_reference_occurrences"] += 1
                    else:
                        status = "sentence_id_not_found"
                        unique_missing_sentence_ids.add(key)
                        occurrence_counts["missing_sentence_id_occurrences"] += 1
                    unique_missing.add(key)
                    occurrence_counts["missing_sentence_reference_occurrences"] += 1
                else:
                    status = "recovered"
                    sentence = found["sentence_text"]
                    source_member = found["source_archive_member"]
                    recovered_count += 1
                    unique_recovered.add(key)
                    occurrence_counts["recovered_sentence_reference_occurrences"] += 1
            elif status == "empty_source_reference":
                occurrence_counts["empty_source_reference_items"] += 1
            else:
                occurrence_counts["invalid_source_reference_items"] += 1
            by_split[split][f"reference_status:{status}"] += 1
            links.append(
                {
                    "example_id": claim["example_id"],
                    "source_record_id": claim["source_record_id"],
                    "split": split,
                    "evidence_set_index": item["evidence_set_index"],
                    "evidence_item_index": item["evidence_item_index"],
                    "source_reference": item["source_reference"],
                    "page_id": page_id,
                    "sentence_id": sentence_id,
                    "recovered_sentence_text": sentence,
                    "source_archive_member": source_member,
                    "recovery_status": status,
                }
            )
        if valid_items:
            if recovered_count == len(valid_items):
                claim_state[split]["claims_with_all_annotated_evidence_recovered"] += 1
            elif recovered_count:
                claim_state[split]["claims_with_partially_recovered_evidence"] += 1
            else:
                claim_state[split]["claims_with_no_recovered_evidence"] += 1
    report = {
        "unique_recovered_sentence_reference_count": len(unique_recovered),
        "unique_missing_sentence_reference_count": len(unique_missing),
        "unique_missing_page_id_count": len(unique_missing_pages),
        "unique_missing_sentence_id_on_recovered_pages_count": len(
            unique_missing_sentence_ids
        ),
        "invalid_source_reference_items": occurrence_counts.get(
            "invalid_source_reference_items", 0
        ),
        **occurrence_counts,
        "claims_by_split": {
            split: {
                "claims_with_all_annotated_evidence_recovered": claim_state[split].get(
                    "claims_with_all_annotated_evidence_recovered", 0
                ),
                "claims_with_partially_recovered_evidence": claim_state[split].get(
                    "claims_with_partially_recovered_evidence", 0
                ),
                "claims_with_no_recovered_evidence": claim_state[split].get(
                    "claims_with_no_recovered_evidence", 0
                ),
                **dict(by_split[split]),
                "claims_with_empty_evidence_annotation": all_empty_claims[split],
            }
            for split in SPLITS
        },
    }
    return links, report


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    temporary = path.with_name(path.name + ".partial")
    count = 0
    with temporary.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    os.replace(temporary, path)
    return count


def reconstruct() -> dict[str, Any]:
    claims, requested, split_stats = collect_claims()
    recovered: dict[tuple[str, int], dict[str, str]] = {}
    recovered_pages: dict[str, dict[str, str]] = {}
    duplicate_page_records = 0
    members_scanned = 0
    wanted_pages = set(requested)
    with zipfile.ZipFile(ARCHIVE_PATH) as archive:
        for member in archive.infolist():
            if not member.filename.startswith("wiki-pages/") or not member.filename.endswith(
                ".jsonl"
            ):
                continue
            members_scanned += 1
            print(f"Scanning archive member {member.filename}", flush=True)
            with archive.open(member, "r") as source:
                for line_number, line in enumerate(source, start=1):
                    try:
                        page = json.loads(line)
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise ValueError(
                            f"Invalid page JSON at {member.filename}:{line_number}"
                        ) from exc
                    page_id = page.get("id")
                    if page_id not in wanted_pages:
                        continue
                    if page_id in recovered_pages:
                        duplicate_page_records += 1
                        continue
                    recovered_pages[page_id] = {
                        "page_title": page.get("title") or page_id,
                        "source_archive_member": member.filename,
                    }
                    title = recovered_pages[page_id]["page_title"]
                    wanted_sentence_ids = requested[page_id]
                    sentence_map = parse_page_lines(page)
                    for sentence_id in wanted_sentence_ids:
                        if sentence_id in sentence_map:
                            recovered[(page_id, sentence_id)] = {
                                "page_title": title,
                                "sentence_text": sentence_map[sentence_id],
                                "source_archive_member": member.filename,
                            }

    links, evidence_report = resolve_evidence(claims, recovered, set(recovered_pages))
    sentence_records = [
        {
            "page_id": page_id,
            "page_title": value["page_title"],
            "sentence_id": sentence_id,
            "sentence_text": value["sentence_text"],
            "source_archive_member": value["source_archive_member"],
        }
        for (page_id, sentence_id), value in sorted(recovered.items())
    ]
    CLEAN_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sentence_path = CLEAN_OUTPUT_DIR / "evidence_sentences.jsonl"
    page_path = CLEAN_OUTPUT_DIR / "evidence_pages.jsonl"
    link_path = CLEAN_OUTPUT_DIR / "evidence_links.jsonl"
    sentence_count = write_jsonl(sentence_path, sentence_records)
    page_count = write_jsonl(
        page_path,
        (
            {
                "page_id": page_id,
                "page_title": value["page_title"],
                "source_archive_member": value["source_archive_member"],
            }
            for page_id, value in sorted(recovered_pages.items())
        ),
    )
    link_count = write_jsonl(link_path, links)
    page_recovered = len(recovered_pages)
    page_missing = len(wanted_pages - set(recovered_pages))
    sentence_ref_count = sum(len(ids) for ids in requested.values())
    sentence_recovered = len(recovered)
    by_split = evidence_report["claims_by_split"]
    for split in SPLITS:
        split_pairs = {
            (item["page_id"], item["sentence_id"])
            for claim in claims
            if claim["_split"] == split
            for item in claim["_evidence_items"]
            if item["recovery_status"] == "pending"
        }
        split_pages = {page_id for page_id, _ in split_pairs}
        split_recovered_pairs = split_pairs & set(recovered)
        split_recovered_pages = split_pages & set(recovered_pages)
        by_split[split]["unique_referenced_page_ids"] = len(split_pages)
        by_split[split]["unique_referenced_page_ids_recovered"] = len(
            split_recovered_pages
        )
        by_split[split]["unique_referenced_page_ids_missing"] = len(
            split_pages - split_recovered_pages
        )
        by_split[split]["unique_sentence_reference_pairs"] = len(split_pairs)
        by_split[split]["unique_sentence_reference_pairs_recovered"] = len(
            split_recovered_pairs
        )
        by_split[split]["unique_sentence_reference_pairs_missing"] = len(
            split_pairs - split_recovered_pairs
        )
        by_split[split]["page_recovery_rate"] = (
            len(split_recovered_pages) / len(split_pages) if split_pages else 1.0
        )
        by_split[split]["sentence_reference_recovery_rate"] = (
            len(split_recovered_pairs) / len(split_pairs) if split_pairs else 1.0
        )
        by_split[split]["claims_total"] = split_stats[split]["claims"]
    report = {
        "archive": str(ARCHIVE_PATH.relative_to(ROOT)),
        "archive_members_scanned": members_scanned,
        "wiki_page_id_source_field": "id",
        "wiki_sentence_source_field": "lines (tab-separated sentence ID and text)",
        "wiki_page_title_source": "page id; archive records do not expose a separate title field",
        "unique_referenced_page_ids": len(wanted_pages),
        "unique_referenced_page_ids_recovered": page_recovered,
        "unique_referenced_page_ids_missing": page_missing,
        "unique_referenced_sentence_reference_pairs": sentence_ref_count,
        "unique_sentence_reference_pairs_recovered": sentence_recovered,
        "unique_sentence_reference_pairs_missing": max(0, sentence_ref_count - sentence_recovered),
        "unique_numeric_sentence_ids": len(
            {
                sentence_id
                for ids in requested.values()
                for sentence_id in ids
            }
        ),
        "page_recovery_rate": page_recovered / len(wanted_pages) if wanted_pages else 1.0,
        "sentence_reference_recovery_rate": (
            sentence_recovered / sentence_ref_count if sentence_ref_count else 1.0
        ),
        "duplicate_referenced_page_records_in_archive": duplicate_page_records,
        "sentence_corpus_file": sentence_path.name,
        "sentence_corpus_records": sentence_count,
        "page_corpus_file": page_path.name,
        "page_corpus_records": page_count,
        "evidence_link_file": link_path.name,
        "evidence_link_records": link_count,
        **evidence_report,
    }
    report_path = CLEAN_OUTPUT_DIR / "evidence_reconstruction_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    try:
        reconstruct()
    except Exception as error:
        print(f"FEVER evidence reconstruction failed: {error}", file=sys.stderr)
        raise SystemExit(1)
