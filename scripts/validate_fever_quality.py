"""Audit FEVER split quality and evidence-link integrity without editing inputs."""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data" / "processed" / "fever"
DEFAULT_REPORT = DEFAULT_DATA_DIR / "quality_report.json"
SPLITS = ("train", "paper_dev", "paper_test")
LABELS = {"supported", "contradicted", "unverifiable"}
CLAIM_FIELDS = {
    "example_id", "source_dataset", "source_record_id", "domain", "claim",
    "evidence_text", "label", "evidence_id", "split", "source_label",
    "source_verifiable", "evidence_sets", "evidence_text_status",
}
PAGE_FIELDS = {"page_id", "page_title", "source_archive_member"}
SENTENCE_FIELDS = {
    "page_id", "page_title", "sentence_id", "sentence_text", "source_archive_member",
}
LINK_FIELDS = {
    "evidence_item_index", "evidence_set_index", "example_id", "page_id",
    "recovered_sentence_text", "recovery_status", "sentence_id",
    "source_archive_member", "source_record_id", "source_reference", "split",
}
RECOVERY_STATUSES = {
    "recovered", "page_not_found", "sentence_id_not_found",
    "invalid_source_reference", "empty_source_reference",
}


def _jsonl(path: Path, errors: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        errors.append(f"missing_file:{path.name}")
        return rows
    with path.open(encoding="utf-8") as stream:
        for line_no, raw in enumerate(stream, 1):
            try:
                value = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"malformed_json:{path.name}:{line_no}:{exc.msg}")
                continue
            if not isinstance(value, dict):
                errors.append(f"non_object_record:{path.name}:{line_no}")
                continue
            rows.append(value)
    return rows


def _normalized_claim(text: str) -> str:
    """Normalize deterministically for candidate matching, not semantic equivalence."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _is_index(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _expected_recovery(page_id: Any, sentence_id: Any, page_map: dict[str, Any], sentence_map: dict[tuple[str, Any], Any]) -> str:
    # Mirrors evidence_items() in reconstruct_fever_evidence.py, followed by
    # resolve_evidence(): both-null refs are empty; malformed concrete refs are invalid.
    if page_id is None and sentence_id is None:
        return "empty_source_reference"
    if (
        not isinstance(page_id, str) or not page_id
        or not isinstance(sentence_id, int) or isinstance(sentence_id, bool)
        or sentence_id < 0
    ):
        return "invalid_source_reference"
    if page_id not in page_map:
        return "page_not_found"
    if (page_id, sentence_id) not in sentence_map:
        return "sentence_id_not_found"
    return "recovered"


def audit_dataset(data_dir: Path | str = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Return a JSON-serializable audit; source and processed inputs stay read-only."""
    root = Path(data_dir)
    errors: list[str] = []
    warnings: list[str] = []
    claims_by_split: dict[str, list[dict[str, Any]]] = {}
    all_claims: list[dict[str, Any]] = []
    id_locations: dict[str, set[str]] = defaultdict(set)
    claim_counts: dict[str, Any] = {}

    for split in SPLITS:
        rows = _jsonl(root / f"{split}.jsonl", errors)
        claims_by_split[split] = rows
        labels: Counter[str] = Counter()
        ids: Counter[str] = Counter()
        for row in rows:
            sid = row.get("source_record_id")
            ids[str(sid)] += 1
            labels[str(row.get("label"))] += 1
            all_claims.append(row)
            id_locations[str(sid)].add(split)
            if set(row) != CLAIM_FIELDS:
                errors.append(f"claim_schema:{split}:{sid}")
            if not isinstance(sid, (str, int)) or isinstance(sid, bool):
                errors.append(f"invalid_source_record_id:{split}:{sid}")
            if row.get("example_id") != f"FEVER:{sid}":
                errors.append(f"example_id_mismatch:{split}:{sid}")
            if row.get("source_dataset") != "FEVER" or row.get("split") != split:
                errors.append(f"dataset_or_split_mismatch:{split}:{sid}")
            if not isinstance(row.get("label"), str) or row.get("label") not in LABELS:
                errors.append(f"invalid_label:{split}:{sid}")
            if not isinstance(row.get("claim"), str) or not row.get("claim", "").strip():
                errors.append(f"invalid_claim_text:{split}:{sid}")
            if not isinstance(row.get("evidence_sets"), list):
                errors.append(f"invalid_evidence_sets:{split}:{sid}")
            expected_verifiable = "NOT VERIFIABLE" if row.get("label") == "unverifiable" else "VERIFIABLE"
            if row.get("source_verifiable") != expected_verifiable:
                errors.append(f"source_verifiability_mismatch:{split}:{sid}")
            expected_source_label = {
                "supported": "SUPPORTS", "contradicted": "REFUTES",
                "unverifiable": "NOT ENOUGH INFO",
            }.get(row.get("label"))
            if expected_source_label is not None and row.get("source_label") != expected_source_label:
                errors.append(f"source_label_mismatch:{split}:{sid}")
        duplicate_source_ids = sum(n - 1 for n in ids.values() if n > 1)
        for sid, count in ids.items():
            if count > 1:
                errors.append(f"duplicate_source_id:{split}:{sid}")
        claim_counts[split] = {
            "records": len(rows), "duplicate_source_ids": duplicate_source_ids,
            "labels": dict(labels),
            "label_percentages": {
                label: round(count / len(rows) * 100, 4) if rows else 0.0
                for label, count in sorted(labels.items())
            },
        }

    cross_split_ids = {
        sid: sorted(splits) for sid, splits in id_locations.items() if len(splits) > 1
    }
    if cross_split_ids:
        errors.append("source_ids_overlap_across_splits")

    exact_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    normalized_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in all_claims:
        text = row.get("claim")
        if isinstance(text, str):
            exact_groups[text].append(row)
            normalized_groups[_normalized_claim(text)].append(row)

    def duplicate_summary(groups: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        duplicate_groups = [group for group in groups.values() if len(group) > 1]
        cross_groups = [group for group in duplicate_groups if len({r.get("split") for r in group}) > 1]
        label_conflicts = [group for group in duplicate_groups if len({r.get("label") for r in group}) > 1]
        cross_records = {
            (str(row.get("split")), str(row.get("example_id")))
            for group in cross_groups for row in group
        }
        return {
            "duplicate_groups": len(duplicate_groups),
            "rows_beyond_first": sum(len(group) - 1 for group in duplicate_groups),
            "cross_split_groups": len(cross_groups),
            "cross_split_affected_record_count": len(cross_records),
            "cross_split_examples": [
                {"claim": group[0].get("claim"), "records": [
                    {"example_id": row.get("example_id"), "split": row.get("split"), "label": row.get("label")}
                    for row in group
                ]} for group in cross_groups
            ],
            "groups_with_multiple_labels": len(label_conflicts),
        }

    pages = _jsonl(root / "evidence_pages.jsonl", errors)
    sentences = _jsonl(root / "evidence_sentences.jsonl", errors)
    links = _jsonl(root / "evidence_links.jsonl", errors)
    page_map: dict[str, dict[str, Any]] = {}
    sentence_map: dict[tuple[str, Any], dict[str, Any]] = {}
    for line_no, row in enumerate(pages, 1):
        if set(row) != PAGE_FIELDS:
            errors.append(f"page_schema:line={line_no}")
        page_id = row.get("page_id")
        if not isinstance(page_id, str) or not page_id:
            errors.append(f"invalid_page_id:line={line_no}")
        key = str(page_id)
        if key in page_map:
            errors.append(f"duplicate_page_id:{key}")
        page_map[key] = row
    for line_no, row in enumerate(sentences, 1):
        if set(row) != SENTENCE_FIELDS:
            errors.append(f"sentence_schema:line={line_no}")
        page_id, sentence_id = row.get("page_id"), row.get("sentence_id")
        if not isinstance(page_id, str) or not page_id or not _is_index(sentence_id):
            errors.append(f"invalid_sentence_identifier:line={line_no}:page={page_id}:sentence={sentence_id}")
        if not isinstance(page_id, str) or not _is_index(sentence_id):
            continue
        key = (page_id, sentence_id)
        if key in sentence_map:
            errors.append(f"duplicate_sentence_id:{key}")
        sentence_map[key] = row

    example_map: dict[str, dict[str, Any]] = {}
    expected: dict[tuple[str, str, int, int | None], dict[str, Any]] = {}
    keys_by_example: dict[str, list[tuple[str, str, int, int | None]]] = defaultdict(list)
    for row in all_claims:
        example_id = row.get("example_id")
        if isinstance(example_id, str):
            if example_id in example_map:
                errors.append(f"duplicate_example_id:{example_id}")
            example_map[example_id] = row
        raw_sets = row.get("evidence_sets")
        if not isinstance(raw_sets, list):
            continue
        for set_i, evidence_set in enumerate(raw_sets):
            if not isinstance(evidence_set, list):
                errors.append(f"invalid_evidence_set:example={example_id}:set={set_i}:type={type(evidence_set).__name__}")
                key = (row.get("split"), example_id, set_i, None)
                expected[key] = {
                    "claim": row, "source_reference": evidence_set,
                    "page_id": None, "sentence_id": None,
                    "expected_status": "invalid_source_reference", "malformed_set": True,
                }
                keys_by_example[str(example_id)].append(key)
                continue
            for item_i, ref in enumerate(evidence_set):
                if isinstance(ref, list):
                    page_id = ref[2] if len(ref) > 2 else None
                    sentence_id = ref[3] if len(ref) > 3 else None
                else:
                    page_id = sentence_id = None
                malformed_ref = not isinstance(ref, list) or len(ref) != 4
                if malformed_ref:
                    errors.append(f"malformed_source_reference:example={example_id}:set={set_i}:item={item_i}")
                expected_status = _expected_recovery(page_id, sentence_id, page_map, sentence_map)
                if expected_status == "invalid_source_reference":
                    errors.append(
                        f"invalid_source_reference:example={example_id}:set={set_i}:item={item_i}:"
                        f"page={page_id}:sentence={sentence_id}"
                    )
                key = (row.get("split"), example_id, set_i, item_i)
                expected[key] = {
                    "claim": row, "source_reference": ref, "page_id": page_id,
                    "sentence_id": sentence_id, "expected_status": expected_status,
                    "malformed_set": False,
                }
                keys_by_example[str(example_id)].append(key)

    status_counts: Counter[str] = Counter()
    links_by_key: dict[tuple[str, str, int, int | None], dict[str, Any]] = {}
    for line_no, link in enumerate(links, 1):
        if set(link) != LINK_FIELDS:
            errors.append(f"link_schema:line={line_no}")
        set_i, item_i = link.get("evidence_set_index"), link.get("evidence_item_index")
        valid_set_index = _is_index(set_i)
        valid_item_index = item_i is None or _is_index(item_i)
        if not valid_set_index:
            errors.append(f"invalid_evidence_set_index:line={line_no}:value={set_i!r}")
        if not valid_item_index:
            errors.append(f"invalid_evidence_item_index:line={line_no}:value={item_i!r}")
        key = (link.get("split"), link.get("example_id"), set_i, item_i)
        status = link.get("recovery_status")
        status_counts[str(status)] += 1
        if not isinstance(status, str) or status not in RECOVERY_STATUSES:
            errors.append(f"invalid_recovery_status:line={line_no}:status={status!r}")
        if valid_set_index and valid_item_index and key in links_by_key:
            errors.append(f"duplicate_evidence_link:example={link.get('example_id')}:set={set_i}:item={item_i}")
        elif valid_set_index and valid_item_index:
            links_by_key[key] = link

        claim = example_map.get(link.get("example_id"))
        if claim is None:
            errors.append(f"unknown_link_example:line={line_no}:example={link.get('example_id')}")
        elif claim.get("split") != link.get("split"):
            errors.append(f"link_split_mismatch:example={link.get('example_id')}:set={set_i}:item={item_i}")
        elif str(claim.get("source_record_id")) != str(link.get("source_record_id")):
            errors.append(f"link_source_record_mismatch:example={link.get('example_id')}:set={set_i}:item={item_i}")
        ref = expected.get(key) if valid_set_index and valid_item_index else None
        if ref is None:
            errors.append(f"unexpected_evidence_link:example={link.get('example_id')}:set={set_i}:item={item_i}")
        else:
            if link.get("source_record_id") != ref["claim"].get("source_record_id"):
                errors.append(f"link_source_record_mismatch:example={link.get('example_id')}:set={set_i}:item={item_i}")
            if link.get("source_reference") != ref["source_reference"]:
                errors.append(f"link_source_reference_mismatch:example={link.get('example_id')}:set={set_i}:item={item_i}")
            if link.get("page_id") != ref["page_id"] or link.get("sentence_id") != ref["sentence_id"]:
                errors.append(f"link_page_sentence_mismatch:example={link.get('example_id')}:set={set_i}:item={item_i}:page={link.get('page_id')}:sentence={link.get('sentence_id')}")
        where = f"example={link.get('example_id')}:set={set_i}:item={item_i}:page={link.get('page_id')}:sentence={link.get('sentence_id')}"
        expected_status = ref["expected_status"] if ref else None
        if expected_status is not None and status != expected_status:
            errors.append(f"recovery_status_mismatch:{where}:expected={expected_status}:actual={status}")
        if status == "recovered":
            page_id, sentence_id = link.get("page_id"), link.get("sentence_id")
            page = page_map.get(str(page_id))
            sentence = sentence_map.get((str(page_id), sentence_id))
            if page is None:
                errors.append(f"recovered_link_page_missing:{where}")
            if sentence is None:
                errors.append(f"recovered_link_sentence_missing:{where}")
            if page is not None and sentence is not None:
                if sentence.get("page_id") != page_id or sentence.get("sentence_id") != sentence_id:
                    errors.append(f"sentence_identity_mismatch:{where}")
                if link.get("source_archive_member") != sentence.get("source_archive_member"):
                    errors.append(f"link_sentence_archive_member_mismatch:{where}")
                if sentence.get("source_archive_member") != page.get("source_archive_member"):
                    errors.append(f"sentence_page_archive_member_mismatch:{where}")
                if sentence.get("page_title") != page.get("page_title"):
                    errors.append(f"sentence_page_title_mismatch:{where}")
                if link.get("recovered_sentence_text") != sentence.get("sentence_text"):
                    errors.append(f"recovered_text_mismatch:{where}")
        elif link.get("recovered_sentence_text") is not None:
            errors.append(f"nonrecovered_link_has_text:{where}")
        if status != "recovered" and link.get("source_archive_member") is not None:
            errors.append(f"nonrecovered_link_has_archive_member:{where}")

    missing_link_count = 0
    for key, ref in expected.items():
        link = links_by_key.get(key)
        if link is None:
            missing_link_count += 1
            claim = ref["claim"]
            errors.append(
                f"missing_evidence_link:example={claim.get('example_id')}:set={key[2]}:item={key[3]}:"
                f"page={ref['page_id']}:sentence={ref['sentence_id']}"
            )

    per_split_evidence: dict[str, Any] = {}
    page_sets_by_split: dict[str, set[str]] = defaultdict(set)
    pair_sets_by_split: dict[str, set[tuple[str, Any]]] = defaultdict(set)
    for key, ref in expected.items():
        split = key[0]
        if isinstance(ref["page_id"], str) and ref["page_id"]:
            page_sets_by_split[split].add(ref["page_id"])
        if isinstance(ref["page_id"], str) and isinstance(ref["sentence_id"], int) and not isinstance(ref["sentence_id"], bool):
            pair_sets_by_split[split].add((ref["page_id"], ref["sentence_id"]))

    mixed_set_count_by_split: Counter[str] = Counter()
    for split, rows in claims_by_split.items():
        empty_claims = concrete_claims = all_recovered = partial = none_recovered = usable_claims = 0
        for claim in rows:
            evidence_sets = claim.get("evidence_sets")
            if not isinstance(evidence_sets, list):
                empty_claims += 1
                continue
            claim_keys = keys_by_example.get(str(claim.get("example_id")), [])
            claim_concrete = [
                key for key in claim_keys
                if isinstance(expected[key]["page_id"], str) and expected[key]["page_id"]
                and isinstance(expected[key]["sentence_id"], int)
                and not isinstance(expected[key]["sentence_id"], bool)
            ]
            if not claim_concrete:
                empty_claims += 1
            else:
                concrete_claims += 1
                recovered_count = sum(links_by_key.get(key, {}).get("recovery_status") == "recovered" for key in claim_concrete)
                if recovered_count == len(claim_concrete):
                    all_recovered += 1
                elif recovered_count:
                    partial += 1
                else:
                    none_recovered += 1

            for set_i, evidence_set in enumerate(evidence_sets):
                if not isinstance(evidence_set, list) or not evidence_set:
                    continue
                references = [
                    expected.get((split, claim.get("example_id"), set_i, item_i))
                    for item_i in range(len(evidence_set))
                ]
                empty_flags = [
                    ref is not None and ref["expected_status"] == "empty_source_reference"
                    for ref in references
                ]
                concrete_flags = [
                    ref is not None and ref["expected_status"] in {
                        "recovered", "page_not_found", "sentence_id_not_found"
                    }
                    for ref in references
                ]
                if any(empty_flags) and any(concrete_flags):
                    mixed_set_count_by_split[split] += 1
                    continue
                all_valid_concrete = all(
                    ref is not None and not ref["malformed_set"]
                    and isinstance(ref["source_reference"], list)
                    and len(ref["source_reference"]) == 4
                    and ref["expected_status"] in {"recovered", "page_not_found", "sentence_id_not_found"}
                    for ref in references
                )
                if all_valid_concrete and all(
                    links_by_key.get((split, claim.get("example_id"), set_i, item_i), {}).get("recovery_status") == "recovered"
                    for item_i in range(len(evidence_set))
                ):
                    usable_claims += 1
                    break

        per_split_evidence[split] = {
            "claims_with_empty_evidence_annotations": empty_claims,
            "claims_with_concrete_evidence_references": concrete_claims,
            "concrete_reference_claims_all_recovered": all_recovered,
            "concrete_reference_claims_partially_recovered": partial,
            "concrete_reference_claims_none_recovered": none_recovered,
            "claims_with_at_least_one_complete_alternative_set": usable_claims,
            "mixed_empty_concrete_evidence_sets": mixed_set_count_by_split[split],
            "unique_referenced_pages": len(page_sets_by_split[split]),
            "unique_referenced_page_sentence_pairs": len(pair_sets_by_split[split]),
        }

    overlap: dict[str, Any] = {}
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            overlap[f"{left}:{right}"] = {
                "shared_pages": len(page_sets_by_split[left] & page_sets_by_split[right]),
                "shared_page_sentence_pairs": len(pair_sets_by_split[left] & pair_sets_by_split[right]),
            }

    exact = duplicate_summary(exact_groups)
    normalized = duplicate_summary(normalized_groups)
    if exact["duplicate_groups"]:
        warnings.append("exact_claim_text_duplicate_candidates_present")
    if normalized["duplicate_groups"]:
        warnings.append("normalized_claim_text_duplicate_candidates_present")
    if normalized["cross_split_groups"]:
        warnings.append("claim_text_duplicate_candidates_cross_split")
    if any(mixed_set_count_by_split.values()):
        warnings.append("mixed_empty_and_concrete_evidence_sets_present")

    return {
        "audit": "FEVER dataset quality and split validation",
        "data_directory": str(root),
        "files": {
            "claims": [f"{split}.jsonl" for split in SPLITS],
            "evidence_pages": len(pages), "evidence_sentences": len(sentences),
            "evidence_links": len(links),
        },
        "splits": claim_counts,
        "cross_split_source_id_overlaps": cross_split_ids,
        "claim_text_duplicates": {
            "normalization": "NFKC, casefold, then collapse whitespace; candidate matching only",
            "exact": exact,
            "normalized_nfkc_casefold_whitespace": normalized,
        },
        "evidence": {
            "pages": len(page_map), "sentences": len(sentence_map), "links": len(links),
            "expected_evidence_link_records": len(expected),
            "missing_evidence_link_records": missing_link_count,
            "recovery_status_counts": dict(status_counts),
            "per_split": per_split_evidence, "split_overlap": overlap,
        },
        "structural_errors": errors,
        "quality_warnings": warnings,
        "structural_validation_passed": not errors,
        "duplicate_analysis_policy": "Duplicate candidates are reported only; records are not removed, merged, or relabeled.",
        "interpretation": [
            "Normalized claim matches do not establish semantic equivalence and require manual review.",
            "Repeated pages and page/sentence pairs across splits are source-document overlap, not by themselves claim leakage.",
            "An empty/null annotation is distinct from a concrete reference whose evidence was not recovered.",
            "A mixed empty/concrete alternative set is malformed and cannot count as complete.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    report = audit_dataset(args.data_dir)
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)
    return 0 if report["structural_validation_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
