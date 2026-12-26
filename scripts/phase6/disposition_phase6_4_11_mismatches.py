"""Create a versioned, exact sentence-segmentation disposition for two audit rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.rag.phase4_verifier import Phase4Verifier


DIAGNOSTICS_PATH = (
    ROOT
    / "results"
    / "phase6"
    / "4_9_nli_passage_diagnostics"
    / "nli_passage_diagnostics.jsonl"
)
PRIMARY_INPUTS_PATH = (
    ROOT
    / "results"
    / "phase6"
    / "4_4_clean_sentence_text"
    / "primary_verifier_inputs.jsonl"
)
EVIDENCE_LINKS_PATH = (
    ROOT
    / "data"
    / "processed"
    / "fever_clean_reconstruction"
    / "evidence_links.jsonl"
)
PRIOR_AUDIT_PATH = (
    ROOT
    / "results"
    / "phase6"
    / "4_11_alignment_audit_v2"
    / "record_alignment_audit.jsonl"
)
PRIOR_AUDIT_SUMMARY_PATH = (
    ROOT
    / "results"
    / "phase6"
    / "4_11_alignment_audit_v2"
    / "audit_summary.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "results" / "phase6" / "4_11_mismatch_dispositions_v1"
TARGETS = {("FEVER:209093", 0), ("FEVER:65790", 0)}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected object at {path}:{line_number}")
            rows.append(row)
    return rows


def build_dispositions(
    diagnostics: list[dict[str, Any]],
    primary_inputs: list[dict[str, Any]],
    evidence_links: list[dict[str, Any]],
    prior_audit: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    prior_audit_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for row in prior_audit:
        key = (str(row.get("claim_id", "")), row.get("evidence_set_index"))
        if key in TARGETS:
            if key in prior_audit_by_key:
                raise ValueError(f"Duplicate prior audit row: {key}")
            if (
                row.get("split") != "paper_dev"
                or row.get("match_status") != "passage_text_mismatch"
            ):
                raise ValueError(f"Unexpected prior audit disposition: {key}")
            prior_audit_by_key[key] = row
    if set(prior_audit_by_key) != TARGETS:
        raise ValueError("One or more target rows are missing from the prior audit")

    diagnostic_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for row in diagnostics:
        key = (str(row.get("claim_id", "")), row.get("evidence_set_index"))
        if key in TARGETS:
            if key in diagnostic_by_key:
                raise ValueError(f"Duplicate target diagnostic: {key}")
            diagnostic_by_key[key] = row
    source_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for row in primary_inputs:
        key = (str(row.get("claim_id", "")), row.get("evidence_set_index"))
        if key in TARGETS:
            if row.get("split") != "paper_dev" or row.get("input_type") != "primary_verifier":
                raise ValueError(f"Target source has unexpected type or split: {key}")
            if key in source_by_key:
                raise ValueError(f"Duplicate target source input: {key}")
            source_by_key[key] = row
    if set(diagnostic_by_key) != TARGETS or set(source_by_key) != TARGETS:
        raise ValueError("One or more target diagnostics/source inputs are missing")

    links_by_key: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    for row in evidence_links:
        if row.get("split") != "paper_dev":
            continue
        key = (
            str(row.get("example_id", "")),
            row.get("evidence_set_index"),
            row.get("evidence_item_index"),
        )
        links_by_key.setdefault(key, []).append(row)

    dispositions = []
    for claim_id, evidence_set_index in sorted(TARGETS):
        key = (claim_id, evidence_set_index)
        source = source_by_key[key]
        diagnostic = diagnostic_by_key[key]
        prior = prior_audit_by_key[key]
        if prior.get("source_record_id") != source.get("source_record_id"):
            raise ValueError(f"Prior audit/source record ID differs for {key}")
        evidence = source.get("evidence")
        passages = diagnostic.get("passages")
        if not isinstance(evidence, list) or len(evidence) != 1:
            raise ValueError(f"Expected one source evidence item for {key}")
        if not isinstance(passages, list) or len(passages) != 1:
            raise ValueError(f"Expected one diagnostic passage for {key}")
        source_evidence = evidence[0]
        diagnostic_passage = passages[0]
        if diagnostic_passage.get("source_document_id") != source_evidence.get(
            "evidence_document_id"
        ):
            raise ValueError(f"Document identity differs for {key}")

        link_key = (claim_id, evidence_set_index, 0)
        matching_links = links_by_key.get(link_key, [])
        if len(matching_links) != 1:
            raise ValueError(
                f"Expected one recovered source link for {link_key}, got {len(matching_links)}"
            )
        link = matching_links[0]
        source_text = source_evidence.get("text")
        if (
            link.get("recovery_status") != "recovered"
            or link.get("recovered_sentence_text") != source_text
            or link.get("source_reference") != source_evidence.get("source_reference")
            or link.get("source_archive_member")
            != source_evidence.get("source_archive_member")
            or link.get("page_id") != source_evidence.get("page_id")
            or link.get("sentence_id") != source_evidence.get("sentence_id")
        ):
            raise ValueError(f"Recovered source provenance differs for {key}")

        segments = Phase4Verifier._split_into_sentences(
            {
                "document_id": source_evidence["evidence_document_id"],
                "text": source_text,
            }
        )
        diagnostic_text = diagnostic_passage.get("text")
        matched_segment_indices = [
            index
            for index, segment in enumerate(segments)
            if segment["text"] == diagnostic_text
        ]
        if not matched_segment_indices:
            raise ValueError(
                f"Diagnostic passage is not an exact Phase 4 segment for {key}"
            )

        dispositions.append(
            {
                "claim_id": claim_id,
                "source_record_id": source.get("source_record_id"),
                "split": "paper_dev",
                "evidence_set_index": evidence_set_index,
                "evidence_item_index": 0,
                "source_reference": source_evidence.get("source_reference"),
                "page_id": link.get("page_id"),
                "sentence_id": link.get("sentence_id"),
                "source_archive_member": link.get("source_archive_member"),
                "document_id": source_evidence.get("evidence_document_id"),
                "prior_audit_status": prior["match_status"],
                "authoritative_source_text": source_text,
                "original_diagnostic_text": diagnostic_text,
                "corrected_text": None,
                "phase4_segmented_texts": [segment["text"] for segment in segments],
                "diagnostic_exact_segment_indices": matched_segment_indices,
                "full_source_text_exact_match": diagnostic_text == source_text,
                "correction_applied": False,
                "disposition": "explained_non_exact_phase4_sentence_segment",
                "reason": (
                    "The saved NLI passage equals a Phase4Verifier sentence "
                    "segment of the authoritative recovered FEVER sentence. "
                    "The existing splitter separates trailing punctuation or "
                    "closing quote markup into a second segment. No punctuation "
                    "normalization, substring match, or source-text correction "
                    "was applied."
                ),
            }
        )
    return dispositions


def run(output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, Any]:
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite mismatch disposition output: {output_dir}"
        )
    for path in (
        DIAGNOSTICS_PATH,
        PRIMARY_INPUTS_PATH,
        EVIDENCE_LINKS_PATH,
        PRIOR_AUDIT_PATH,
        PRIOR_AUDIT_SUMMARY_PATH,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Required disposition input is missing: {path}")

    prior_summary = json.loads(PRIOR_AUDIT_SUMMARY_PATH.read_text(encoding="utf-8"))
    if (
        prior_summary.get("exact_aligned_record_count") != 45
        or prior_summary.get("unresolved_record_count") != 2
    ):
        raise ValueError("The saved v2 audit summary differs from expected target state")
    dispositions = build_dispositions(
        read_jsonl(DIAGNOSTICS_PATH),
        read_jsonl(PRIMARY_INPUTS_PATH),
        read_jsonl(EVIDENCE_LINKS_PATH),
        read_jsonl(PRIOR_AUDIT_PATH),
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    records_path = output_dir / "mismatch_dispositions.jsonl"
    with records_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in dispositions:
            handle.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )

    metadata = {
        "schema_version": 1,
        "description": (
            "Versioned dispositions for the two Phase 6.4.11 exact-text "
            "mismatches; original diagnostics and audit output remain unchanged."
        ),
        "input_sha256": {
            "nli_passage_diagnostics": sha256_file(DIAGNOSTICS_PATH),
            "primary_verifier_inputs": sha256_file(PRIMARY_INPUTS_PATH),
            "evidence_links": sha256_file(EVIDENCE_LINKS_PATH),
            "prior_alignment_audit": sha256_file(PRIOR_AUDIT_PATH),
            "prior_audit_summary": sha256_file(PRIOR_AUDIT_SUMMARY_PATH),
            "phase4_verifier_source": sha256_file(
                ROOT / "src" / "rag" / "phase4_verifier.py"
            ),
        },
        "output_sha256": sha256_file(records_path),
        "strict_exact_matches_before_disposition": prior_summary[
            "exact_aligned_record_count"
        ],
        "explained_non_exact_segmentations": len(dispositions),
        "unexplained_target_mismatches": 0,
        "full_source_text_mismatches_remain_non_exact": True,
        "model_inference_performed": False,
        "dispositions": [
            {
                "claim_id": row["claim_id"],
                "evidence_set_index": row["evidence_set_index"],
                "disposition": row["disposition"],
            }
            for row in dispositions
        ],
    }
    (output_dir / "disposition_manifest.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    print(json.dumps(run(args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
