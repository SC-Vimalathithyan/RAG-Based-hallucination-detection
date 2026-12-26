"""Core, deterministic Phase 6.4.11 false-support alignment audit."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator


ROOT = Path(__file__).resolve().parents[2]
FALSE_CASES = (
    ROOT / "results" / "phase6" / "4_10_false_support_diagnostics"
    / "false_support_cases.jsonl"
)
COMPARISONS = (
    ROOT / "results" / "phase6" / "4_10_page_title_context"
    / "record_comparison.jsonl"
)
DIAGNOSTICS = (
    ROOT / "results" / "phase6" / "4_9_nli_passage_diagnostics"
    / "nli_passage_diagnostics.jsonl"
)
PRIMARY_INPUTS = (
    ROOT / "results" / "phase6" / "4_4"
    / "primary_verifier_inputs.jsonl"
)
DEFAULT_OUTPUT_DIR = ROOT / "results" / "phase6" / "4_11_alignment_audit_v2"
EXPECTED_SPLIT = "paper_dev"
EXPECTED_INPUT_TYPE = "primary_verifier"

_LABELS = {
    "SUPPORTS": "supported",
    "SUPPORTED": "supported",
    "REFUTES": "contradicted",
    "REFUTED": "contradicted",
    "CONTRADICTED": "contradicted",
    "NOT ENOUGH INFO": "unverifiable",
    "NEI": "unverifiable",
    "UNVERIFIABLE": "unverifiable",
}


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield JSON objects with path and line-number context on malformed input."""
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}, line {line_number}: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(
                    f"Expected a JSON object at {path}, line {line_number}"
                )
            yield row


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a small JSONL artifact into memory."""
    return list(iter_jsonl(path))


def normalize_label(value: Any) -> str:
    """Map known FEVER/project labels to the canonical verifier labels."""
    label = str(value).strip().upper().replace("_", " ")
    if label not in _LABELS:
        raise ValueError(f"Unrecognized gold label: {value!r}")
    return _LABELS[label]


def normalize_text(value: Any, *, source_evidence: bool = False) -> str:
    """Normalize equivalent text while preserving words and punctuation.

    FEVER source evidence stores link metadata after a tab. That metadata is
    excluded from the sentence body before exact normalized comparison.
    """
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    if source_evidence:
        text = text.split("\t", maxsplit=1)[0]
    for encoded, decoded in (
        ("-lrb-", "("),
        ("-rrb-", ")"),
        ("-lsb-", "["),
        ("-rsb-", "]"),
        ("-lcb-", "{"),
        ("-rcb-", "}"),
    ):
        text = text.replace(encoded, decoded)
    return re.sub(r"\s+", " ", text).strip()


def _case_identity(row: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(row.get("claim_id", "")),
        str(row.get("claim", "")),
        normalize_label(row.get("gold_label")),
    )


def _passage_signature(
    passages: list[dict[str, Any]],
    *,
    text_field: str,
    source_evidence: bool = False,
) -> tuple[tuple[tuple[str, str], int], ...]:
    signature: Counter[tuple[str, str]] = Counter()
    for passage in passages:
        document_id = passage.get(
            "source_document_id",
            passage.get("evidence_document_id", passage.get("document_id")),
        )
        text = passage.get(text_field)
        signature[
            (
                str(document_id or ""),
                normalize_text(text, source_evidence=source_evidence),
            )
        ] += 1
    return tuple(sorted(signature.items()))


def _selected_diagnostics(
    comparisons: list[dict[str, Any]],
    diagnostics: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Use the verified row-wise comparison/diagnostic ordering as lineage."""
    if len(comparisons) != len(diagnostics):
        raise ValueError(
            "Page-title comparison and NLI diagnostic counts differ: "
            f"{len(comparisons)} != {len(diagnostics)}"
        )

    selected: list[dict[str, Any]] = []
    for index, (comparison, diagnostic) in enumerate(
        zip(comparisons, diagnostics), start=1
    ):
        comparison_identity = (
            str(comparison.get("claim_id", "")),
            str(comparison.get("claim", "")),
            normalize_label(comparison.get("gold_label")),
        )
        diagnostic_identity = (
            str(diagnostic.get("claim_id", "")),
            str(diagnostic.get("claim", "")),
            normalize_label(
                diagnostic.get("gold_label", diagnostic.get("source_label"))
            ),
        )
        if comparison_identity != diagnostic_identity:
            raise ValueError(
                "Comparison/diagnostic row alignment mismatch at row "
                f"{index}: {comparison_identity!r} != {diagnostic_identity!r}"
            )

        if (
            comparison_identity[2] == "contradicted"
            and comparison.get("enriched_prediction") == "supported"
        ):
            selected.append(
                {
                    "diagnostic_record_index": index,
                    "comparison": comparison,
                    "diagnostic": diagnostic,
                }
            )
    return selected


def _reconcile_legacy_cases(
    false_cases: list[dict[str, Any]],
    selected: list[dict[str, Any]],
) -> dict[tuple[str, str, str], bool]:
    """Check the old cases as per-claim multisets; never use them to guess IDs."""
    old: dict[tuple[str, str, str], Counter[Any]] = defaultdict(Counter)
    rebuilt: dict[tuple[str, str, str], Counter[Any]] = defaultdict(Counter)

    for case in false_cases:
        identity = _case_identity(case)
        old[identity][
            _passage_signature(
                case.get("passages", []), text_field="evidence_text"
            )
        ] += 1

    for item in selected:
        diagnostic = item["diagnostic"]
        identity = _case_identity(
            {
                "claim_id": diagnostic.get("claim_id"),
                "claim": diagnostic.get("claim"),
                "gold_label": diagnostic.get(
                    "gold_label", diagnostic.get("source_label")
                ),
            }
        )
        rebuilt[identity][
            _passage_signature(
                diagnostic.get("passages", []), text_field="text"
            )
        ] += 1

    return {
        identity: old[identity] == rebuilt[identity]
        for identity in set(old) | set(rebuilt)
    }


def _match_passages(
    diagnostic_passages: list[dict[str, Any]],
    source_passages: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]], str | None]:
    """Match every diagnostic passage to a distinct source item by exact key."""
    if not diagnostic_passages:
        return "passage_text_mismatch", [], "diagnostic_has_no_passages"

    available = set(range(len(source_passages)))
    matched: list[dict[str, Any]] = []
    source_keys = [
        (
            str(item.get("evidence_document_id") or ""),
            normalize_text(item.get("text"), source_evidence=True),
        )
        for item in source_passages
    ]

    for diagnostic_index, passage in enumerate(diagnostic_passages):
        document_id = str(passage.get("source_document_id") or "")
        text = normalize_text(passage.get("text"))
        if not document_id or not text:
            return (
                "passage_text_mismatch",
                matched,
                f"diagnostic_passage_{diagnostic_index}_missing_identity_or_text",
            )

        exact = [
            source_index
            for source_index in sorted(available)
            if source_keys[source_index] == (document_id, text)
        ]
        if exact:
            source_index = exact[0]
            available.remove(source_index)
            matched.append(
                {
                    "diagnostic_passage_index": diagnostic_index,
                    "source_evidence_item_index": source_index,
                    "document_id": document_id,
                    "normalized_text": text,
                }
            )
            continue

        all_exact = [
            source_index
            for source_index, key in enumerate(source_keys)
            if key == (document_id, text)
        ]
        if all_exact:
            return (
                "ambiguous_match",
                matched,
                "one_to_one_passage_multiplicity_mismatch",
            )

        same_document = [
            source_index
            for source_index in available
            if source_keys[source_index][0] == document_id
        ]
        if same_document:
            return (
                "passage_text_mismatch",
                matched,
                f"diagnostic_passage_{diagnostic_index}_text_differs",
            )

        return (
            "document_mismatch",
            matched,
            f"diagnostic_passage_{diagnostic_index}_document_not_found",
        )

    return "exact_evidence_set_match", matched, None


def match_passages(
    diagnostic_passages: list[dict[str, Any]],
    source_passages: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]], str | None]:
    """Public passage matcher used by audit and diagnostic generation."""
    return _match_passages(diagnostic_passages, source_passages)


def build_audit_records(
    false_cases: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    diagnostics: list[dict[str, Any]],
    primary_inputs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build corrected rows and counts from immutable saved artifacts."""
    selected = _selected_diagnostics(comparisons, diagnostics)
    legacy_reconciled = _reconcile_legacy_cases(false_cases, selected)

    source_by_set: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for source in primary_inputs:
        set_index = source.get("evidence_set_index")
        if (
            isinstance(set_index, int)
            and not isinstance(set_index, bool)
            and set_index >= 0
        ):
            source_by_set[(str(source.get("claim_id", "")), set_index)].append(
                source
            )

    selected_identity_counts = Counter(
        (
            str(item["diagnostic"].get("claim_id", "")),
            item["diagnostic"].get("evidence_set_index"),
        )
        for item in selected
    )
    rows: list[dict[str, Any]] = []

    for selected_index, item in enumerate(selected, start=1):
        comparison = item["comparison"]
        diagnostic = item["diagnostic"]
        claim_id = str(diagnostic.get("claim_id", ""))
        evidence_set_index = diagnostic.get("evidence_set_index")
        identity = _case_identity(diagnostic)
        legacy_ok = legacy_reconciled.get(identity, False)
        evidence_status = "not_checked"
        evidence_reason: str | None = None
        matched_passages: list[dict[str, Any]] = []
        source: dict[str, Any] | None = None
        source_candidates = source_by_set.get(
            (claim_id, evidence_set_index), []
        ) if isinstance(evidence_set_index, int) else []
        expected_sources = [
            candidate
            for candidate in source_candidates
            if candidate.get("split") == EXPECTED_SPLIT
            and candidate.get("input_type") == EXPECTED_INPUT_TYPE
        ]
        label_agrees: bool | None = None

        if (
            not isinstance(evidence_set_index, int)
            or isinstance(evidence_set_index, bool)
            or evidence_set_index < 0
        ):
            status = "missing_source_record"
            evidence_reason = "nli_diagnostic_missing_evidence_set_index"
        elif selected_identity_counts[(claim_id, evidence_set_index)] > 1:
            status = "ambiguous_match"
            evidence_reason = "duplicate_selected_diagnostic_identity"
        elif not legacy_ok:
            status = "ambiguous_match"
            evidence_reason = "legacy_case_payload_multiset_did_not_reconcile"
        elif not expected_sources:
            status = "missing_source_record"
            evidence_reason = (
                "no_primary_input_for_claim_and_evidence_set_identity"
            )
        elif len(expected_sources) > 1:
            status = "ambiguous_match"
            evidence_reason = "multiple_primary_inputs_share_exact_identity"
        else:
            source = expected_sources[0]
            if (
                source.get("claim") != diagnostic.get("claim")
                or source.get("claim_id") != diagnostic.get("claim_id")
            ):
                status = "missing_source_record"
                evidence_reason = "primary_input_claim_identity_mismatch"
                source = None
            else:
                label_agrees = (
                    normalize_label(source.get("source_label"))
                    == identity[2]
                )
                evidence_status, matched_passages, evidence_reason = (
                    _match_passages(
                        diagnostic.get("passages", []),
                        source.get("evidence", []),
                    )
                )
                if evidence_status in {
                    "document_mismatch",
                    "passage_text_mismatch",
                    "ambiguous_match",
                }:
                    status = evidence_status
                elif not label_agrees:
                    status = "label_disagreement"
                else:
                    status = "exact_evidence_set_match"

        diagnostic_identity = {
            "claim_id": claim_id,
            "source_record_id": (
                source.get("source_record_id") if source is not None else None
            ),
            "evidence_set_index": evidence_set_index,
            "split": (
                source.get("split") if source is not None else EXPECTED_SPLIT
            ),
            "input_type": (
                source.get("input_type")
                if source is not None
                else EXPECTED_INPUT_TYPE
            ),
        }
        rows.append(
            {
                "audit_record_index": selected_index,
                "diagnostic_record_index": item["diagnostic_record_index"],
                **diagnostic_identity,
                "claim": diagnostic.get("claim"),
                "diagnostic_gold_label": identity[2],
                "source_gold_label": (
                    source.get("source_label") if source is not None else None
                ),
                "diagnostic_prediction": comparison.get("enriched_prediction"),
                "match_status": status,
                "evidence_match_status": evidence_status,
                "label_agrees": label_agrees,
                "legacy_case_payload_reconciled": legacy_ok,
                "identity_recovery_method": (
                    "row-aligned record_comparison.jsonl and "
                    "nli_passage_diagnostics.jsonl; source identity resolved "
                    "by claim_id and evidence_set_index"
                ),
                "source_evidence_count": (
                    len(source.get("evidence", [])) if source is not None else 0
                ),
                "diagnostic_passage_count": len(
                    diagnostic.get("passages", [])
                ),
                "diagnostic_passages": [
                    {
                        "document_id": passage.get("source_document_id"),
                        "text": passage.get("text"),
                    }
                    for passage in diagnostic.get("passages", [])
                ],
                "source_evidence": (
                    [
                        {
                            "document_id": evidence.get(
                                "evidence_document_id"
                            ),
                            "text": evidence.get("text"),
                            "evidence_item_index": evidence.get(
                                "evidence_item_index"
                            ),
                        }
                        for evidence in source.get("evidence", [])
                    ]
                    if source is not None
                    else []
                ),
                "matched_passages": matched_passages,
                "reason": evidence_reason,
            }
        )

    unique_claims = {
        (str(case.get("claim_id", "")), str(case.get("claim", "")))
        for case in false_cases
    }
    status_counts = Counter(row["match_status"] for row in rows)
    evidence_counts = Counter(row["evidence_match_status"] for row in rows)
    summary: dict[str, Any] = {
        "phase": "6.4.11 - Gold-label and evidence alignment audit",
        "audit_version": 2,
        "diagnostic_record_count": len(false_cases),
        "selected_comparison_record_count": len(selected),
        "audited_record_count": len(rows),
        "unique_claim_count": len(unique_claims),
        "unique_claims": len(unique_claims),
        "exact_evidence_set_match_count": evidence_counts[
            "exact_evidence_set_match"
        ],
        "exact_aligned_record_count": status_counts[
            "exact_evidence_set_match"
        ],
        "document_mismatch_count": evidence_counts["document_mismatch"],
        "passage_text_mismatch_count": evidence_counts[
            "passage_text_mismatch"
        ],
        "missing_source_record_count": status_counts["missing_source_record"],
        "ambiguous_match_count": status_counts["ambiguous_match"],
        "label_disagreement_count": sum(
            row["label_agrees"] is False for row in rows
        ),
        "legacy_case_payload_reconciled_claim_count": sum(
            legacy_reconciled.values()
        ),
        "legacy_case_payload_mismatch_claim_count": sum(
            not value for value in legacy_reconciled.values()
        ),
        "identity_fields_missing_from_legacy_cases": {
            field: sum(case.get(field) is None for case in false_cases)
            for field in (
                "source_record_id",
                "evidence_set_index",
                "split",
                "input_type",
            )
        },
        "unresolved_record_count": sum(
            row["match_status"] != "exact_evidence_set_match" for row in rows
        ),
        "match_status_counts": dict(sorted(status_counts.items())),
        "evidence_match_status_counts": dict(sorted(evidence_counts.items())),
        "input_record_counts": {
            "false_support_cases": len(false_cases),
            "page_title_comparisons": len(comparisons),
            "nli_diagnostics": len(diagnostics),
            "primary_inputs_scanned": len(primary_inputs),
        },
        "lineage_rule": (
            "The 4.10 comparison and 4.9 diagnostics must align row-for-row "
            "by claim ID, claim text, and gold label. Selected comparison "
            "rows supply the exact diagnostic row index; evidence-set index "
            "is read from that diagnostic, then checked against the exact "
            "4.4 primary input identity."
        ),
        "text_match_rule": (
            "One-to-one exact normalized (document ID, passage text) matches. "
            "Normalization applies NFKC, casefolding, FEVER bracket-token "
            "decoding, whitespace collapse, and removal of tab-delimited "
            "FEVER link metadata from source evidence. No substring matching."
        ),
    }
    return rows, summary


def _read_relevant_primary_inputs(
    path: Path,
    selected: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    wanted = {
        (
            str(item["diagnostic"].get("claim_id", "")),
            item["diagnostic"].get("evidence_set_index"),
        )
        for item in selected
        if isinstance(item["diagnostic"].get("evidence_set_index"), int)
        and not isinstance(item["diagnostic"].get("evidence_set_index"), bool)
    }
    relevant: list[dict[str, Any]] = []
    total = 0
    for row in iter_jsonl(path):
        total += 1
        key = (str(row.get("claim_id", "")), row.get("evidence_set_index"))
        if key in wanted:
            relevant.append(row)
    return relevant, total


def _jsonl_bytes(records: list[dict[str, Any]]) -> bytes:
    return b"".join(
        (
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        for row in records
    )


def _write_outputs_safely(
    output_dir: Path,
    records: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    expected = {
        "false_support_cases_aligned.jsonl": _jsonl_bytes(records),
        "record_alignment_audit.jsonl": _jsonl_bytes(records),
        "audit_summary.json": (
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
        ).encode("utf-8"),
    }
    if output_dir.exists():
        if not output_dir.is_dir():
            raise FileExistsError(
                f"Output path exists and is not a directory: {output_dir}"
            )
        existing_names = {path.name for path in output_dir.iterdir()}
        if existing_names == set(expected) and all(
            (output_dir / name).is_file()
            and (output_dir / name).read_bytes() == content
            for name, content in expected.items()
        ):
            return
        raise FileExistsError(
            "Output directory already exists with different or incomplete "
            f"contents; refusing to overwrite: {output_dir}"
        )

    output_dir.mkdir(parents=True, exist_ok=False)
    for name, content in expected.items():
        (output_dir / name).write_bytes(content)


def run_alignment_audit(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Run the saved-artifact audit and write deterministic outputs safely."""
    output_path = Path(output_dir)
    false_cases = read_jsonl(FALSE_CASES)
    comparisons = read_jsonl(COMPARISONS)
    diagnostics = read_jsonl(DIAGNOSTICS)
    selected = _selected_diagnostics(comparisons, diagnostics)
    primary_inputs, source_count = _read_relevant_primary_inputs(
        PRIMARY_INPUTS, selected
    )
    rows, summary = build_audit_records(
        false_cases,
        comparisons,
        diagnostics,
        primary_inputs,
    )
    summary["input_record_counts"]["primary_inputs_scanned"] = source_count
    _write_outputs_safely(output_path, rows, summary)
    return summary
