
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]

FALSE_CASES = (
    ROOT / "results/phase6/4_10_false_support_diagnostics/"
    "false_support_cases.jsonl"
)

PRIMARY_INPUTS = (
    ROOT / "results/phase6/4_4/"
    "primary_verifier_inputs.jsonl"
)

OUTPUT_DIR = ROOT / "results/phase6/4_11_alignment_audit"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    records = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}, line {line_number}: {exc}"
                ) from exc

    return records


def normalize_label(value: Any) -> str:
    value = str(value).strip().upper().replace("_", " ")

    mapping = {
        "SUPPORTS": "supported",
        "SUPPORTED": "supported",
        "REFUTES": "contradicted",
        "REFUTED": "contradicted",
        "CONTRADICTED": "contradicted",
        "NOT ENOUGH INFO": "unverifiable",
        "NEI": "unverifiable",
        "UNVERIFIABLE": "unverifiable",
    }

    return mapping.get(value, f"UNKNOWN:{value}")


def normalize_text(value: Any) -> str:
    text = str(value or "").lower()
    text = text.replace("-LRB-", "(").replace("-RRB-", ")")
    text = text.replace("-LSB-", "[").replace("-RSB-", "]")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def get_evidence(record: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("evidence", "passages", "evidence_passages"):
        value = record.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    return []


def get_document_id(item: dict[str, Any]) -> str:
    for key in (
        "evidence_document_id",
        "source_document_id",
        "document_id",
    ):
        value = item.get(key)
        if value is not None:
            return str(value)
    return ""


def get_evidence_text(item: dict[str, Any]) -> str:
    for key in ("text", "sentence", "evidence_text"):
        value = item.get(key)
        if isinstance(value, str):
            return value
    return ""


def passage_matches(
    diagnostic_passage: dict[str, Any],
    source_passage: dict[str, Any],
) -> tuple[bool, bool]:
    diagnostic_doc = str(
        diagnostic_passage.get("source_document_id", "")
    )
    source_doc = get_document_id(source_passage)

    document_match = (
        bool(diagnostic_doc)
        and bool(source_doc)
        and diagnostic_doc == source_doc
    )

    diagnostic_text = normalize_text(
        diagnostic_passage.get("evidence_text")
    )
    source_text = normalize_text(get_evidence_text(source_passage))

    text_match = (
        bool(diagnostic_text)
        and bool(source_text)
        and (
            diagnostic_text in source_text
            or source_text in diagnostic_text
        )
    )

    return document_match, text_match


def main() -> None:
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists. Refusing to overwrite: "
            f"{OUTPUT_DIR}"
        )

    print("Loading 47 false-support diagnostic records...")
    false_cases = read_jsonl(FALSE_CASES)

    print("Loading original Phase 6.4.4 primary inputs...")
    primary_records = read_jsonl(PRIMARY_INPUTS)

    print(f"False-support records: {len(false_cases):,}")
    print(f"Primary input records: {len(primary_records):,}")

    # Index source records by exact claim identity.
    source_by_claim = defaultdict(list)

    for source in primary_records:
        claim_id = str(source.get("claim_id", ""))
        claim = str(source.get("claim", ""))

        if claim_id and claim:
            source_by_claim[(claim_id, claim)].append(source)

    audit_records = []
    claim_label_summary = defaultdict(Counter)

    exact_match_count = 0
    ambiguous_count = 0
    unmatched_count = 0

    for case_index, case in enumerate(false_cases):
        claim_id = str(case.get("claim_id", ""))
        claim = str(case.get("claim", ""))
        diagnostic_label = normalize_label(case.get("gold_label"))

        candidates = source_by_claim.get((claim_id, claim), [])

        candidate_reports = []

        for source in candidates:
            source_evidence = get_evidence(source)
            diagnostic_passages = case.get("passages", [])

            matched_documents = 0
            matched_texts = 0

            for diagnostic_passage in diagnostic_passages:
                matches = [
                    passage_matches(diagnostic_passage, source_passage)
                    for source_passage in source_evidence
                ]

                if any(doc_match for doc_match, _ in matches):
                    matched_documents += 1

                if any(text_match for _, text_match in matches):
                    matched_texts += 1

            source_label_raw = source.get(
                "source_label",
                source.get("gold_label", source.get("label")),
            )
            source_label = normalize_label(source_label_raw)

            candidate_reports.append({
                "source_record_id": source.get("source_record_id"),
                "evidence_set_index": source.get("evidence_set_index"),
                "split": source.get("split"),
                "input_type": source.get("input_type"),
                "source_label_raw": source_label_raw,
                "source_label_normalized": source_label,
                "diagnostic_label": diagnostic_label,
                "label_agrees": source_label == diagnostic_label,
                "source_evidence_count": len(source_evidence),
                "diagnostic_passage_count": len(diagnostic_passages),
                "matched_document_count": matched_documents,
                "matched_text_count": matched_texts,
                "all_documents_matched": (
                    matched_documents == len(diagnostic_passages)
                ),
                "all_texts_matched": (
                    matched_texts == len(diagnostic_passages)
                ),
            })

        if len(candidate_reports) == 1:
            exact_match_count += 1
            match_status = "unique_claim_match"
        elif len(candidate_reports) > 1:
            ambiguous_count += 1
            match_status = "multiple_alternative_records"
        else:
            unmatched_count += 1
            match_status = "no_claim_match"

        # Collect all alternative-set labels for this claim.
        alternatives = candidates
        alternative_labels = Counter(
            normalize_label(
                source.get(
                    "source_label",
                    source.get("gold_label", source.get("label")),
                )
            )
            for source in alternatives
        )

        known_counts = {
            label: count
            for label, count in alternative_labels.items()
            if not label.startswith("UNKNOWN:")
        }

        total_known = sum(known_counts.values())
        majority_label = None

        if known_counts and total_known:
            if known_counts:
                top_label, top_count = max(known_counts.items(), key=lambda item: item[1])
            else:
                top_label, top_count = None, 0

            if top_count > total_known / 2:
                majority_label = top_label

        claim_label_summary[(claim_id, claim)].update(alternative_labels)

        audit_records.append({
            "case_index": case_index,
            "claim_id": claim_id,
            "claim": claim,
            "diagnostic_gold_label": diagnostic_label,
            "diagnostic_prediction": case.get("enriched_prediction"),
            "match_status": match_status,
            "candidate_count": len(candidate_reports),
            "source_candidates": candidate_reports,
            "alternative_set_label_counts": dict(alternative_labels),
            "strict_majority_label": majority_label,
            "majority_agrees_with_diagnostic": (
                majority_label == diagnostic_label
                if majority_label is not None
                else None
            ),
        })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    with (OUTPUT_DIR / "record_alignment_audit.jsonl").open(
        "w", encoding="utf-8"
    ) as file:
        for row in audit_records:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "phase": "6.4.11 - Gold-label and evidence alignment audit",
        "false_support_record_count": len(false_cases),
        "primary_input_record_count": len(primary_records),
        "unique_claim_count": len({
            (str(row.get("claim_id")), str(row.get("claim")))
            for row in false_cases
        }),
        "unique_claim_matches": exact_match_count,
        "claims_with_multiple_alternative_records": ambiguous_count,
        "unmatched_claim_records": unmatched_count,
        "candidate_evidence_match_note": (
            "Evidence matching is reported per candidate. A unique claim "
            "match does not automatically prove a unique evidence-set match."
        ),
        "strict_majority_note": (
            "Majority is computed over matching primary input records "
            "for the exact claim ID and claim text. Interpret only after "
            "checking the candidate evidence-set associations."
        ),
    }

    with (OUTPUT_DIR / "audit_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print("\nPhase 6.4.11 initial audit completed.")
    print(f"Unique claim matches: {exact_match_count}")
    print(f"Multiple alternative records: {ambiguous_count}")
    print(f"Unmatched claim records: {unmatched_count}")
    print(f"Output directory: {OUTPUT_DIR}")
    print("\nNo corpus, labels, or verifier configuration was modified.")


if __name__ == "__main__":
    main()
