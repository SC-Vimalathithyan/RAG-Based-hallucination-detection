"""Extract page-title false-support cases with preserved source identity."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.phase6.phase6_4_11_alignment import (  # noqa: E402
    iter_jsonl,
    match_passages,
    normalize_label,
)


COMPARISON = (
    ROOT / "results" / "phase6" / "4_10_page_title_context"
    / "record_comparison.jsonl"
)
DIAGNOSTICS = (
    ROOT / "results" / "phase6" / "4_9_nli_passage_diagnostics"
    / "nli_passage_diagnostics.jsonl"
)
SCORES = (
    ROOT / "results" / "phase6" / "4_10_page_title_context"
    / "passage_scores.csv"
)
PRIMARY_INPUTS = (
    ROOT / "results" / "phase6" / "4_4"
    / "primary_verifier_inputs.jsonl"
)
OUTPUT_DIR = ROOT / "results" / "phase6" / "4_10_false_support_diagnostics"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def select_false_support_indices(
    comparisons: list[dict[str, Any]],
    diagnostics: list[dict[str, Any]],
) -> list[int]:
    """Select exact row-aligned diagnostics, not the first N same-claim rows."""
    if len(comparisons) != len(diagnostics):
        raise ValueError(
            "Comparison and diagnostic counts differ: "
            f"{len(comparisons)} != {len(diagnostics)}"
        )

    selected: list[int] = []
    for index, (comparison, diagnostic) in enumerate(
        zip(comparisons, diagnostics)
    ):
        identity_matches = (
            comparison.get("claim_id") == diagnostic.get("claim_id")
            and comparison.get("claim") == diagnostic.get("claim")
            and normalize_label(comparison.get("gold_label"))
            == normalize_label(
                diagnostic.get("gold_label", diagnostic.get("source_label"))
            )
        )
        if not identity_matches:
            raise ValueError(
                f"Comparison/diagnostic row identity mismatch at index {index}"
            )
        if (
            normalize_label(comparison.get("gold_label")) == "contradicted"
            and comparison.get("enriched_prediction") == "supported"
        ):
            selected.append(index)
    return selected


def _load_primary_inputs(
    selected: list[tuple[str, int]],
) -> dict[tuple[str, int], list[dict[str, Any]]]:
    wanted = set(selected)
    result: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for source in iter_jsonl(PRIMARY_INPUTS):
        index = source.get("evidence_set_index")
        if not isinstance(index, int) or isinstance(index, bool):
            continue
        key = (str(source.get("claim_id", "")), index)
        if key in wanted:
            result.setdefault(key, []).append(source)
    return result


def build_false_support_records(
    comparisons: list[dict[str, Any]],
    diagnostics: list[dict[str, Any]],
    score_rows: list[dict[str, Any]],
    primary_by_set: dict[tuple[str, int], list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Build enriched rows from exact aligned comparison/diagnostic indexes."""
    selected_indices = select_false_support_indices(comparisons, diagnostics)
    total_passages = sum(len(row.get("passages", [])) for row in diagnostics)
    if len(score_rows) != total_passages:
        raise ValueError(
            f"Passage score count mismatch: {len(score_rows)} != {total_passages}"
        )

    selected_set = set(selected_indices)
    score_cursor = 0
    output: list[dict[str, Any]] = []
    for index, diagnostic in enumerate(diagnostics):
        evidence_set_index = diagnostic.get("evidence_set_index")
        claim_id = str(diagnostic.get("claim_id", ""))
        if (
            not isinstance(evidence_set_index, int)
            or isinstance(evidence_set_index, bool)
            or evidence_set_index < 0
        ):
            raise ValueError(
                f"Diagnostic row {index} has invalid evidence_set_index"
            )

        passages_output: list[dict[str, Any]] = []
        for passage_index, passage in enumerate(diagnostic.get("passages", [])):
            if score_cursor >= len(score_rows):
                raise ValueError("Passage scores ended before diagnostics")
            score = score_rows[score_cursor]
            score_cursor += 1
            if (
                str(score.get("claim_id")) != claim_id
                or str(score.get("source_document_id"))
                != str(passage.get("source_document_id"))
            ):
                raise ValueError(
                    f"Passage score alignment mismatch at row {score_cursor}"
                )
            if index in selected_set:
                passages_output.append(
                    {
                        "passage_index": passage_index,
                        "source_document_id": passage["source_document_id"],
                        "document_id": passage.get("document_id"),
                        "sentence_index": passage.get("sentence_index"),
                        "page_title": score["page_title"],
                        "evidence_text": passage["text"],
                        "original_scores": {
                            "entailment": float(score["original_entailment"]),
                            "contradiction": float(
                                score["original_contradiction"]
                            ),
                            "neutral": float(score["original_neutral"]),
                        },
                        "page_title_context_scores": {
                            "entailment": float(score["enriched_entailment"]),
                            "contradiction": float(
                                score["enriched_contradiction"]
                            ),
                            "neutral": float(score["enriched_neutral"]),
                        },
                    }
                )

        if index not in selected_set:
            continue

        candidates = primary_by_set.get((claim_id, evidence_set_index), [])
        source = candidates[0] if len(candidates) == 1 else None
        if source is None:
            match_status = (
                "ambiguous_match" if len(candidates) > 1
                else "missing_source_record"
            )
            reason = (
                "multiple_primary_inputs_share_exact_identity"
                if len(candidates) > 1
                else "no_primary_input_for_exact_evidence_set"
            )
        elif (
            source.get("split") != "paper_dev"
            or source.get("input_type") != "primary_verifier"
            or source.get("claim") != diagnostic.get("claim")
            or normalize_label(source.get("source_label"))
            != normalize_label(diagnostic.get("gold_label"))
        ):
            match_status = "missing_source_record"
            reason = "primary_input_identity_or_label_mismatch"
        else:
            match_status, _, reason = match_passages(
                diagnostic.get("passages", []), source.get("evidence", [])
            )

        output.append(
            {
                "claim_id": claim_id,
                "source_record_id": (
                    source.get("source_record_id") if source is not None else None
                ),
                "evidence_set_index": evidence_set_index,
                "split": source.get("split") if source is not None else None,
                "input_type": (
                    source.get("input_type") if source is not None else None
                ),
                "claim": diagnostic["claim"],
                "gold_label": normalize_label(diagnostic["gold_label"]),
                "original_prediction": "unverifiable",
                "enriched_prediction": "supported",
                "diagnostic_record_index": index + 1,
                "passage_count": len(passages_output),
                "alignment_status": match_status,
                "alignment_reason": reason,
                "passages": passages_output,
            }
        )

    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Output directory; existing output is never overwritten.",
    )
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {args.output_dir}"
        )

    comparisons = read_jsonl(COMPARISON)
    diagnostics = read_jsonl(DIAGNOSTICS)
    score_rows: list[dict[str, Any]]
    with SCORES.open(encoding="utf-8-sig", newline="") as file:
        score_rows = list(csv.DictReader(file))
    selected_indices = select_false_support_indices(comparisons, diagnostics)
    selected_keys = [
        (
            str(diagnostics[index]["claim_id"]),
            diagnostics[index]["evidence_set_index"],
        )
        for index in selected_indices
    ]
    primary_by_set = _load_primary_inputs(selected_keys)
    records = build_false_support_records(
        comparisons, diagnostics, score_rows, primary_by_set
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "false_support_cases.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = {
        "diagnostic": "Page-title false-support analysis",
        "selected_false_support_records": len(records),
        "matched_records": sum(
            row["alignment_status"] == "exact_evidence_set_match"
            for row in records
        ),
        "unresolved_records": sum(
            row["alignment_status"] != "exact_evidence_set_match"
            for row in records
        ),
        "matched_passages": sum(row["passage_count"] for row in records),
        "selection_rule": (
            "False-support comparison rows joined to NLI diagnostics by "
            "validated row index; alternative rows are not selected by claim "
            "identity counts."
        ),
        "identity_fields_preserved": [
            "claim_id",
            "source_record_id",
            "evidence_set_index",
            "split",
            "input_type",
        ],
        "model_rerun": False,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
