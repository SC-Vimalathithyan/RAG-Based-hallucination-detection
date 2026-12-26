"""Focused tests for exact Phase 6.4.11 source alignment."""

from __future__ import annotations

import unittest
from typing import Any

from scripts.phase6.analyze_page_title_false_support import (
    build_false_support_records,
)
from scripts.phase6.phase6_4_11_alignment import build_audit_records


def _passage(document_id: str, text: str) -> dict[str, Any]:
    return {
        "document_id": f"{document_id}_sentence_0",
        "source_document_id": document_id,
        "text": text,
    }


def _diagnostic(
    *,
    evidence_set_index: int | None = 0,
    gold_label: str = "contradicted",
    passages: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "claim_id": "FEVER:1",
        "claim": "A test claim.",
        "gold_label": gold_label,
        "passages": passages
        if passages is not None
        else [_passage("FEVER-WIKI:Page:0", "A relevant sentence.")],
    }
    if evidence_set_index is not None:
        row["evidence_set_index"] = evidence_set_index
    return row


def _source(
    *,
    evidence_set_index: int = 0,
    source_record_id: int = 1,
    source_label: str = "REFUTES",
    evidence: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "input_type": "primary_verifier",
        "claim_id": "FEVER:1",
        "source_record_id": source_record_id,
        "split": "paper_dev",
        "source_label": source_label,
        "claim": "A test claim.",
        "evidence_set_index": evidence_set_index,
        "evidence": evidence
        if evidence is not None
        else [
            {
                "evidence_document_id": "FEVER-WIKI:Page:0",
                "text": "A relevant sentence.\tlinked\tmetadata",
            }
        ],
    }


def _case(
    *,
    gold_label: str = "contradicted",
    passages: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "claim_id": "FEVER:1",
        "claim": "A test claim.",
        "gold_label": gold_label,
        "passages": passages
        if passages is not None
        else [
            {
                "source_document_id": "FEVER-WIKI:Page:0",
                "evidence_text": "A relevant sentence.",
            }
        ],
    }


def _comparison(gold_label: str = "contradicted") -> dict[str, Any]:
    return {
        "claim_id": "FEVER:1",
        "claim": "A test claim.",
        "gold_label": gold_label,
        "enriched_prediction": "supported",
    }


def _audit(
    diagnostics: list[dict[str, Any]],
    sources: list[dict[str, Any]],
    cases: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    comparisons = [_comparison(row["gold_label"]) for row in diagnostics]
    return build_audit_records(
        cases if cases is not None else [_case() for _ in diagnostics],
        comparisons,
        diagnostics,
        sources,
    )


class Phase6411AlignmentTests(unittest.TestCase):
    def test_exact_evidence_set_match(self) -> None:
        rows, summary = _audit([_diagnostic()], [_source()])
        self.assertEqual(rows[0]["match_status"], "exact_evidence_set_match")
        self.assertEqual(rows[0]["source_record_id"], 1)
        self.assertEqual(rows[0]["matched_passages"][0]["source_evidence_item_index"], 0)
        self.assertEqual(summary["exact_aligned_record_count"], 1)
        self.assertEqual(summary["unresolved_record_count"], 0)

    def test_multiple_alternatives_for_one_claim_use_exact_set_index(self) -> None:
        diagnostic = _diagnostic(evidence_set_index=1)
        set_zero = _source(
            evidence_set_index=0,
            source_record_id=10,
            evidence=[
                {
                    "evidence_document_id": "FEVER-WIKI:Other:0",
                    "text": "A different sentence.",
                }
            ],
        )
        set_one = _source(evidence_set_index=1, source_record_id=11)
        rows, _ = _audit([diagnostic], [set_zero, set_one])
        self.assertEqual(rows[0]["source_record_id"], 11)
        self.assertEqual(rows[0]["evidence_set_index"], 1)
        self.assertEqual(rows[0]["match_status"], "exact_evidence_set_match")

    def test_duplicate_diagnostic_records_are_ambiguous(self) -> None:
        diagnostics = [_diagnostic(), _diagnostic()]
        rows, summary = _audit(diagnostics, [_source()])
        self.assertEqual([row["match_status"] for row in rows], [
            "ambiguous_match",
            "ambiguous_match",
        ])
        self.assertEqual(summary["diagnostic_record_count"], 2)
        self.assertEqual(summary["unique_claim_count"], 1)
        self.assertEqual(summary["unresolved_record_count"], 2)

    def test_missing_evidence_set_identity_is_unresolved(self) -> None:
        rows, summary = _audit(
            [_diagnostic(evidence_set_index=None)], [_source()]
        )
        self.assertEqual(rows[0]["match_status"], "missing_source_record")
        self.assertIsNone(rows[0]["source_record_id"])
        self.assertEqual(summary["missing_source_record_count"], 1)

    def test_document_mismatch_is_reported(self) -> None:
        source = _source(
            evidence=[
                {
                    "evidence_document_id": "FEVER-WIKI:Different:0",
                    "text": "A relevant sentence.",
                }
            ]
        )
        rows, _ = _audit([_diagnostic()], [source])
        self.assertEqual(rows[0]["match_status"], "document_mismatch")
        self.assertEqual(rows[0]["evidence_match_status"], "document_mismatch")

    def test_passage_text_mismatch_is_reported_without_substring_match(self) -> None:
        source = _source(
            evidence=[
                {
                    "evidence_document_id": "FEVER-WIKI:Page:0",
                    "text": "A relevant sentence. Additional unsupported words.",
                }
            ]
        )
        rows, summary = _audit([_diagnostic()], [source])
        self.assertEqual(rows[0]["match_status"], "passage_text_mismatch")
        self.assertEqual(summary["passage_text_mismatch_count"], 1)

    def test_gold_label_disagreement_is_distinguished(self) -> None:
        rows, summary = _audit(
            [_diagnostic()], [_source(source_label="SUPPORTS")]
        )
        self.assertEqual(rows[0]["evidence_match_status"], "exact_evidence_set_match")
        self.assertEqual(rows[0]["match_status"], "label_disagreement")
        self.assertEqual(summary["label_disagreement_count"], 1)
        self.assertEqual(summary["unresolved_record_count"], 1)

    def test_multiple_source_records_for_exact_identity_are_unresolved(self) -> None:
        rows, summary = _audit(
            [_diagnostic()], [_source(), _source(source_record_id=2)]
        )
        self.assertEqual(rows[0]["match_status"], "ambiguous_match")
        self.assertEqual(summary["ambiguous_match_count"], 1)
        self.assertEqual(rows[0]["source_record_id"], None)

    def test_upstream_diagnostic_preserves_source_identity(self) -> None:
        diagnostic = _diagnostic()
        scores = [
            {
                "claim_id": "FEVER:1",
                "source_document_id": "FEVER-WIKI:Page:0",
                "page_title": "Page",
                "original_entailment": "0.1",
                "original_contradiction": "0.2",
                "original_neutral": "0.7",
                "enriched_entailment": "0.8",
                "enriched_contradiction": "0.1",
                "enriched_neutral": "0.1",
            }
        ]
        records = build_false_support_records(
            [_comparison()],
            [diagnostic],
            scores,
            {("FEVER:1", 0): [_source()]},
        )
        self.assertEqual(
            (
                records[0]["claim_id"],
                records[0]["source_record_id"],
                records[0]["evidence_set_index"],
                records[0]["split"],
                records[0]["input_type"],
            ),
            ("FEVER:1", 1, 0, "paper_dev", "primary_verifier"),
        )
        self.assertEqual(
            records[0]["alignment_status"], "exact_evidence_set_match"
        )


if __name__ == "__main__":
    unittest.main()
