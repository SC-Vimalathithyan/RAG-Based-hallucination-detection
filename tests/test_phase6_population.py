"""Focused tests for applying Phase 6.4.3 manifests to evaluation paths."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.rag.fever_retrieval_evaluation import (
    EvaluationClaim,
    EvidenceAlternative,
)
from src.rag.phase6_eligibility import (
    filter_retrieval_claims,
    filter_saved_claim_rows,
    filter_verifier_evaluation_inputs,
    load_phase6_population,
)
from scripts.phase6.run_fever_verifier_evaluation import run_one, strict_majority


def _primary(
    example_id: str,
    source_record_id: int,
    split: str,
    claim: str,
    evidence_sets: list[list[list[Any]]],
) -> dict[str, Any]:
    return {
        "example_id": example_id,
        "source_record_id": source_record_id,
        "split": split,
        "source_label": "SUPPORTS",
        "claim": claim,
        "normalized_claim": claim.casefold(),
        "evidence_sets": evidence_sets,
        "set_classifications": ["complete"] * len(evidence_sets),
    }


def _write_manifests(directory: Path) -> Path:
    directory.mkdir()
    primary = [
        _primary(
            "FEVER:1",
            1,
            "train",
            "Retained duplicate claim.",
            [[[1, 2, "TrainPage", 0]]],
        ),
        _primary(
            "FEVER:2",
            2,
            "paper_dev",
            "Retained duplicate claim.",
            [[[2, 3, "DuplicatePage", 0]]],
        ),
        _primary(
            "FEVER:5",
            5,
            "paper_dev",
            "Eligible development claim.",
            [
                [[5, 6, "EligiblePage", 0]],
                [[5, 7, "EligiblePage", 1]],
            ],
        ),
    ]
    nei = [
        {
            "example_id": "FEVER:4",
            "source_record_id": 4,
            "split": "paper_dev",
            "source_label": "NOT ENOUGH INFO",
            "claim": "No annotated evidence.",
            "normalized_claim": "no annotated evidence.",
            "evidence_sets": [],
            "set_classifications": ["empty_annotation"],
            "retrieval_recall": "not_applicable",
            "evidence_coverage": "not_applicable",
        }
    ]
    incomplete = [
        {
            **_primary(
                "FEVER:3",
                3,
                "paper_dev",
                "Incomplete claim.",
                [[[3, 4, "PartialPage", 0]]],
            ),
            "set_classifications": ["partial"],
            "exclusion_reason": "no_complete_alternative",
            "all_set_classifications": ["partial"],
            "details": ["one source reference was not recovered"],
        }
    ]
    duplicate = [
        {
            "excluded_example_id": "FEVER:2",
            "excluded_source_record_id": 2,
            "retained_example_id": "FEVER:1",
            "retained_source_record_id": 1,
            "original_split": "paper_dev",
            "retained_split": "train",
            "original_label": "SUPPORTS",
            "normalized_claim": "retained duplicate claim.",
            "reason": "development_duplicate_of_training",
        }
    ]
    for name, records in (
        ("primary_verifier_eligible.json", primary),
        ("nei_verifier_only_eligible.json", nei),
        ("incomplete_evidence_exclusions.json", incomplete),
        ("duplicate_claim_exclusions.json", duplicate),
    ):
        (directory / name).write_text(
            json.dumps({"schema_version": 1, "records": records}),
            encoding="utf-8",
        )
    return directory


def _input_row(record: dict[str, Any], set_index: int) -> dict[str, Any]:
    evidence = []
    for item_index, reference in enumerate(record["evidence_sets"][set_index]):
        evidence.append(
            {
                "source_record_id": record["source_record_id"],
                "source_claim_id": record["example_id"],
                "evidence_set_index": set_index,
                "evidence_item_index": item_index,
                "source_reference": reference,
                "text": "gold evidence sentence",
                "evidence_document_id": f"FEVER-WIKI:{reference[2]}:{reference[3]}",
            }
        )
    return {
        "input_type": "primary_verifier",
        "claim_id": record["example_id"],
        "source_record_id": record["source_record_id"],
        "split": record["split"],
        "source_label": record["source_label"],
        "claim": record["claim"],
        "evidence_set_index": set_index,
        "evidence": evidence,
        "retrieval_metrics": "not_applicable_gold_evidence_supplied",
    }


def _evaluation_claim(record: dict[str, Any]) -> EvaluationClaim:
    return EvaluationClaim(
        claim_id=record["example_id"],
        claim=record["claim"],
        split=record["split"],
        label=record["source_label"],
        source_record_id=record["source_record_id"],
        alternatives=tuple(
            EvidenceAlternative(index, tuple(f"DOC-{index}-{item}" for item in range(len(refs))))
            for index, refs in enumerate(record["evidence_sets"])
        ),
    )


def test_manifest_counts_separate_eligible_duplicate_and_incomplete(tmp_path):
    population = load_phase6_population(_write_manifests(tmp_path / "manifests"))
    counts = population.counts_for_split("paper_dev")

    assert counts == {
        "primary_manifest_eligible_claims": 2,
        "primary_duplicate_excluded_claims": 1,
        "primary_evaluation_claims": 1,
        "nei_manifest_eligible_claims": 1,
        "nei_duplicate_excluded_claims": 0,
        "nei_verifier_only_claims": 1,
        "nei_retrieval_not_applicable_claims": 1,
        "incomplete_evidence_excluded_claims": 1,
        "duplicate_exclusions_in_split": 1,
    }


def test_verifier_filters_duplicates_and_incomplete_but_preserves_gold_inputs(
    tmp_path,
):
    manifest_dir = _write_manifests(tmp_path / "manifests")
    population = load_phase6_population(manifest_dir)
    primary_records = population.primary_by_id
    incomplete_record = population.incomplete_by_id["FEVER:3"]
    nei_record = population.nei_by_id["FEVER:4"]
    original_rows = [
        _input_row(primary_records["FEVER:2"], 0),
        _input_row(primary_records["FEVER:5"], 0),
        _input_row(primary_records["FEVER:5"], 1),
        _input_row(incomplete_record, 0),
    ]
    nei_rows = [
        {
            "input_type": "nei_verifier_only",
            "claim_id": nei_record["example_id"],
            "source_record_id": nei_record["source_record_id"],
            "split": nei_record["split"],
            "source_label": nei_record["source_label"],
            "claim": nei_record["claim"],
            "evidence": [],
            "retrieval_recall": "not_applicable",
            "evidence_coverage": "not_applicable",
        }
    ]

    primary, nei, report = filter_verifier_evaluation_inputs(
        original_rows,
        nei_rows,
        population,
        "paper_dev",
    )

    assert [row["claim_id"] for row in primary] == ["FEVER:5", "FEVER:5"]
    assert primary[0]["evidence"] == original_rows[1]["evidence"]
    assert [row["source_reference"] for row in primary[1]["evidence"]] == [
        [5, 7, "EligiblePage", 1]
    ]
    assert [row["claim_id"] for row in nei] == ["FEVER:4"]
    assert report["duplicate_excluded_primary_alternative_inputs"] == 1
    assert report["incomplete_evidence_input_alternatives_excluded"] == 1
    assert report["incomplete_evidence_excluded_claims"] == 1


def test_retrieval_verifier_and_saved_rankings_share_retained_ids(tmp_path):
    population = load_phase6_population(_write_manifests(tmp_path / "manifests"))
    records = population.primary_by_id
    retrieval_claims = [
        _evaluation_claim(records[example_id])
        for example_id in ("FEVER:1", "FEVER:2", "FEVER:5")
    ]
    retrieval_claims.append(
        _evaluation_claim(population.incomplete_by_id["FEVER:3"])
    )
    filtered_claims = filter_retrieval_claims(retrieval_claims, population)
    paper_dev_ids = {
        claim.claim_id for claim in filtered_claims
        if claim.split == "paper_dev"
    }

    expected_verifier_rows = [
        _input_row(records["FEVER:5"], 0),
        _input_row(records["FEVER:5"], 1),
    ]
    verifier_primary, _, _ = filter_verifier_evaluation_inputs(
        expected_verifier_rows,
        [
            {
                "input_type": "nei_verifier_only",
                "claim_id": "FEVER:4",
                "source_record_id": 4,
                "split": "paper_dev",
                "source_label": "NOT ENOUGH INFO",
                "claim": "No annotated evidence.",
                "evidence": [],
                "retrieval_recall": "not_applicable",
                "evidence_coverage": "not_applicable",
            }
        ],
        population,
        "paper_dev",
    )
    verifier_ids = {row["claim_id"] for row in verifier_primary}

    saved_rankings, report = filter_saved_claim_rows(
        {
            "FEVER:2": {"split": "paper_dev", "label": "SUPPORTS"},
            "FEVER:3": {"split": "paper_dev", "label": "SUPPORTS"},
            "FEVER:5": {"split": "paper_dev", "label": "SUPPORTS"},
        },
        paper_dev_ids,
        population,
        "paper_dev",
    )

    assert paper_dev_ids == verifier_ids == set(saved_rankings) == {"FEVER:5"}
    assert report["duplicate_exclusion_rows_removed"] == 1
    assert report["incomplete_exclusion_rows_removed"] == 1
    assert report["eligible_ranking_rows_evaluated"] == 1


def test_unapproved_saved_ranking_record_fails(tmp_path):
    population = load_phase6_population(_write_manifests(tmp_path / "manifests"))
    with pytest.raises(ValueError, match="unapproved examples"):
        filter_saved_claim_rows(
            {
                "FEVER:999": {"split": "paper_dev", "label": "SUPPORTS"},
            },
            {"FEVER:5"},
            population,
            "paper_dev",
        )


def test_verifier_only_runner_receives_gold_evidence_unchanged(tmp_path):
    population = load_phase6_population(_write_manifests(tmp_path / "manifests"))
    record = _input_row(population.primary_by_id["FEVER:5"], 0)

    class Baseline:
        received_evidence = None

        def verify(self, claim, evidence):
            self.received_evidence = evidence
            return {
                "prediction": "supported",
                "confidence": 0.9,
                "probabilities": {"supported": 0.9},
            }

    class Phase4:
        received_contexts = None

        def verify_answer(self, answer, contexts, claims):
            self.received_contexts = contexts
            return [
                {
                    "verdict": "supported",
                    "semantic_similarity": 0.9,
                    "max_entailment_score": 0.9,
                    "max_contradiction_score": 0.05,
                    "max_neutral_score": 0.05,
                    "evidence_conflict": False,
                    "verification_reason": "test stub",
                }
            ]

    baseline = Baseline()
    phase4 = Phase4()
    run_one(record, baseline, phase4)

    assert baseline.received_evidence == "gold evidence sentence"
    assert phase4.received_contexts == [
        {
            "document_id": "FEVER-WIKI:EligiblePage:0",
            "text": "gold evidence sentence",
        }
    ]


def test_strict_majority_policy_is_unchanged():
    assert strict_majority(["supported", "supported", "contradicted"]) == "supported"
    assert strict_majority(["supported", "contradicted"]) == "unverifiable"
