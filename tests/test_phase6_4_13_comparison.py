"""Synthetic tests for the saved-run comparison utility."""

from __future__ import annotations

import pytest

from scripts.phase6.compare_fever_end_to_end_runs import build_comparison


_COMMON_HASHES = {
    "corpus_sha256": "corpus",
    "provenance_sha256": "provenance",
    "gold_mapping_sha256": "gold",
    "retrieval_config_sha256": "retrieval-config",
    "phase4_config_sha256": "phase4-config",
}


def _row(
    claim_id: str,
    gold: str,
    prediction: str,
    *,
    retrieval_applicable: bool,
    hit: bool | None,
    complete_hits: tuple[int, int, int] = (0, 0, 0),
    any_hits: tuple[int, int, int] = (0, 0, 0),
) -> dict:
    return {
        "claim_id": claim_id,
        "claim": f"Claim text for {claim_id}.",
        "gold_label": gold,
        "prediction": prediction,
        "split": "paper_dev",
        "correct": gold == prediction,
        "retrieval_applicable": retrieval_applicable,
        "retrieval_hit_at_verifier_k": hit,
        "retrieval_metrics": {
            f"evidence_set_coverage@{k}": value
            for k, value in zip((1, 3, 5), complete_hits)
        }
        | {
            f"gold_reference_hit@{k}": value
            for k, value in zip((1, 3, 5), any_hits)
        },
        "retrieved_evidence": [],
        "verification_reason": "synthetic",
    }


def _summary() -> dict:
    return {"configuration": {"split": "paper_dev", **_COMMON_HASHES}}


def test_comparison_uses_matched_labels_and_separate_populations():
    tfidf = [
        _row(
            "FEVER:1",
            "supported",
            "supported",
            retrieval_applicable=True,
            hit=False,
            complete_hits=(0, 0, 0),
            any_hits=(0, 0, 0),
        ),
        _row(
            "FEVER:2",
            "contradicted",
            "unverifiable",
            retrieval_applicable=True,
            hit=True,
            complete_hits=(1, 1, 1),
            any_hits=(1, 1, 1),
        ),
        _row(
            "FEVER:3",
            "unverifiable",
            "unverifiable",
            retrieval_applicable=False,
            hit=None,
        ),
    ]
    embedding = [
        _row(
            "FEVER:1",
            "supported",
            "supported",
            retrieval_applicable=True,
            hit=True,
            complete_hits=(1, 1, 1),
            any_hits=(1, 1, 1),
        ),
        _row(
            "FEVER:2",
            "contradicted",
            "contradicted",
            retrieval_applicable=True,
            hit=False,
            complete_hits=(0, 0, 0),
            any_hits=(0, 0, 0),
        ),
        _row(
            "FEVER:3",
            "unverifiable",
            "unverifiable",
            retrieval_applicable=False,
            hit=None,
        ),
    ]

    summary, paired = build_comparison(
        _summary(),
        tfidf,
        _summary(),
        embedding,
    )

    assert summary["claim_count"] == 3
    assert summary["retrieval"]["tfidf"]["primary_claims"] == 2
    assert (
        summary["retrieval"]["tfidf"]["nei_claims_retrieval_not_applicable"]
        == 1
    )
    assert summary["retrieval"]["tfidf"]["retrieval_misses_at_5"] == 1
    assert (
        summary["retrieval"]["embedding"]["by_k"]["5"][
            "complete_alternative_hit_rate"
        ]
        == 0.5
    )
    assert summary["classification"]["tfidf"]["claim_count"] == 3
    assert paired[0]["embedding_complete_alternative_hit_at_5"] is True
    assert paired[2]["embedding_complete_alternative_hit_at_5"] is None


def test_comparison_rejects_misaligned_gold_labels():
    tfidf = [
        _row(
            "FEVER:1",
            "supported",
            "supported",
            retrieval_applicable=True,
            hit=True,
            complete_hits=(1, 1, 1),
            any_hits=(1, 1, 1),
        )
    ]
    embedding = [
        _row(
            "FEVER:1",
            "contradicted",
            "supported",
            retrieval_applicable=True,
            hit=True,
            complete_hits=(1, 1, 1),
            any_hits=(1, 1, 1),
        )
    ]

    with pytest.raises(ValueError, match="differ on gold_label"):
        build_comparison(_summary(), tfidf, _summary(), embedding)


def test_comparison_rejects_different_frozen_input_hashes():
    rows = [
        _row(
            "FEVER:1",
            "supported",
            "supported",
            retrieval_applicable=True,
            hit=True,
            complete_hits=(1, 1, 1),
            any_hits=(1, 1, 1),
        )
    ]
    different_summary = {
        "configuration": {
            "split": "paper_dev",
            **{**_COMMON_HASHES, "corpus_sha256": "other-corpus"},
        }
    }

    with pytest.raises(ValueError, match="common input corpus_sha256"):
        build_comparison(_summary(), rows, different_summary, rows)
