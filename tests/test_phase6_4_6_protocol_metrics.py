
import pytest

from src.rag.fever_retrieval_protocol_metrics import (
    calculate_protocol_claim_metrics,
)


def test_any_gold_reference_hit_counts_as_recall_success():
    result = calculate_protocol_claim_metrics(
        retrieved_document_ids=["D1"],
        alternatives=[["D1", "D2"], ["D3", "D4"]],
        top_k_values=[1, 3, 5],
    )

    assert result["gold_reference_hit@1"] == 1
    assert result["gold_reference_hit@3"] == 1
    assert result["evidence_set_coverage@1"] == 0


def test_evidence_set_coverage_requires_one_complete_alternative():
    result = calculate_protocol_claim_metrics(
        retrieved_document_ids=["D1", "D2", "D5"],
        alternatives=[["D1", "D2"], ["D3", "D4"]],
        top_k_values=[1, 3, 5],
    )

    assert result["gold_reference_hit@1"] == 1
    assert result["evidence_set_coverage@1"] == 0
    assert result["evidence_set_coverage@3"] == 1
    assert result["evidence_set_coverage@3"] == 1


def test_alternatives_are_not_pooled():
    result = calculate_protocol_claim_metrics(
        retrieved_document_ids=["D1", "D4"],
        alternatives=[["D1", "D2"], ["D3", "D4"]],
        top_k_values=[1, 3, 5],
    )

    assert result["gold_reference_hit@3"] == 1
    assert result["evidence_set_coverage@3"] == 0


def test_duplicate_gold_references_do_not_inflate_counts():
    result = calculate_protocol_claim_metrics(
        retrieved_document_ids=["D1", "D2"],
        alternatives=[["D1", "D2", "D2"]],
        top_k_values=[1, 3, 5],
    )

    assert result["gold_reference_count"] == 2
    assert result["retrieved_gold_reference_count"] == 2
    assert result["evidence_set_coverage@3"] == 1


def test_duplicate_retrieved_ids_are_removed():
    result = calculate_protocol_claim_metrics(
        retrieved_document_ids=["D1", "D1", "D2"],
        alternatives=[["D1", "D2"]],
        top_k_values=[1, 3, 5],
    )

    assert result["retrieved_unique_documents"] == 2
    assert result["gold_reference_hit@3"] == 1
    assert result["evidence_set_coverage@3"] == 1


def test_no_gold_reference_hit_returns_zero():
    result = calculate_protocol_claim_metrics(
        retrieved_document_ids=["DX", "DY"],
        alternatives=[["D1", "D2"]],
        top_k_values=[1, 3, 5],
    )

    assert result["gold_reference_hit@1"] == 0
    assert result["gold_reference_hit@3"] == 0
    assert result["evidence_set_coverage@5"] == 0


def test_empty_nei_evidence_returns_not_applicable():
    result = calculate_protocol_claim_metrics(
        retrieved_document_ids=["D1", "D2"],
        alternatives=[],
        top_k_values=[1, 3, 5],
        label="NOT ENOUGH INFO",
    )

    assert result["gold_reference_count"] == 0
    assert result["retrieval_applicable"] is False
    assert result["gold_reference_hit@1"] is None
    assert result["evidence_set_coverage@1"] is None


def test_empty_evidence_is_rejected_for_supported_claim():
    with pytest.raises(ValueError):
        calculate_protocol_claim_metrics(
            retrieved_document_ids=["D1"],
            alternatives=[],
            top_k_values=[1, 3, 5],
            label="SUPPORTS",
        )


def test_invalid_empty_alternative_is_rejected():
    with pytest.raises(ValueError):
        calculate_protocol_claim_metrics(
            retrieved_document_ids=["D1"],
            alternatives=[["D1"], []],
            top_k_values=[1, 3, 5],
            label="SUPPORTS",
        )


def test_only_protocol_k_values_are_accepted():
    with pytest.raises(ValueError):
        calculate_protocol_claim_metrics(
            retrieved_document_ids=["D1"],
            alternatives=[["D1"]],
            top_k_values=[1, 10],
            label="SUPPORTS",
        )


