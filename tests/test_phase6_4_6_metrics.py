
import pytest

from src.rag.fever_retrieval_metrics import (
    aggregate_by_label,
    aggregate_claim_metrics,
    calculate_claim_metrics,
    calculate_mean_latency,
)


def test_recall_precision_and_mrr():
    result = calculate_claim_metrics(
        retrieved_document_ids=["DOC-1", "DOC-3", "DOC-2"],
        alternatives=[["DOC-1", "DOC-2"]],
        top_k_values=[1, 3],
    )

    assert result["evidence_recall@1"] == pytest.approx(0.5)
    assert result["evidence_recall@3"] == pytest.approx(1.0)
    assert result["precision@1"] == pytest.approx(1.0)
    assert result["precision@3"] == pytest.approx(2 / 3)
    assert result["mrr"] == pytest.approx(1.0)


def test_mrr_uses_first_relevant_rank():
    result = calculate_claim_metrics(
        retrieved_document_ids=["DOC-X", "DOC-Y", "DOC-2"],
        alternatives=[["DOC-1", "DOC-2"]],
        top_k_values=[3],
    )

    assert result["mrr"] == pytest.approx(1 / 3)
    assert result["reciprocal_rank"] == 3


def test_alternative_sets_are_not_pooled():
    result = calculate_claim_metrics(
        retrieved_document_ids=["DOC-1", "DOC-3"],
        alternatives=[
            ["DOC-1", "DOC-2"],
            ["DOC-3", "DOC-4"],
        ],
        top_k_values=[1, 2],
    )

    assert result["alternative_set_success@1"] == 0
    assert result["alternative_set_success@2"] == 0


def test_alternative_set_success_when_one_complete_set_is_retrieved():
    result = calculate_claim_metrics(
        retrieved_document_ids=["DOC-1", "DOC-2", "DOC-5"],
        alternatives=[
            ["DOC-1", "DOC-2"],
            ["DOC-3", "DOC-4"],
        ],
        top_k_values=[1, 2, 3],
    )

    assert result["alternative_set_success@1"] == 0
    assert result["alternative_set_success@2"] == 1
    assert result["alternative_set_success@3"] == 1


def test_duplicate_gold_references_do_not_inflate_metrics():
    result = calculate_claim_metrics(
        retrieved_document_ids=["DOC-1", "DOC-2"],
        alternatives=[["DOC-1", "DOC-2", "DOC-2"]],
        top_k_values=[2],
    )

    assert result["gold_unique_documents"] == 2
    assert result["evidence_recall@2"] == pytest.approx(1.0)
    assert result["alternative_set_success@2"] == 1


def test_duplicate_retrieved_documents_are_removed():
    result = calculate_claim_metrics(
        retrieved_document_ids=["DOC-1", "DOC-1", "DOC-2"],
        alternatives=[["DOC-1", "DOC-2"]],
        top_k_values=[2],
    )

    assert result["retrieved_unique_documents"] == 2
    assert result["evidence_recall@2"] == pytest.approx(1.0)


def test_no_relevant_documents_returns_zero():
    result = calculate_claim_metrics(
        retrieved_document_ids=["DOC-X", "DOC-Y"],
        alternatives=[["DOC-1"]],
        top_k_values=[1, 3],
    )

    assert result["mrr"] == 0.0
    assert result["reciprocal_rank"] is None
    assert result["evidence_recall@3"] == 0.0
    assert result["alternative_set_success@3"] == 0


def test_macro_aggregation():
    results = [
        {
            "mrr": 1.0,
            "evidence_recall@3": 1.0,
            "precision@3": 1 / 3,
        },
        {
            "mrr": 0.5,
            "evidence_recall@3": 0.5,
            "precision@3": 2 / 3,
        },
    ]

    aggregated = aggregate_claim_metrics(results)

    assert aggregated["claim_count"] == 2
    assert aggregated["macro_mrr"] == pytest.approx(0.75)
    assert aggregated["macro_evidence_recall@3"] == pytest.approx(0.75)
    assert aggregated["macro_precision@3"] == pytest.approx(0.5)


def test_aggregate_by_label():
    results = [
        {"label": "SUPPORTS", "metrics": {"mrr": 1.0}},
        {"label": "SUPPORTS", "metrics": {"mrr": 0.5}},
        {"label": "REFUTES", "metrics": {"mrr": 0.25}},
    ]

    aggregated = aggregate_by_label(results)

    assert aggregated["SUPPORTS"]["claim_count"] == 2
    assert aggregated["SUPPORTS"]["macro_mrr"] == pytest.approx(0.75)
    assert aggregated["REFUTES"]["claim_count"] == 1
    assert aggregated["REFUTES"]["macro_mrr"] == pytest.approx(0.25)


def test_mean_latency():
    assert calculate_mean_latency([0.1, 0.2, 0.3]) == pytest.approx(0.2)


@pytest.mark.parametrize(
    "retrieved,alternatives,top_k",
    [
        ([], [], [1]),
        ([], [["DOC-1"]], []),
        ([], [["DOC-1"]], [0]),
        ([], [[]], [1]),
    ],
)
def test_invalid_metric_inputs_are_rejected(retrieved, alternatives, top_k):
    with pytest.raises(ValueError):
        calculate_claim_metrics(retrieved, alternatives, top_k)


def test_empty_aggregation_is_rejected():
    with pytest.raises(ValueError):
        aggregate_claim_metrics([])


def test_empty_latency_is_rejected():
    with pytest.raises(ValueError):
        calculate_mean_latency([])

def test_aggregate_claim_metrics_handles_missing_reciprocal_rank():
    results = [
        {
            "mrr": 0.0,
            "reciprocal_rank": None,
            "precision@1": 0.0,
        },
        {
            "mrr": 1.0,
            "reciprocal_rank": 1,
            "precision@1": 1.0,
        },
    ]

    aggregated = aggregate_claim_metrics(results)

    assert aggregated["claim_count"] == 2
    assert aggregated["macro_mrr"] == 0.5
    assert aggregated["macro_precision@1"] == 0.5