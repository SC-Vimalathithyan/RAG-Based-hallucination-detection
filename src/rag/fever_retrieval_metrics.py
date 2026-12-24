
"""Metrics for FEVER evidence retrieval evaluation."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from statistics import mean
from typing import Any


def _unique_preserving_order(values: Iterable[str]) -> list[str]:
    """Remove duplicates while preserving the original order."""
    return list(dict.fromkeys(values))


def calculate_claim_metrics(
    retrieved_document_ids: Sequence[str],
    alternatives: Sequence[Sequence[str]],
    top_k_values: Sequence[int] = (1, 3, 5, 10, 20),
) -> dict[str, Any]:
    """Calculate evidence retrieval metrics for one claim.

    Duplicate retrieved IDs and duplicate gold references are normalized.
    Alternative evidence sets remain separate and are never pooled.
    """
    if not alternatives:
        raise ValueError("At least one evidence alternative is required")

    if not top_k_values:
        raise ValueError("At least one top-K value is required")

    if any(
        not isinstance(k, int) or isinstance(k, bool) or k < 1
        for k in top_k_values
    ):
        raise ValueError("Every top-K value must be a positive integer")

    retrieved = _unique_preserving_order(retrieved_document_ids)
    gold_alternatives = [
        set(_unique_preserving_order(alternative))
        for alternative in alternatives
    ]

    if any(not alternative for alternative in gold_alternatives):
        raise ValueError("Evidence alternatives must not be empty")

    all_gold_ids = set().union(*gold_alternatives)
    first_relevant_rank = next(
        (
            rank
            for rank, document_id in enumerate(retrieved, start=1)
            if document_id in all_gold_ids
        ),
        None,
    )

    metrics: dict[str, Any] = {
        "gold_unique_documents": len(all_gold_ids),
        "retrieved_unique_documents": len(retrieved),
        "mrr": (
            1.0 / first_relevant_rank
            if first_relevant_rank is not None
            else 0.0
        ),
        "reciprocal_rank": first_relevant_rank,
    }

    for k in sorted(set(top_k_values)):
        top_k = retrieved[:k]
        top_k_set = set(top_k)

        relevant_count = len(top_k_set & all_gold_ids)

        metrics[f"evidence_recall@{k}"] = (
            relevant_count / len(all_gold_ids)
        )

        metrics[f"precision@{k}"] = relevant_count / k

        metrics[f"alternative_set_success@{k}"] = int(
            any(alternative.issubset(top_k_set)
                for alternative in gold_alternatives)
        )

    return metrics


def aggregate_claim_metrics(
    claim_results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Macro-average numeric claim metrics."""
    if not claim_results:
        raise ValueError("Cannot aggregate an empty claim result collection")

    metric_names = [
    key
    for key, value in claim_results[0].items()
    if key != "reciprocal_rank"
    and isinstance(value, (int, float))
    and not isinstance(value, bool)
]

    aggregated: dict[str, Any] = {
        "claim_count": len(claim_results),
    }

    for metric_name in metric_names:
        values = [
            float(result[metric_name])
            for result in claim_results
            if metric_name in result
        ]

        if len(values) != len(claim_results):
            raise ValueError(
                f"Inconsistent metric field: {metric_name}"
            )

        aggregated[f"macro_{metric_name}"] = mean(values)

    return aggregated


def aggregate_by_label(
    claim_results: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Aggregate claim metrics separately for SUPPORTS and REFUTES."""
    grouped: dict[str, list[dict[str, Any]]] = {
        "SUPPORTS": [],
        "REFUTES": [],
    }

    for result in claim_results:
        label = result.get("label")

        if label not in grouped:
            raise ValueError(f"Unsupported claim label: {label!r}")

        grouped[label].append(result["metrics"])

    return {
        label: aggregate_claim_metrics(results)
        for label, results in grouped.items()
        if results
    }


def calculate_mean_latency(latencies_seconds: Sequence[float]) -> float:
    """Calculate mean retrieval latency in seconds."""
    if not latencies_seconds:
        raise ValueError("At least one latency measurement is required")

    if any(
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or value < 0
        for value in latencies_seconds
    ):
        raise ValueError("Latency values must be non-negative numbers")

    return mean(latencies_seconds)
