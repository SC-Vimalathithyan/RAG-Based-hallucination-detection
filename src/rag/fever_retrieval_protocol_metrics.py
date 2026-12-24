
"""Protocol-compliant retrieval metrics for FEVER evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


PROTOCOL_TOP_K_VALUES = (1, 3, 5)
VALID_LABELS = {"SUPPORTS", "REFUTES", "NOT ENOUGH INFO"}


def _unique_preserving_order(values: Sequence[str]) -> list[str]:
    """Remove duplicate document IDs while preserving ranking order."""
    return list(dict.fromkeys(values))


def calculate_protocol_claim_metrics(
    retrieved_document_ids: Sequence[str],
    alternatives: Sequence[Sequence[str]],
    top_k_values: Sequence[int] = PROTOCOL_TOP_K_VALUES,
    label: str = "SUPPORTS",
) -> dict[str, Any]:
    """Calculate claim-level Recall@K and evidence-set coverage@K.

    Recall@K is successful when at least one gold reference from any
    valid alternative evidence set appears in the top K results.

    Evidence-set coverage@K is successful when every reference in at
    least one complete alternative evidence set appears in the top K.

    NEI claims have no gold evidence and receive N/A (None) for both
    retrieval metrics.
    """
    if label not in VALID_LABELS:
        raise ValueError(f"Unsupported FEVER label: {label!r}")

    if not top_k_values:
        raise ValueError("At least one top-K value is required")

    if any(
        not isinstance(k, int) or isinstance(k, bool) or k < 1
        for k in top_k_values
    ):
        raise ValueError("Every top-K value must be a positive integer")

    if set(top_k_values) != set(PROTOCOL_TOP_K_VALUES):
        raise ValueError(
            f"Protocol top-K values must be {PROTOCOL_TOP_K_VALUES}"
        )

    retrieved = _unique_preserving_order(retrieved_document_ids)

    if label == "NOT ENOUGH INFO":
        if alternatives:
            raise ValueError("NEI claims must not contain gold evidence alternatives")

        result: dict[str, Any] = {
            "retrieved_unique_documents": len(retrieved),
            "gold_reference_count": 0,
            "alternative_count": 0,
            "retrieved_gold_reference_count": 0,
            "retrieval_applicable": False,
        }

        for k in PROTOCOL_TOP_K_VALUES:
            result[f"gold_reference_hit@{k}"] = None
            result[f"evidence_set_coverage@{k}"] = None

        return result

    if not alternatives:
        raise ValueError(
            "Supported or refuted claims require evidence alternatives"
        )

    gold_alternatives = [
        set(_unique_preserving_order(alternative))
        for alternative in alternatives
    ]

    if any(not alternative for alternative in gold_alternatives):
        raise ValueError("Evidence alternatives must not be empty")

    all_gold_ids = set().union(*gold_alternatives)
    retrieved_gold_ids = set(retrieved) & all_gold_ids

    result = {
        "retrieved_unique_documents": len(retrieved),
        "gold_reference_count": len(all_gold_ids),
        "alternative_count": len(gold_alternatives),
        "retrieved_gold_reference_count": len(retrieved_gold_ids),
        "retrieval_applicable": True,
    }

    for k in PROTOCOL_TOP_K_VALUES:
        top_k_ids = set(retrieved[:k])

        result[f"gold_reference_hit@{k}"] = int(
            bool(top_k_ids & all_gold_ids)
        )

        result[f"evidence_set_coverage@{k}"] = int(
            any(
                alternative.issubset(top_k_ids)
                for alternative in gold_alternatives
            )
        )

    return result
