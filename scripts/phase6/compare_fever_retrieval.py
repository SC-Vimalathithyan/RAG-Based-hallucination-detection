
"""Compare saved FEVER development retrieval experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "phase6" / "4_6"
OUTPUT_PATH = RESULTS_DIR / "retrieval_comparison.json"

RETRIEVERS = ("tfidf", "embedding")
SPLIT = "paper_dev"


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required result file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _compare_metrics(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    """Compare retrieval quality metrics where higher is better."""

    quality_metrics = [
        "macro_mrr",
        "macro_evidence_recall@1",
        "macro_evidence_recall@3",
        "macro_evidence_recall@5",
        "macro_evidence_recall@10",
        "macro_evidence_recall@20",
        "macro_precision@1",
        "macro_precision@3",
        "macro_precision@5",
        "macro_precision@10",
        "macro_precision@20",
        "macro_alternative_set_success@1",
        "macro_alternative_set_success@3",
        "macro_alternative_set_success@5",
        "macro_alternative_set_success@10",
        "macro_alternative_set_success@20",
    ]

    comparison = {}

    for metric in quality_metrics:
        baseline_value = baseline[metric]
        candidate_value = candidate[metric]

        absolute_difference = candidate_value - baseline_value

        relative_improvement = (
            absolute_difference / abs(baseline_value) * 100
            if baseline_value != 0
            else None
        )

        comparison[metric] = {
            "tfidf": baseline_value,
            "embedding": candidate_value,
            "absolute_difference": absolute_difference,
            "relative_improvement_percent": relative_improvement,
        }

    return comparison
def _compare_descriptive_statistics(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    """Compare descriptive counts without treating them as quality metrics."""

    descriptive_metrics = [
        "macro_gold_unique_documents",
        "macro_retrieved_unique_documents",
    ]

    comparison = {}

    for metric in descriptive_metrics:
        baseline_value = baseline[metric]
        candidate_value = candidate[metric]

        comparison[metric] = {
            "tfidf": baseline_value,
            "embedding": candidate_value,
            "absolute_difference": candidate_value - baseline_value,
        }

    return comparison

def _compare_latency(
    tfidf_summary: dict[str, Any],
    embedding_summary: dict[str, Any],
) -> dict[str, Any]:
    tfidf_latency = tfidf_summary["mean_retrieval_latency_seconds"]
    embedding_latency = embedding_summary["mean_retrieval_latency_seconds"]

    difference = embedding_latency - tfidf_latency

    return {
        "tfidf_mean_seconds": tfidf_latency,
        "embedding_mean_seconds": embedding_latency,
        "absolute_difference_seconds": difference,
        "embedding_slower_percent": (
            difference / tfidf_latency * 100
            if tfidf_latency > 0
            else None
        ),
    }


def build_comparison() -> dict[str, Any]:
    summaries = {
        name: _read_json(
            RESULTS_DIR / name / SPLIT / "summary.json"
        )
        for name in RETRIEVERS
    }

    tfidf = summaries["tfidf"]
    embedding = summaries["embedding"]

    if tfidf["claim_count"] != embedding["claim_count"]:
        raise ValueError("Retriever claim counts do not match")

    experiment_summary_path = RESULTS_DIR / "experiment_summary.json"
    initialization_time = None

    if experiment_summary_path.is_file():
        experiment_summary = _read_json(experiment_summary_path)
        initialization_time = (
            experiment_summary
            .get("experiments", {})
            .get("embedding", {})
            .get("initialization_time_seconds")
        )

    result = {
        "experiment": "FEVER retrieval comparison",
        "evaluation_stage": "development",
        "development_only": True,
        "split": SPLIT,
        "claim_count": tfidf["claim_count"],
        "retrievers": list(RETRIEVERS),
        "overall": _compare_metrics(
            tfidf["overall"],
            embedding["overall"],
        ),
        "by_label": {
            label: _compare_metrics(
                tfidf["by_label"][label],
                embedding["by_label"][label],
            )
            for label in ("SUPPORTS", "REFUTES")
        },
                "descriptive_statistics": {
            "overall": _compare_descriptive_statistics(
                tfidf["overall"],
                embedding["overall"],
            ),
            "by_label": {
                label: _compare_descriptive_statistics(
                    tfidf["by_label"][label],
                    embedding["by_label"][label],
                )
                for label in ("SUPPORTS", "REFUTES")
            },
        },
        "latency": _compare_latency(tfidf, embedding),
        "initialization": {
            "tfidf_seconds": None,
            "embedding_seconds": initialization_time,
            "note": (
                "TF-IDF initialization time was not preserved in the "
                "individual summary. Embedding initialization time is "
                "available from the current experiment summary, if present."
            ),
        },
        "protocol": {
            "gold_evidence_used_for_retrieval": False,
            "corpus_modified": False,
            "top_k_values": [1, 3, 5, 10, 20],
            "comparison_basis": "Same development claims and frozen corpus",
        },
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)

    return result


if __name__ == "__main__":
    comparison = build_comparison()
    print(json.dumps(comparison, indent=2))
    print(f"\nSaved comparison report: {OUTPUT_PATH}")
