
"""Paired statistical analysis for protocol-level FEVER retrieval metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .fever_retrieval_statistics import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_PERMUTATION_RESAMPLES,
    DEFAULT_RANDOM_SEED,
    exact_mcnemar_test,
    holm_adjust,
    paired_bootstrap_confidence_interval,
    paired_effect_size,
    paired_permutation_test,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "phase6"
    / "4_6_clean_sentence_text"
    / "protocol_metrics"
)

DEFAULT_OUTPUT_DIR = DEFAULT_INPUT_DIR / "statistical_analysis"

METRICS = (
    "recall@1",
    "recall@3",
    "recall@5",
    "evidence_set_coverage@1",
    "evidence_set_coverage@3",
    "evidence_set_coverage@5",
)

LABELS = ("REFUTES", "SUPPORTS")


def _load_and_align(
    input_directory: Path,
) -> pd.DataFrame:
    """Load and pair TF-IDF and embedding protocol results by claim ID."""

    tfidf_path = input_directory / "tfidf_claim_results.csv"
    embedding_path = input_directory / "embedding_claim_results.csv"

    if not tfidf_path.is_file():
        raise FileNotFoundError(tfidf_path)

    if not embedding_path.is_file():
        raise FileNotFoundError(embedding_path)

    tfidf = pd.read_csv(tfidf_path)
    embedding = pd.read_csv(embedding_path)

    required = {"claim_id", "split", "label", *METRICS}

    for name, frame in (
        ("TF-IDF", tfidf),
        ("Embedding", embedding),
    ):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(
                f"{name} results missing columns: {sorted(missing)}"
            )

        if frame["claim_id"].duplicated().any():
            raise ValueError(f"{name} contains duplicate claim IDs")

        if set(frame["split"].unique()) != {"paper_dev"}:
            raise ValueError(f"{name} contains unexpected split values")

    if set(tfidf["claim_id"]) != set(embedding["claim_id"]):
        raise ValueError("TF-IDF and embedding claim IDs do not match")

    tfidf = tfidf.sort_values("claim_id").reset_index(drop=True)
    embedding = embedding.sort_values("claim_id").reset_index(drop=True)

    if not tfidf["claim_id"].equals(embedding["claim_id"]):
        raise ValueError("Claim alignment failed")

    if not tfidf["label"].equals(embedding["label"]):
        raise ValueError("Labels differ between retrievers")

    if not tfidf["split"].equals(embedding["split"]):
        raise ValueError("Splits differ between retrievers")

    aligned = pd.DataFrame({
        "claim_id": tfidf["claim_id"],
        "label": tfidf["label"],
    })

    for metric in METRICS:
        aligned[f"{metric}_tfidf"] = pd.to_numeric(
            tfidf[metric], errors="raise"
        )
        aligned[f"{metric}_embedding"] = pd.to_numeric(
            embedding[metric], errors="raise"
        )

    values = aligned[
        [
            f"{metric}_{retriever}"
            for metric in METRICS
            for retriever in ("tfidf", "embedding")
        ]
    ].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Metric data contains non-finite values")

    if not np.isin(values, [0.0, 1.0]).all():
        raise ValueError("Protocol metrics must contain only 0 and 1")

    return aligned


def _analyze_group(
    frame: pd.DataFrame,
    *,
    bootstrap_resamples: int,
    permutation_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Analyze all six paired binary metrics."""

    results: dict[str, Any] = {
        "claim_count": int(len(frame)),
        "metrics": {},
    }

    mcnemar_p_values: dict[str, float] = {}
    permutation_p_values: dict[str, float] = {}

    for index, metric in enumerate(METRICS):
        baseline = frame[f"{metric}_tfidf"].to_numpy(dtype=float)
        candidate = frame[f"{metric}_embedding"].to_numpy(dtype=float)

        baseline_binary = baseline.astype(int)
        candidate_binary = candidate.astype(int)

        metric_seed = seed + index

        mcnemar = exact_mcnemar_test(
            baseline_binary,
            candidate_binary,
        )

        bootstrap = paired_bootstrap_confidence_interval(
            baseline_binary,
            candidate_binary,
            resamples=bootstrap_resamples,
            seed=metric_seed,
        )

        permutation = paired_permutation_test(
            baseline_binary,
            candidate_binary,
            resamples=permutation_resamples,
            seed=metric_seed,
        )

        effect_size = paired_effect_size(
            baseline_binary,
            candidate_binary,
        )

        results["metrics"][metric] = {
            "baseline_success_rate": float(baseline.mean()),
            "candidate_success_rate": float(candidate.mean()),
            "success_rate_difference": float(
                candidate.mean() - baseline.mean()
            ),
            "improvement_percentage_points": float(
                (candidate.mean() - baseline.mean()) * 100
            ),
            "mcnemar": mcnemar,
            "bootstrap": bootstrap,
            "permutation": permutation,
            "effect_size": effect_size,
        }

        mcnemar_p_values[metric] = mcnemar["p_value"]
        permutation_p_values[metric] = permutation["p_value"]

    results["holm_adjusted_mcnemar_p_values"] = holm_adjust(
        mcnemar_p_values
    )

    results["holm_adjusted_permutation_p_values"] = holm_adjust(
        permutation_p_values
    )

    return results


def run_protocol_statistical_analysis(
    *,
    input_directory: str | Path = DEFAULT_INPUT_DIR,
    output_directory: str | Path = DEFAULT_OUTPUT_DIR,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    permutation_resamples: int = DEFAULT_PERMUTATION_RESAMPLES,
    seed: int = DEFAULT_RANDOM_SEED,
) -> dict[str, Any]:
    """Run paired statistical analysis without rerunning retrievers."""

    input_path = Path(input_directory)
    output_path = Path(output_directory)

    if bootstrap_resamples < 1 or permutation_resamples < 1:
        raise ValueError("Resample counts must be positive")

    aligned = _load_and_align(input_path)

    overall = _analyze_group(
        aligned,
        bootstrap_resamples=bootstrap_resamples,
        permutation_resamples=permutation_resamples,
        seed=seed,
    )

    by_label: dict[str, Any] = {}

    for index, label in enumerate(LABELS):
        group = aligned[aligned["label"] == label]

        if group.empty:
            raise ValueError(f"No claims found for label {label}")

        by_label[label] = _analyze_group(
            group,
            bootstrap_resamples=bootstrap_resamples,
            permutation_resamples=permutation_resamples,
            seed=seed + 100 + index * 10,
        )

    summary = {
        "experiment": "FEVER protocol retrieval statistical comparison",
        "split": "paper_dev",
        "baseline_retriever": "tfidf",
        "candidate_retriever": "embedding",
        "claim_count": int(len(aligned)),
        "top_k_values": [1, 3, 5],
        "metrics": list(METRICS),
        "statistical_methods": {
            "primary_test": "Exact two-sided McNemar test",
            "confidence_interval": "Paired bootstrap percentile interval",
            "secondary_test": "Paired sign-flip permutation test",
            "multiple_comparison_correction": (
                "Holm-Bonferroni, separately for McNemar and permutation "
                "p-values across six metrics"
            ),
            "effect_size": "Paired Cohen's dz",
            "bootstrap_resamples": bootstrap_resamples,
            "permutation_resamples": permutation_resamples,
            "confidence_level": 0.95,
            "random_seed": seed,
        },
        "overall": overall,
        "by_label": by_label,
        "retrievers_rerun": False,
        "source_results_modified": False,
        "corpus_modified": False,
    }

    output_path.mkdir(parents=True, exist_ok=True)

    output_file = output_path / "protocol_statistical_summary.json"

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)

    return summary


if __name__ == "__main__":
    result = run_protocol_statistical_analysis()

    print(json.dumps({
        "claim_count": result["claim_count"],
        "output_file": str(
            DEFAULT_OUTPUT_DIR / "protocol_statistical_summary.json"
        ),
        "overall": {
            metric: {
                "tfidf": result["overall"]["metrics"][metric][
                    "baseline_success_rate"
                ],
                "embedding": result["overall"]["metrics"][metric][
                    "candidate_success_rate"
                ],
                "difference_percentage_points": result["overall"][
                    "metrics"
                ][metric]["improvement_percentage_points"],
                "mcnemar_p": result["overall"]["metrics"][metric][
                    "mcnemar"
                ]["p_value"],
                "holm_mcnemar_p": result["overall"][
                    "holm_adjusted_mcnemar_p_values"
                ][metric],
            }
            for metric in METRICS
        },
    }, indent=2))
