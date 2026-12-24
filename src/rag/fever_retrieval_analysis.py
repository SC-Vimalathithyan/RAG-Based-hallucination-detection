
"""Paired statistical analysis for FEVER retrieval experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.rag.fever_retrieval_statistics import (
    exact_mcnemar_test,
    holm_adjust,
    paired_bootstrap_confidence_interval,
    paired_effect_size,
    paired_permutation_test,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_RESULTS_DIRECTORY = (
    PROJECT_ROOT / "results" / "phase6" / "4_6"
)

DEFAULT_OUTPUT_DIRECTORY = (
    DEFAULT_RESULTS_DIRECTORY / "statistics"
)

RETRIEVAL_METRICS = [
    "mrr",
    *[f"evidence_recall@{k}" for k in (1, 3, 5, 10, 20)],
    *[f"precision@{k}" for k in (1, 3, 5, 10, 20)],
    *[
        f"alternative_set_success@{k}"
        for k in (1, 3, 5, 10, 20)
    ],
]

BINARY_METRICS = {
    f"alternative_set_success@{k}"
    for k in (1, 3, 5, 10, 20)
}

CONTINUOUS_METRICS = [
    metric
    for metric in RETRIEVAL_METRICS
    if metric not in BINARY_METRICS
]

LATENCY_METRIC = "retrieval_latency_seconds"


def _load_and_align_results(
    results_directory: Path,
) -> pd.DataFrame:
    """Load and align TF-IDF and embedding claim-level results."""

    tfidf_path = (
        results_directory
        / "tfidf"
        / "paper_dev"
        / "claim_results.csv"
    )

    embedding_path = (
        results_directory
        / "embedding"
        / "paper_dev"
        / "claim_results.csv"
    )

    if not tfidf_path.is_file():
        raise FileNotFoundError(
            f"TF-IDF development results not found: {tfidf_path}"
        )

    if not embedding_path.is_file():
        raise FileNotFoundError(
            f"Embedding development results not found: {embedding_path}"
        )

    tfidf = pd.read_csv(tfidf_path)
    embedding = pd.read_csv(embedding_path)

    required_columns = {
        "claim_id",
        "split",
        "label",
        *RETRIEVAL_METRICS,
        LATENCY_METRIC,
    }

    for name, frame in (
        ("TF-IDF", tfidf),
        ("Embedding", embedding),
    ):
        missing = required_columns - set(frame.columns)

        if missing:
            raise ValueError(
                f"{name} results are missing columns: "
                f"{sorted(missing)}"
            )

        if frame["claim_id"].isna().any():
            raise ValueError(
                f"{name} results contain missing claim IDs"
            )

        if frame["claim_id"].duplicated().any():
            raise ValueError(
                f"{name} results contain duplicate claim IDs"
            )

        if not (frame["split"] == "paper_dev").all():
            raise ValueError(
                f"{name} results contain a non-development split"
            )

        if not frame["label"].isin(
            ["SUPPORTS", "REFUTES"]
        ).all():
            raise ValueError(
                f"{name} results contain unexpected labels"
            )

    aligned = tfidf.merge(
        embedding,
        on="claim_id",
        how="outer",
        suffixes=("_tfidf", "_embedding"),
        indicator=True,
        validate="one_to_one",
    )

    if not (aligned["_merge"] == "both").all():
        raise ValueError(
            "TF-IDF and embedding results do not contain "
            "identical claim IDs"
        )

    aligned = aligned.drop(columns="_merge")

    if not (
        aligned["split_tfidf"] == aligned["split_embedding"]
    ).all():
        raise ValueError("Split assignments do not match")

    if not (
        aligned["label_tfidf"] == aligned["label_embedding"]
    ).all():
        raise ValueError("Claim labels do not match")

    if len(aligned) == 0:
        raise ValueError("No aligned claims found")

    return aligned.sort_values(
        "claim_id"
    ).reset_index(drop=True)


def _analyze_continuous_metric(
    baseline: np.ndarray,
    candidate: np.ndarray,
    *,
    bootstrap_resamples: int,
    permutation_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Analyze a paired continuous metric."""

    bootstrap = paired_bootstrap_confidence_interval(
        baseline,
        candidate,
        resamples=bootstrap_resamples,
        seed=seed,
    )

    permutation = paired_permutation_test(
        baseline,
        candidate,
        resamples=permutation_resamples,
        seed=seed,
    )

    effect_size = paired_effect_size(
        baseline,
        candidate,
    )

    return {
        "baseline_mean": float(np.mean(baseline)),
        "candidate_mean": float(np.mean(candidate)),
        "mean_difference": float(
            np.mean(candidate - baseline)
        ),
        "bootstrap": bootstrap,
        "permutation": permutation,
        "effect_size": effect_size,
    }



def _analyze_binary_metric(
    baseline: np.ndarray,
    candidate: np.ndarray,
    *,
    bootstrap_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Analyze paired binary success with McNemar and bootstrap CI."""

    baseline_binary = baseline.astype(int)
    candidate_binary = candidate.astype(int)

    if not (
        np.isin(baseline_binary, [0, 1]).all()
        and np.isin(candidate_binary, [0, 1]).all()
    ):
        raise ValueError(
            "Alternative-set success values must be binary"
        )

    result = exact_mcnemar_test(
        baseline_binary,
        candidate_binary,
    )

    bootstrap = paired_bootstrap_confidence_interval(
        baseline_binary,
        candidate_binary,
        resamples=bootstrap_resamples,
        seed=seed,
    )

    result["baseline_success_rate"] = float(
        baseline_binary.mean()
    )

    result["candidate_success_rate"] = float(
        candidate_binary.mean()
    )

    result["success_rate_difference"] = float(
        candidate_binary.mean() - baseline_binary.mean()
    )

    result["bootstrap"] = bootstrap

    return result



def _analyze_group(
    frame: pd.DataFrame,
    *,
    bootstrap_resamples: int,
    permutation_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Analyze all retrieval metrics for one claim group."""

    results: dict[str, Any] = {
        "claim_count": int(len(frame)),
        "metrics": {},
    }

    raw_p_values: dict[str, float] = {}

    for metric_index, metric in enumerate(RETRIEVAL_METRICS):
        baseline = frame[f"{metric}_tfidf"].to_numpy(
            dtype=float
        )

        candidate = frame[f"{metric}_embedding"].to_numpy(
            dtype=float
        )

        if not (
            np.isfinite(baseline).all()
            and np.isfinite(candidate).all()
        ):
            raise ValueError(
                f"Non-finite values found in metric: {metric}"
            )

        if metric in BINARY_METRICS:
            analysis = _analyze_binary_metric(
    baseline,
    candidate,
    bootstrap_resamples=bootstrap_resamples,
    seed=seed + metric_index,
)

            raw_p_values[metric] = analysis["p_value"]

        else:
            analysis = _analyze_continuous_metric(
                baseline,
                candidate,
                bootstrap_resamples=bootstrap_resamples,
                permutation_resamples=permutation_resamples,
                seed=seed + metric_index,
            )

            raw_p_values[metric] = (
                analysis["permutation"]["p_value"]
            )

        results["metrics"][metric] = analysis

    results["holm_adjusted_p_values"] = holm_adjust(
        raw_p_values
    )

    return results


def run_paired_retrieval_analysis(
    *,
    results_directory: str | Path = DEFAULT_RESULTS_DIRECTORY,
    output_directory: str | Path = DEFAULT_OUTPUT_DIRECTORY,
    bootstrap_resamples: int = 10_000,
    permutation_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run paired analysis on paper_dev retrieval results only."""

    if bootstrap_resamples < 1:
        raise ValueError(
            "bootstrap_resamples must be positive"
        )

    if permutation_resamples < 1:
        raise ValueError(
            "permutation_resamples must be positive"
        )

    results_directory = Path(results_directory)
    output_directory = Path(output_directory)

    aligned = _load_and_align_results(results_directory)

    overall = _analyze_group(
        aligned,
        bootstrap_resamples=bootstrap_resamples,
        permutation_resamples=permutation_resamples,
        seed=seed,
    )

    by_label: dict[str, Any] = {}

    for label_index, label in enumerate(
        ("SUPPORTS", "REFUTES")
    ):
        label_frame = aligned[
            aligned["label_tfidf"] == label
        ].copy()

        if label_frame.empty:
            raise ValueError(
                f"No claims found for label: {label}"
            )

        by_label[label] = _analyze_group(
            label_frame,
            bootstrap_resamples=bootstrap_resamples,
            permutation_resamples=permutation_resamples,
            seed=seed + 1000 * (label_index + 1),
        )

    # Latency is reported separately from the primary
    # retrieval-quality hypothesis family.
    latency_results = {}

    for group_name, group_frame in (
        ("overall", aligned),
        *[
            (
                label,
                aligned[
                    aligned["label_tfidf"] == label
                ],
            )
            for label in ("SUPPORTS", "REFUTES")
        ],
    ):
        baseline = group_frame[
            f"{LATENCY_METRIC}_tfidf"
        ].to_numpy(dtype=float)

        candidate = group_frame[
            f"{LATENCY_METRIC}_embedding"
        ].to_numpy(dtype=float)

        if not (
            np.isfinite(baseline).all()
            and np.isfinite(candidate).all()
            and (baseline >= 0).all()
            and (candidate >= 0).all()
        ):
            raise ValueError(
                "Latency values must be finite and non-negative"
            )

        latency_results[group_name] = (
            _analyze_continuous_metric(
                baseline,
                candidate,
                bootstrap_resamples=bootstrap_resamples,
                permutation_resamples=permutation_resamples,
                seed=seed + 2000,
            )
        )

    report = {
        "experiment": "Paired FEVER retrieval statistical analysis",
        "evaluation_split": "paper_dev",
        "development_only": True,
        "baseline_retriever": "tfidf",
        "candidate_retriever": "embedding",
        "claim_count": int(len(aligned)),
        "statistical_configuration": {
            "bootstrap_resamples": bootstrap_resamples,
            "permutation_resamples": permutation_resamples,
            "random_seed": seed,
            "confidence_level": 0.95,
            "primary_hypothesis_family": (
                "16 overall retrieval-quality metrics"
            ),
            "multiple_testing_correction": "Holm-Bonferroni",
            "secondary_analysis": (
                "Separate Holm correction within each label"
            ),
            "latency_analysis": (
                "Reported separately; excluded from "
                "the primary retrieval-quality family"
            ),
        },
        "overall": overall,
        "by_label": by_label,
        "latency": latency_results,
    }

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_directory / "paired_statistical_analysis.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
            allow_nan=False,
        )

    print(f"Aligned development claims: {len(aligned)}")
    print(f"Primary metrics: {len(RETRIEVAL_METRICS)}")
    print(f"Saved statistical report: {output_path}")

    return report
