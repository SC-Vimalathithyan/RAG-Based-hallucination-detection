
"""Paired statistical analysis for FEVER retrieval experiments."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_PERMUTATION_RESAMPLES = 10_000
DEFAULT_RANDOM_SEED = 42
DEFAULT_CONFIDENCE_LEVEL = 0.95


def _validate_paired_arrays(
    baseline: list[float] | np.ndarray,
    candidate: list[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    baseline_array = np.asarray(baseline, dtype=float)
    candidate_array = np.asarray(candidate, dtype=float)

    if baseline_array.ndim != 1 or candidate_array.ndim != 1:
        raise ValueError("Inputs must be one-dimensional")

    if len(baseline_array) == 0:
        raise ValueError("Inputs must not be empty")

    if len(baseline_array) != len(candidate_array):
        raise ValueError("Paired inputs must have equal lengths")

    if not (
        np.isfinite(baseline_array).all()
        and np.isfinite(candidate_array).all()
    ):
        raise ValueError("Inputs must contain only finite values")

    return baseline_array, candidate_array


def paired_bootstrap_confidence_interval(
    baseline: list[float] | np.ndarray,
    candidate: list[float] | np.ndarray,
    *,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    seed: int = DEFAULT_RANDOM_SEED,
) -> dict[str, Any]:
    """Bootstrap the mean paired difference: candidate minus baseline."""

    baseline_array, candidate_array = _validate_paired_arrays(
        baseline, candidate
    )

    if resamples < 1:
        raise ValueError("resamples must be positive")

    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")

    differences = candidate_array - baseline_array
    rng = np.random.default_rng(seed)
    
    bootstrap_means = np.empty(resamples, dtype=float)

    batch_size = 100

    for start in range(0, resamples, batch_size):
        end = min(start + batch_size, resamples)
        current_batch = end - start

        sample_indices = rng.integers(
            0,
            len(differences),
            size=(current_batch, len(differences)),
        )

        bootstrap_means[start:end] = differences[
            sample_indices
        ].mean(axis=1)

    alpha = 1 - confidence_level
    lower, upper = np.quantile(
        bootstrap_means,
        [alpha / 2, 1 - alpha / 2],
    )

    return {
        "baseline_mean": float(baseline_array.mean()),
        "candidate_mean": float(candidate_array.mean()),
        "mean_difference": float(differences.mean()),
        "confidence_level": confidence_level,
        "confidence_interval": [float(lower), float(upper)],
        "resamples": resamples,
        "seed": seed,
    }


def paired_permutation_test(
    baseline: list[float] | np.ndarray,
    candidate: list[float] | np.ndarray,
    *,
    resamples: int = DEFAULT_PERMUTATION_RESAMPLES,
    seed: int = DEFAULT_RANDOM_SEED,
) -> dict[str, Any]:
    """Two-sided paired randomization test using sign flips."""

    baseline_array, candidate_array = _validate_paired_arrays(
        baseline, candidate
    )

    if resamples < 1:
        raise ValueError("resamples must be positive")

    differences = candidate_array - baseline_array
    observed = float(differences.mean())

    if np.all(differences == 0):
        return {
            "observed_difference": 0.0,
            "p_value": 1.0,
            "resamples": resamples,
            "seed": seed,
        }

    rng = np.random.default_rng(seed)
    extreme_count = 0
    processed = 0
    batch_size = min(1000, resamples)

    while processed < resamples:
        current_batch = min(batch_size, resamples - processed)

        signs = rng.choice(
            [-1.0, 1.0],
            size=(current_batch, len(differences)),
        )
        permuted_means = (signs * differences).mean(axis=1)

        extreme_count += int(
            np.count_nonzero(
                np.abs(permuted_means) >= abs(observed)
            )
        )
        processed += current_batch

    p_value = (extreme_count + 1) / (resamples + 1)

    return {
        "observed_difference": observed,
        "p_value": float(p_value),
        "resamples": resamples,
        "seed": seed,
    }



def exact_mcnemar_test(
    baseline: list[int] | np.ndarray,
    candidate: list[int] | np.ndarray,
) -> dict[str, Any]:
    """Numerically stable exact two-sided McNemar test."""

    baseline_array, candidate_array = _validate_paired_arrays(
        baseline, candidate
    )

    if not (
        np.isin(baseline_array, [0, 1]).all()
        and np.isin(candidate_array, [0, 1]).all()
    ):
        raise ValueError("McNemar inputs must contain only 0 and 1")

    baseline_only = int(
        np.count_nonzero(
            (baseline_array == 1) & (candidate_array == 0)
        )
    )

    candidate_only = int(
        np.count_nonzero(
            (baseline_array == 0) & (candidate_array == 1)
        )
    )

    discordant = baseline_only + candidate_only

    if discordant == 0:
        return {
            "baseline_only_successes": 0,
            "candidate_only_successes": 0,
            "discordant_pairs": 0,
            "p_value": 1.0,
            "log_p_value": 0.0,
            "p_value_underflow": False,
        }

    smaller = min(baseline_only, candidate_only)

    log_probabilities = [
        (
            math.lgamma(discordant + 1)
            - math.lgamma(index + 1)
            - math.lgamma(discordant - index + 1)
            - discordant * math.log(2)
        )
        for index in range(smaller + 1)
    ]

    maximum = max(log_probabilities)

    log_lower_tail = (
        maximum
        + math.log(
            sum(
                math.exp(value - maximum)
                for value in log_probabilities
            )
        )
    )

    log_p_value = min(
        0.0,
        math.log(2) + log_lower_tail,
    )

    minimum_log_float = math.log(
        float.fromhex("0x0.0000000000001p-1022")
    )

    underflow = log_p_value < minimum_log_float

    p_value = (
        0.0
        if underflow
        else math.exp(log_p_value)
    )

    return {
        "baseline_only_successes": baseline_only,
        "candidate_only_successes": candidate_only,
        "discordant_pairs": discordant,
        "p_value": float(p_value),
        "log_p_value": float(log_p_value),
        "p_value_underflow": underflow,
    }



def holm_adjust(
    p_values: dict[str, float],
) -> dict[str, float]:
    """Apply Holm-Bonferroni correction to a family of p-values."""

    if any(
        not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 1
        for value in p_values.values()
    ):
        raise ValueError("p-values must be finite numbers between 0 and 1")

    ordered = sorted(p_values.items(), key=lambda item: item[1])
    count = len(ordered)
    adjusted: dict[str, float] = {}
    running_max = 0.0

    for rank, (name, p_value) in enumerate(ordered):
        corrected = min(1.0, (count - rank) * p_value)
        running_max = max(running_max, corrected)
        adjusted[name] = running_max

    return adjusted


def paired_effect_size(
    baseline: list[float] | np.ndarray,
    candidate: list[float] | np.ndarray,
) -> dict[str, float | None]:
    """Calculate paired Cohen's dz for candidate minus baseline."""

    baseline_array, candidate_array = _validate_paired_arrays(
        baseline, candidate
    )

    differences = candidate_array - baseline_array
    mean_difference = float(differences.mean())
    standard_deviation = float(differences.std(ddof=1)) if len(differences) > 1 else 0.0

    effect_size = (
        mean_difference / standard_deviation
        if standard_deviation > 0
        else None
    )

    return {
        "mean_difference": mean_difference,
        "standard_deviation_of_differences": standard_deviation,
        "cohens_dz": effect_size,
    }

