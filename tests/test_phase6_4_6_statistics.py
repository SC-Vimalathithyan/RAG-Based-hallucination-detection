
import numpy as np
import pytest

from src.rag.fever_retrieval_statistics import (
    exact_mcnemar_test,
    holm_adjust,
    paired_bootstrap_confidence_interval,
    paired_effect_size,
    paired_permutation_test,
)


def test_paired_bootstrap_returns_valid_confidence_interval():
    baseline = [0.2, 0.4, 0.6, 0.8]
    candidate = [0.3, 0.5, 0.7, 0.9]

    result = paired_bootstrap_confidence_interval(
        baseline,
        candidate,
        resamples=1000,
        seed=42,
    )

    assert result["mean_difference"] == pytest.approx(0.1)
    assert result["confidence_interval"][0] <= 0.1
    assert result["confidence_interval"][1] >= 0.1 - 1e-9


def test_bootstrap_is_reproducible():
    baseline = [0.1, 0.2, 0.3, 0.4]
    candidate = [0.2, 0.3, 0.4, 0.5]

    first = paired_bootstrap_confidence_interval(
        baseline, candidate, resamples=500
    )
    second = paired_bootstrap_confidence_interval(
        baseline, candidate, resamples=500
    )

    assert first == second


def test_permutation_test_detects_consistent_difference():
    baseline = [0.0] * 20
    candidate = [1.0] * 20

    result = paired_permutation_test(
        baseline,
        candidate,
        resamples=1000,
    )

    assert result["observed_difference"] == pytest.approx(1.0)
    assert result["p_value"] < 0.05


def test_permutation_test_identical_results():
    values = [0.1, 0.3, 0.5]

    result = paired_permutation_test(values, values)

    assert result["observed_difference"] == 0.0
    assert result["p_value"] == 1.0


def test_exact_mcnemar_counts_discordant_pairs():
    baseline = [1, 1, 0, 0, 1]
    candidate = [1, 0, 1, 0, 1]

    result = exact_mcnemar_test(baseline, candidate)

    assert result["baseline_only_successes"] == 1
    assert result["candidate_only_successes"] == 1
    assert result["discordant_pairs"] == 2
    assert result["p_value"] == 1.0


def test_mcnemar_identical_results():
    values = [0, 1, 1, 0]

    result = exact_mcnemar_test(values, values)

    assert result["discordant_pairs"] == 0
    assert result["p_value"] == 1.0


def test_holm_adjustment():
    values = {
        "metric_a": 0.01,
        "metric_b": 0.04,
        "metric_c": 0.03,
    }

    result = holm_adjust(values)

    assert result["metric_a"] == pytest.approx(0.03)
    assert result["metric_c"] == pytest.approx(0.06)
    assert result["metric_b"] == pytest.approx(0.06)


def test_paired_effect_size():
    baseline = [1.0, 2.0, 3.0]
    candidate = [2.0, 3.0, 4.0]

    result = paired_effect_size(baseline, candidate)

    assert result["mean_difference"] == pytest.approx(1.0)
    assert result["cohens_dz"] is None


def test_invalid_paired_lengths_are_rejected():
    with pytest.raises(ValueError, match="equal lengths"):
        paired_bootstrap_confidence_interval(
            [1.0, 2.0],
            [1.0],
        )


def test_empty_inputs_are_rejected():
    with pytest.raises(ValueError, match="must not be empty"):
        paired_permutation_test([], [])


def test_non_finite_values_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        paired_bootstrap_confidence_interval(
            [1.0, float("nan")],
            [2.0, 3.0],
        )


def test_mcnemar_rejects_non_binary_inputs():
    with pytest.raises(ValueError, match="0 and 1"):
        exact_mcnemar_test([0, 1, 2], [0, 1, 0])


def test_holm_rejects_invalid_p_values():
    with pytest.raises(ValueError, match="between 0 and 1"):
        holm_adjust({"invalid": 1.5})
