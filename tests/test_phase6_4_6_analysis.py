
import pandas as pd
import pytest

from src.rag.fever_retrieval_analysis import (
    RETRIEVAL_METRICS,
    _load_and_align_results,
    run_paired_retrieval_analysis,
)


def _create_test_results(tmp_path):
    rows = []

    for index in range(12):
        label = "SUPPORTS" if index < 6 else "REFUTES"

        row = {
            "claim_id": f"claim_{index:03d}",
            "split": "paper_dev",
            "label": label,
            "retrieval_latency_seconds": 0.03 + index * 0.001,
        }

        for metric in RETRIEVAL_METRICS:
            row[metric] = 0.4 + index * 0.01

        rows.append(row)

    tfidf = pd.DataFrame(rows)
    embedding = tfidf.copy()

    for metric in RETRIEVAL_METRICS:
        embedding[metric] = (
            embedding[metric] + 0.05
        ).clip(upper=1.0)

    embedding["retrieval_latency_seconds"] *= 2

    for retriever_name, frame in (
        ("tfidf", tfidf),
        ("embedding", embedding),
    ):
        output = (
            tmp_path
            / retriever_name
            / "paper_dev"
        )

        output.mkdir(parents=True)

        frame.to_csv(
            output / "claim_results.csv",
            index=False,
        )

    return tmp_path


def test_load_and_align_results(tmp_path):
    results_directory = _create_test_results(tmp_path)

    aligned = _load_and_align_results(results_directory)

    assert len(aligned) == 12
    assert aligned["claim_id"].is_unique
    assert "mrr_tfidf" in aligned.columns
    assert "mrr_embedding" in aligned.columns


def test_rejects_mismatched_claim_ids(tmp_path):
    results_directory = _create_test_results(tmp_path)

    embedding_path = (
        results_directory
        / "embedding"
        / "paper_dev"
        / "claim_results.csv"
    )

    embedding = pd.read_csv(embedding_path)
    embedding.loc[0, "claim_id"] = "different_claim"
    embedding.to_csv(embedding_path, index=False)

    with pytest.raises(ValueError, match="identical claim IDs"):
        _load_and_align_results(results_directory)


def test_rejects_mismatched_labels(tmp_path):
    results_directory = _create_test_results(tmp_path)

    embedding_path = (
        results_directory
        / "embedding"
        / "paper_dev"
        / "claim_results.csv"
    )

    embedding = pd.read_csv(embedding_path)
    embedding.loc[0, "label"] = "REFUTES"
    embedding.to_csv(embedding_path, index=False)

    with pytest.raises(ValueError, match="labels do not match"):
        _load_and_align_results(results_directory)


def test_rejects_non_development_split(tmp_path):
    results_directory = _create_test_results(tmp_path)

    tfidf_path = (
        results_directory
        / "tfidf"
        / "paper_dev"
        / "claim_results.csv"
    )

    tfidf = pd.read_csv(tfidf_path)
    tfidf.loc[0, "split"] = "paper_test"
    tfidf.to_csv(tfidf_path, index=False)

    with pytest.raises(ValueError, match="non-development split"):
        _load_and_align_results(results_directory)


def test_runs_complete_paired_analysis(tmp_path):
    results_directory = _create_test_results(tmp_path)
    output_directory = tmp_path / "statistics"

    report = run_paired_retrieval_analysis(
        results_directory=results_directory,
        output_directory=output_directory,
        bootstrap_resamples=200,
        permutation_resamples=200,
        seed=42,
    )

    assert report["claim_count"] == 12
    assert report["evaluation_split"] == "paper_dev"
    assert report["development_only"] is True

    assert len(report["overall"]["metrics"]) == 16
    assert set(report["by_label"]) == {
        "SUPPORTS",
        "REFUTES",
    }

    assert (
        report["overall"]["metrics"]["mrr"]["mean_difference"]
        > 0
    )

    assert (
        report["latency"]["overall"]["mean_difference"]
        > 0
    )

    assert (
        output_directory
        / "paired_statistical_analysis.json"
    ).is_file()


def test_rejects_missing_results(tmp_path):
    with pytest.raises(FileNotFoundError):
        _load_and_align_results(tmp_path)


def test_rejects_zero_bootstrap_resamples(tmp_path):
    results_directory = _create_test_results(tmp_path)

    with pytest.raises(
        ValueError,
        match="bootstrap_resamples must be positive",
    ):
        run_paired_retrieval_analysis(
            results_directory=results_directory,
            output_directory=tmp_path / "statistics",
            bootstrap_resamples=0,
        )
