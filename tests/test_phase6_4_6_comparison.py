
import json

import pytest

from scripts.phase6 import compare_fever_retrieval as comparison


def make_summary(claim_count=10, offset=0.0):
    overall = {
        "macro_mrr": 0.5 + offset,
        "macro_evidence_recall@1": 0.3 + offset,
        "macro_evidence_recall@3": 0.5 + offset,
        "macro_evidence_recall@5": 0.6 + offset,
        "macro_evidence_recall@10": 0.7 + offset,
        "macro_evidence_recall@20": 0.8 + offset,
        "macro_precision@1": 0.4 + offset,
        "macro_precision@3": 0.2 + offset,
        "macro_precision@5": 0.15 + offset,
        "macro_precision@10": 0.1 + offset,
        "macro_precision@20": 0.05 + offset,
        "macro_alternative_set_success@1": 0.3 + offset,
        "macro_alternative_set_success@3": 0.5 + offset,
        "macro_alternative_set_success@5": 0.6 + offset,
        "macro_alternative_set_success@10": 0.7 + offset,
        "macro_alternative_set_success@20": 0.8 + offset,
        "macro_gold_unique_documents": 1.5,
        "macro_retrieved_unique_documents": 19.0 - offset,
    }

    return {
        "claim_count": claim_count,
        "overall": overall,
        "by_label": {
            "SUPPORTS": dict(overall),
            "REFUTES": dict(overall),
        },
        "mean_retrieval_latency_seconds": 0.05 + offset,
    }


@pytest.fixture
def comparison_directory(tmp_path, monkeypatch):
    results_dir = tmp_path / "4_6"
    results_dir.mkdir()

    for name, offset in (("tfidf", 0.0), ("embedding", 0.1)):
        result_dir = results_dir / name / "paper_dev"
        result_dir.mkdir(parents=True)

        with (result_dir / "summary.json").open("w") as handle:
            json.dump(make_summary(offset=offset), handle)

    with (results_dir / "experiment_summary.json").open("w") as handle:
        json.dump(
            {
                "experiments": {
                    "embedding": {
                        "initialization_time_seconds": 100.0
                    }
                }
            },
            handle,
        )

    monkeypatch.setattr(comparison, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(
        comparison,
        "OUTPUT_PATH",
        results_dir / "retrieval_comparison.json",
    )

    return results_dir


def test_comparison_separates_quality_and_descriptive_metrics(
    comparison_directory,
):
    result = comparison.build_comparison()

    assert "macro_mrr" in result["overall"]
    assert "macro_gold_unique_documents" not in result["overall"]

    assert (
        "macro_gold_unique_documents"
        in result["descriptive_statistics"]["overall"]
    )

    assert (
        "macro_retrieved_unique_documents"
        in result["descriptive_statistics"]["overall"]
    )


def test_comparison_calculates_metric_differences(comparison_directory):
    result = comparison.build_comparison()

    mrr = result["overall"]["macro_mrr"]

    assert mrr["tfidf"] == pytest.approx(0.5)
    assert mrr["embedding"] == pytest.approx(0.6)
    assert mrr["absolute_difference"] == pytest.approx(0.1)


def test_comparison_reports_latency_and_initialization(
    comparison_directory,
):
    result = comparison.build_comparison()

    assert result["latency"]["tfidf_mean_seconds"] == pytest.approx(0.05)
    assert result["latency"]["embedding_mean_seconds"] == pytest.approx(0.15)
    assert result["initialization"]["embedding_seconds"] == pytest.approx(100.0)


def test_comparison_rejects_mismatched_claim_counts(
    comparison_directory,
):
    embedding_path = (
        comparison_directory / "embedding" / "paper_dev" / "summary.json"
    )

    with embedding_path.open("w") as handle:
        json.dump(make_summary(claim_count=11, offset=0.1), handle)

    with pytest.raises(ValueError, match="claim counts do not match"):
        comparison.build_comparison()


def test_comparison_rejects_missing_summary(comparison_directory):
    embedding_path = (
        comparison_directory / "embedding" / "paper_dev" / "summary.json"
    )
    embedding_path.unlink()

    with pytest.raises(FileNotFoundError):
        comparison.build_comparison()
