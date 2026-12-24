
import json

import pandas as pd
import pytest

from src.rag.fever_retrieval_summary import rebuild_experiment_summary


def _create_retriever_results(root, retriever, claim_ids=None):
    claim_ids = claim_ids or ["C1", "C2"]

    directory = root / retriever / "paper_dev"
    directory.mkdir(parents=True)

    frame = pd.DataFrame({
        "claim_id": claim_ids,
        "split": ["paper_dev"] * len(claim_ids),
        "label": ["SUPPORTS", "REFUTES"][:len(claim_ids)],
        "mrr": [0.5, 1.0][:len(claim_ids)],
        "retrieval_latency_seconds": [0.1, 0.2][:len(claim_ids)],
    })
    frame.to_csv(directory / "claim_results.csv", index=False)

    summary = {
        "claim_count": len(frame),
        "overall": {
            "macro_mrr": float(frame["mrr"].mean()),
        },
        "mean_retrieval_latency_seconds": float(
            frame["retrieval_latency_seconds"].mean()
        ),
    }

    (directory / "summary.json").write_text(
        json.dumps(summary),
        encoding="utf-8",
    )


def _create_both_retrievers(root):
    _create_retriever_results(root, "tfidf")
    _create_retriever_results(root, "embedding")


def test_rebuilds_combined_summary_from_matching_results(tmp_path):
    _create_both_retrievers(tmp_path)

    result = rebuild_experiment_summary(tmp_path)

    assert set(result["experiments"]) == {"tfidf", "embedding"}
    assert result["experiments"]["tfidf"]["splits"]["paper_dev"]["claim_count"] == 2
    assert result["experiments"]["embedding"]["splits"]["paper_dev"]["claim_count"] == 2

    saved = json.loads(
        (tmp_path / "experiment_summary.json").read_text(encoding="utf-8")
    )
    assert set(saved["experiments"]) == {"tfidf", "embedding"}


def test_rejects_different_claim_ids(tmp_path):
    _create_retriever_results(tmp_path, "tfidf")
    _create_retriever_results(tmp_path, "embedding", ["C1", "C3"])

    with pytest.raises(ValueError, match="Claim IDs or labels differ"):
        rebuild_experiment_summary(tmp_path)


def test_rejects_summary_mrr_mismatch(tmp_path):
    _create_both_retrievers(tmp_path)

    summary_path = tmp_path / "tfidf" / "paper_dev" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["overall"]["macro_mrr"] = 0.99
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match="MRR mismatch"):
        rebuild_experiment_summary(tmp_path)


def test_rejects_missing_retriever_results(tmp_path):
    _create_retriever_results(tmp_path, "tfidf")

    with pytest.raises(FileNotFoundError):
        rebuild_experiment_summary(tmp_path)
