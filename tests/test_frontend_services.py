"""Focused tests for the Streamlit frontend's thin backend/evaluation services."""

import json
from unittest.mock import Mock

import pytest

from frontend.examples import SAVED_PAPER_DEV_EXAMPLES
from frontend.services.backend import RagService
from frontend.services.evaluation import load_frozen_evaluation_summaries


class FakePipeline:
    def __init__(self):
        self.run = Mock(return_value={"generated_answer": "Existing backend result."})


def test_service_preserves_defaults_resolves_paths_and_caches_pipeline(tmp_path):
    pipeline = FakePipeline()
    factory = Mock(return_value=pipeline)
    service = RagService(
        config={
            "knowledge_base": "data/kb.csv",
            "top_k": 3,
            "generator": "extractive",
            "verification_evidence": "top_1",
            "retrieval_method": "tfidf",
            "verification_mode": "baseline",
        },
        phase4_config={
            "top_k": 5,
            "model_cache_directory": ".cache/huggingface",
            "semantic_similarity_threshold": 0.35,
        },
        project_root=tmp_path,
        pipeline_factory=factory,
    )

    first = service.run_question("  Who created Python?  ")
    second = service.run_question("Who created Python?")

    assert first == second == {"generated_answer": "Existing backend result."}
    assert service.default_retrieval_method == "tfidf"
    assert service.default_verification_mode == "baseline"
    factory.assert_called_once_with(
        knowledge_base_path=tmp_path / "data" / "kb.csv",
        top_k=3,
        generator="extractive",
        retrieval_method="tfidf",
        phase4_config={
            "top_k": 5,
            "model_cache_directory": tmp_path / ".cache" / "huggingface",
            "semantic_similarity_threshold": 0.35,
        },
    )
    assert pipeline.run.call_count == 2
    assert pipeline.run.call_args.kwargs == {
        "verification_mode": "baseline",
        "baseline_evidence_mode": "top_1",
    }


def test_embedding_uses_phase4_top_k_and_separate_cached_pipeline(tmp_path):
    pipelines = {"tfidf": FakePipeline(), "embedding": FakePipeline()}
    factory = Mock(side_effect=lambda **kwargs: pipelines[kwargs["retrieval_method"]])
    service = RagService(
        config={
            "knowledge_base": "kb.csv",
            "top_k": 3,
            "generator": "extractive",
            "retrieval_method": "tfidf",
            "verification_mode": "baseline",
        },
        phase4_config={"top_k": 7},
        project_root=tmp_path,
        pipeline_factory=factory,
    )

    service.run_question("Question?", retrieval_method="tfidf", verification_mode="none")
    service.run_question("Question?", retrieval_method="embedding", verification_mode="none")
    service.run_question("Another question?", retrieval_method="embedding", verification_mode="none")

    assert service.top_k_for("tfidf") == 3
    assert service.top_k_for("embedding") == 7
    assert factory.call_count == 2
    assert pipelines["embedding"].run.call_count == 2


@pytest.mark.parametrize(
    ("question", "retrieval_method", "verification_mode"),
    [
        ("  ", None, None),
        ("question", "unknown", None),
        ("question", None, "unknown"),
    ],
)
def test_service_rejects_invalid_input_before_pipeline_construction(
    tmp_path, question, retrieval_method, verification_mode
):
    factory = Mock()
    service = RagService(
        config={
            "knowledge_base": "kb.csv",
            "top_k": 3,
            "generator": "extractive",
            "retrieval_method": "tfidf",
            "verification_mode": "baseline",
        },
        phase4_config={},
        project_root=tmp_path,
        pipeline_factory=factory,
    )

    with pytest.raises(ValueError):
        service.run_question(
            question,
            retrieval_method=retrieval_method,
            verification_mode=verification_mode,
        )
    factory.assert_not_called()


def test_service_runs_real_tfidf_and_extractive_backend_without_model_inference(
    tmp_path,
):
    knowledge_base = tmp_path / "knowledge_base.csv"
    knowledge_base.write_text(
        "document_id,domain,text\n"
        "doc_1,computer_science,Python was created by Guido van Rossum.\n",
        encoding="utf-8",
    )
    service = RagService(
        config={
            "knowledge_base": "knowledge_base.csv",
            "top_k": 3,
            "generator": "extractive",
            "verification_evidence": "top_1",
            "retrieval_method": "tfidf",
            "verification_mode": "none",
        },
        phase4_config={},
        project_root=tmp_path,
    )

    result = service.run_question("Who created Python?")

    assert result["retrieval_method"] == "tfidf"
    assert result["verification_mode"] == "none"
    assert result["retrieved_contexts"][0]["document_id"] == "doc_1"
    assert result["generated_answer"] == (
        "Python was created by Guido van Rossum."
    )
    assert result["extracted_claims"] == [
        "Python was created by Guido van Rossum."
    ]
    assert result["claim_verification_results"] == []


def test_frozen_evaluation_loader_reads_only_paper_dev_summaries():
    summaries = load_frozen_evaluation_summaries()

    assert summaries["comparison"]["split"] == "paper_dev"
    for method in ("tfidf", "embedding"):
        run = summaries["runs"][method]
        assert run["split"] == "paper_dev"
        assert run["configuration"]["paper_test_used"] is False
        assert run["verification"]["classification"]["claim_count"] == 9923


def test_frozen_evaluation_loader_rejects_non_development_summaries(tmp_path):
    for method in ("tfidf", "embedding"):
        run_dir = (
            tmp_path
            / "results"
            / "phase6"
            / "4_13_end_to_end_v1"
            / f"{method}_k5"
        )
        run_dir.mkdir(parents=True)
        (run_dir / "evaluation_summary.json").write_text(
            json.dumps(
                {
                    "split": "paper_test",
                    "configuration": {"paper_test_used": True},
                }
            ),
            encoding="utf-8",
        )
    comparison_dir = tmp_path / "results" / "phase6" / "4_13_comparison_v1"
    comparison_dir.mkdir(parents=True)
    (comparison_dir / "comparison_summary.json").write_text(
        json.dumps({"split": "paper_dev"}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="paper_dev"):
        load_frozen_evaluation_summaries(tmp_path)


def test_saved_demo_examples_are_explicit_paper_dev_records():
    assert {item["prediction"] for item in SAVED_PAPER_DEV_EXAMPLES} == {
        "supported",
        "contradicted",
        "unverifiable",
    }
    assert all(
        item["gold_label"] == item["prediction"]
        for item in SAVED_PAPER_DEV_EXAMPLES
    )
    assert all(item["claim_id"].startswith("FEVER:") for item in SAVED_PAPER_DEV_EXAMPLES)
