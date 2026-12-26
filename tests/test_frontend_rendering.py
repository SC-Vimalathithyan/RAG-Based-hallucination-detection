"""Streamlit rendering checks for live results and saved research views."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from frontend.services.evaluation import load_frozen_evaluation_summaries


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run_temporary_app(tmp_path, body):
    script = tmp_path / "render_test_app.py"
    script.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(PROJECT_ROOT)!r})\n"
        + body,
        encoding="utf-8",
    )
    return AppTest.from_file(str(script), default_timeout=30).run()


def test_live_app_displays_question_and_does_not_keep_stale_result():
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=40).run()
    app.selectbox[2].set_value("none").run()
    app.text_area(key="question_input").set_value("Who created Python?")
    app.button[2].click().run()

    assert not app.exception
    rendered = "\n".join(item.value for item in app.markdown)
    assert "Who created Python?" in rendered
    assert "Python was created by Guido van Rossum" in rendered
    assert any("Extractive answer" in item.value for item in app.caption)
    assert any("Verification is disabled" in item.value for item in app.info)

    app.text_area(key="question_input").set_value("")
    app.button[2].click().run()
    assert any("Enter a non-empty question." in item.value for item in app.error)
    assert not any(
        "Python was created by Guido van Rossum" in item.value
        for item in app.markdown
    )

    app.text_area(key="question_input").set_value("Who created Python?")
    app.button[2].click().run()
    assert "last_result" in app.session_state
    app.button[1].click().run()
    assert app.text_area(key="question_input").value == ""
    assert "last_result" not in app.session_state


def test_live_renderer_displays_all_verdicts_evidence_and_empty_state(tmp_path):
    body = """
import streamlit as st
from frontend.components.results import render_live_result

st.caption("Test-only synthetic rendering fixtures; not model predictions.")
cases = [
    {
        "question": "Fixture supported question",
        "retrieval_method": "tfidf",
        "retrieved_contexts": [{"document_id": "doc-supported", "domain": "test", "text": "Evidence A.", "retrieval_score": 0.8}],
        "generated_answer": "Claim A.",
        "extracted_claims": ["Claim A."],
        "verification_mode": "baseline",
        "claim_verification_results": [{
            "claim_text": "Claim A.", "verdict": "supported", "confidence": 0.8,
            "probabilities": {"supported": 0.8, "contradicted": 0.1, "unverifiable": 0.1},
            "evidence_document_id": "doc-supported", "evidence_text": "Evidence A.",
        }],
    },
    {
        "question": "Fixture contradicted question",
        "retrieval_method": "tfidf",
        "retrieved_contexts": [{"document_id": "doc-contradicted", "domain": "test", "text": "Evidence B.", "retrieval_score": 0.7}],
        "generated_answer": "Claim B.",
        "extracted_claims": ["Claim B."],
        "verification_mode": "baseline",
        "claim_verification_results": [{
            "claim_text": "Claim B.", "verdict": "contradicted", "confidence": 0.75,
            "probabilities": {"supported": 0.1, "contradicted": 0.75, "unverifiable": 0.15},
            "evidence_document_id": "doc-contradicted", "evidence_text": "Evidence B.",
        }],
    },
    {
        "question": "Fixture conflict question",
        "retrieval_method": "tfidf",
        "retrieved_contexts": [{"document_id": "doc-conflict", "domain": "test", "text": "Evidence C.", "retrieval_score": 0.9}],
        "generated_answer": "Claim C.",
        "extracted_claims": ["Claim C."],
        "verification_mode": "nli",
        "claim_verification_results": [{
            "claim_text": "Claim C.", "verdict": "unverifiable",
            "semantic_similarity": 0.9, "max_entailment_score": 0.88,
            "max_contradiction_score": 0.86, "max_neutral_score": 0.1,
            "evidence_conflict": True, "verification_reason": "Conflicting fixture evidence.",
            "nli_evidence_scores": [{
                "source_document_id": "source-c", "document_id": "source-c_sentence_1",
                "text": "Evidence C.", "entailment_score": 0.88,
                "contradiction_score": 0.86, "neutral_score": 0.1,
                "probabilities": {"entailment": 0.88, "contradiction": 0.02, "neutral": 0.1},
            }],
        }],
    },
]
for case in cases:
    render_live_result(case, "extractive")
render_live_result({
    "question": "Empty retrieval fixture", "retrieved_contexts": [],
    "generated_answer": "", "extracted_claims": [],
    "claim_verification_results": [], "verification_mode": "baseline",
}, "extractive")
"""
    app = _run_temporary_app(tmp_path, body)

    assert not app.exception
    assert any(item.value == "SUPPORTED" for item in app.success)
    assert any(item.value == "CONTRADICTED" for item in app.error)
    assert any(item.value == "UNVERIFIABLE" for item in app.warning)
    captions = "\n".join(item.value for item in app.caption)
    assert "max class probability 0.800 (not calibrated)" in captions
    assert "Per-passage probabilities" in captions
    assert "Document ID: `source-c`" in captions
    warnings = "\n".join(item.value for item in app.warning)
    assert "Conflicting evidence" in warnings
    info = "\n".join(item.value for item in app.info)
    assert "No relevant evidence was retrieved." in info
    assert "No claims to analyze because retrieval returned no passages." in info
    assert any("Test-only synthetic" in item.value for item in app.caption)


def test_app_saved_examples_show_historical_labels_and_provenance():
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()

    assert not app.exception
    predictions = [
        item.value for item in app.metric if item.label == "Saved prediction"
    ]
    assert predictions == ["Supported", "Contradicted", "Unverifiable"]
    rendered = "\n".join(item.value for item in app.markdown)
    assert "FEVER:100038" in rendered
    assert "FEVER:100280" in rendered
    assert "FEVER:100428" in rendered
    assert any("not live frontend predictions" in item.value for item in app.caption)


def test_app_dashboard_labels_frozen_metrics_and_confusion_matrices():
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()
    app.radio[0].set_value("Evaluation dashboard").run()

    assert not app.exception
    metric_labels = [item.label for item in app.metric]
    assert metric_labels.count("Accuracy") == 2
    assert metric_labels.count("Macro precision") == 2
    assert metric_labels.count("Macro recall") == 2
    assert metric_labels.count("Macro F1") == 2
    assert metric_labels.count("Complete retrieval hit rate @K") == 2
    assert metric_labels.count("Verification coverage") == 2
    assert metric_labels.count("Unverifiable rate") == 2
    assert len(app.dataframe) == 3

    summaries = load_frozen_evaluation_summaries()
    for label, key in (
        ("Accuracy", "accuracy"),
        ("Macro precision", "macro_precision"),
        ("Macro recall", "macro_recall"),
        ("Macro F1", "macro_f1"),
    ):
        expected = [
            f"{summaries['runs'][method]['verification']['classification'][key]:.1%}"
            for method in ("tfidf", "embedding")
        ]
        assert [item.value for item in app.metric if item.label == label] == expected

    for label, section, key in (
        ("Complete retrieval hit rate @K", "retrieval", "retrieval_hit_rate_at_verifier_k"),
        ("Verification coverage", "verification", "verification_coverage"),
        ("Unverifiable rate", "verification", "unverifiable_rate"),
    ):
        expected = [
            f"{summaries['runs'][method][section][key]:.1%}"
            for method in ("tfidf", "embedding")
        ]
        assert [item.value for item in app.metric if item.label == label] == expected

    for method, frame_index in (("tfidf", 1), ("embedding", 2)):
        expected_matrix = summaries["comparison"]["classification"][method][
            "confusion_matrix"
        ]
        assert app.dataframe[frame_index].value.to_numpy().tolist() == expected_matrix

    rendered = "\n".join(item.value for item in app.markdown)
    assert "TF-IDF · Accuracy" in rendered
    assert "Embedding · Retrieval hit rate @5" in rendered
    assert any(
        "multiple source splits" in item.value.lower() for item in app.warning
    )


def test_app_shows_backend_errors_without_claiming_a_result(tmp_path):
    body = f"""
from app import _show_question_page

class FailingService:
    default_retrieval_method = "tfidf"
    default_verification_mode = "baseline"
    generator_name = "extractive"

    def top_k_for(self, method):
        return 3

    def run_question(self, *args, **kwargs):
        raise RuntimeError("simulated local model load failure")

_show_question_page(FailingService())
"""
    app = _run_temporary_app(tmp_path, body)
    app.text_area(key="question_input").set_value("Who created Python?")
    app.button[2].click().run()

    assert not app.exception
    assert any(
        "simulated local model load failure" in item.value for item in app.error
    )
    assert not any(item.value == "SUPPORTED" for item in app.success)
