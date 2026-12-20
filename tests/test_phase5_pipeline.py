"""Pipeline integration coverage for Phase 5 combined verification."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

from src.rag.combined_verifier import CombinedVerifier
from src.rag.pipeline import BaselineRAG
from src.rag.run_rag import create_argument_parser, display_result, run_question


def phase4_result(claim, verdict, index):
    evidence = {
        "document_id": f"doc_{index:03d}_sentence_1",
        "source_document_id": f"doc_{index:03d}",
        "text": f"Evidence for {claim}",
        "entailment_score": 0.9 if verdict == "supported" else 0.02,
        "contradiction_score": 0.9 if verdict == "contradicted" else 0.02,
        "neutral_score": 0.08,
    }
    return {
        "claim_id": f"claim_{index:03d}",
        "claim_text": claim,
        "verdict": verdict,
        "semantic_similarity": 0.9,
        "semantic_evidence_scores": [evidence],
        "sentence_semantic_similarity": 0.9,
        "sentence_semantic_evidence_scores": [evidence],
        "max_entailment_score": evidence["entailment_score"],
        "max_contradiction_score": evidence["contradiction_score"],
        "max_neutral_score": evidence["neutral_score"],
        "supporting_evidence": [evidence] if verdict == "supported" else [],
        "evidence_document_id": evidence["source_document_id"],
        "evidence_sentence_id": evidence["document_id"],
        "evidence_text": evidence["text"],
        "evidence_used": [evidence],
        "nli_evidence_scores": [evidence],
        "verification_reason": "Fake Phase 4 result.",
        "evidence_conflict": False,
    }


class FakePhase4Verifier:
    def __init__(self, results=None):
        self.results = results
        self.verify_answer = Mock(side_effect=self._verify_answer)

    def _verify_answer(self, answer, contexts, claims=None):
        if self.results is not None:
            return self.results
        return [
            phase4_result(
                claim,
                "contradicted" if claim.startswith("Second") else "supported",
                index,
            )
            for index, claim in enumerate(claims, start=1)
        ]


class Phase5PipelineTests(unittest.TestCase):
    def make_pipeline(self, answer="First claim. Second claim."):
        self.contexts = [
            {"document_id": "doc_001", "text": "First evidence."},
            {"document_id": "doc_002", "text": "Second evidence."},
        ]
        retriever = Mock()
        retriever.retrieve.return_value = self.contexts
        retriever.model = None
        generator = Mock()
        generator.generate.return_value = answer
        with (
            patch("src.rag.pipeline.TfidfRetriever", return_value=retriever),
            patch("src.rag.pipeline.ExtractiveGenerator", return_value=generator),
        ):
            pipeline = BaselineRAG("unused.csv", phase4_config={
                "embedding_model_name": "embedding-test",
                "nli_model_name": "nli-test",
                "semantic_similarity_threshold": 0.4,
                "nli_confidence_thresholds": {
                    "entailment": 0.7,
                    "contradiction": 0.7,
                },
                "maximum_evidence_length": 128,
                "device": "cpu",
                "model_cache_directory": "model-cache",
                "evidence_aggregation_strategy": "threshold_conflict",
            })
        return pipeline, retriever, generator

    def baseline_mock(self):
        baseline = Mock()
        baseline.verify.return_value = {
            "prediction": "supported",
            "confidence": 0.8,
            "probabilities": {
                "supported": 0.8,
                "contradicted": 0.1,
                "unverifiable": 0.1,
            },
        }
        return baseline

    def test_combined_mode_returns_final_claim_results_and_summary(self):
        pipeline, _, _ = self.make_pipeline()
        baseline = self.baseline_mock()
        phase4 = FakePhase4Verifier()
        with (
            patch("src.rag.pipeline.BaselineVerifier", return_value=baseline),
            patch("src.rag.pipeline.SemanticVerifier", return_value=object()),
            patch("src.rag.nli_verifier.NLIVerifier", return_value=object()),
            patch("src.rag.pipeline.Phase4Verifier", return_value=phase4),
            patch("src.rag.pipeline.EmbeddingRetriever.load_model", return_value=object()),
        ):
            result = pipeline.run("Question?", verification_mode="combined")
        analyses = result["claim_verification_results"]
        self.assertEqual(
            [item["final_verdict"] for item in analyses],
            ["supported", "contradicted"],
        )
        self.assertEqual(result["overall_summary"]["supported"], 1)
        self.assertEqual(result["overall_summary"]["contradicted"], 1)
        self.assertEqual(result["overall_summary"]["unverifiable"], 0)
        self.assertTrue(analyses[1]["baseline_result"]["disagreement"])
        self.assertEqual(
            analyses[0]["phase4_result"]["nli_evidence_scores"][0]["text"],
            "Evidence for First claim.",
        )

    def test_combined_verifier_receives_answer_contexts_and_claims(self):
        pipeline, _, _ = self.make_pipeline()
        baseline = self.baseline_mock()
        phase4 = FakePhase4Verifier()
        with (
            patch("src.rag.pipeline.BaselineVerifier", return_value=baseline),
            patch("src.rag.pipeline.SemanticVerifier", return_value=object()),
            patch("src.rag.nli_verifier.NLIVerifier", return_value=object()),
            patch("src.rag.pipeline.Phase4Verifier", return_value=phase4),
            patch("src.rag.pipeline.EmbeddingRetriever.load_model", return_value=object()),
        ):
            pipeline.run("Question?", verification_mode="combined")
        phase4.verify_answer.assert_called_once_with(
            "First claim. Second claim.",
            self.contexts,
            claims=["First claim.", "Second claim."],
        )

    def test_baseline_and_phase4_details_are_preserved(self):
        pipeline, _, _ = self.make_pipeline("First claim.")
        baseline = self.baseline_mock()
        phase4 = FakePhase4Verifier()
        with (
            patch("src.rag.pipeline.BaselineVerifier", return_value=baseline),
            patch("src.rag.pipeline.SemanticVerifier", return_value=object()),
            patch("src.rag.nli_verifier.NLIVerifier", return_value=object()),
            patch("src.rag.pipeline.Phase4Verifier", return_value=phase4),
            patch("src.rag.pipeline.EmbeddingRetriever.load_model", return_value=object()),
        ):
            result = pipeline.run("Question?", verification_mode="combined")
        item = result["claim_verification_results"][0]
        self.assertEqual(item["baseline_result"]["prediction"], "supported")
        self.assertEqual(item["baseline_result"]["confidence"], 0.8)
        self.assertEqual(item["baseline_result"]["probabilities"]["supported"], 0.8)
        self.assertIn("semantic_similarity", item["phase4_result"])
        self.assertIn("evidence_conflict", item["phase4_result"])
        self.assertEqual(item["evidence"]["document_id"], "doc_001")

    def test_combined_verifier_and_models_are_cached(self):
        pipeline, _, _ = self.make_pipeline("First claim.")
        with (
            patch("src.rag.pipeline.BaselineVerifier", return_value=self.baseline_mock()) as baseline_ctor,
            patch("src.rag.pipeline.SemanticVerifier", return_value=object()) as semantic_ctor,
            patch("src.rag.nli_verifier.NLIVerifier", return_value=object()) as nli_ctor,
            patch("src.rag.pipeline.Phase4Verifier", return_value=FakePhase4Verifier()) as phase4_ctor,
            patch(
                "src.rag.pipeline.CombinedVerifier",
                wraps=CombinedVerifier,
            ) as combined_ctor,
            patch("src.rag.pipeline.EmbeddingRetriever.load_model", return_value=object()) as embedding_loader,
        ):
            pipeline.run("Question?", verification_mode="combined")
            pipeline.run("Question?", verification_mode="combined")
        self.assertEqual(baseline_ctor.call_count, 1)
        self.assertEqual(semantic_ctor.call_count, 1)
        self.assertEqual(nli_ctor.call_count, 1)
        self.assertEqual(phase4_ctor.call_count, 1)
        self.assertEqual(combined_ctor.call_count, 1)
        self.assertEqual(embedding_loader.call_count, 1)

    def test_none_mode_keeps_verification_disabled_shape(self):
        pipeline, _, _ = self.make_pipeline("First claim.")
        result = pipeline.run("Question?", verification_mode="none")
        self.assertEqual(result["claim_verification_results"], [])
        self.assertFalse(result["overall_summary"]["verification_enabled"])
        self.assertEqual(result["verification_mode"], "none")

    def test_baseline_mode_keeps_existing_verdict_shape(self):
        pipeline, _, _ = self.make_pipeline("First claim.")
        baseline = self.baseline_mock()
        with patch("src.rag.pipeline.BaselineVerifier", return_value=baseline):
            result = pipeline.run("Question?", verification_mode="baseline")
        self.assertEqual(result["claim_verification_results"][0]["verdict"], "supported")
        self.assertIn("probabilities", result["claim_verification_results"][0])

    def test_nli_mode_keeps_existing_phase4_result_shape(self):
        pipeline, _, _ = self.make_pipeline("First claim.")
        phase4 = FakePhase4Verifier()
        with patch.object(pipeline, "_create_phase4_verifier", return_value=phase4):
            result = pipeline.run("Question?", verification_mode="nli")
        self.assertEqual(result["claim_verification_results"][0]["verdict"], "supported")
        self.assertIn("max_entailment_score", result["claim_verification_results"][0])

    def test_invalid_verification_mode_raises(self):
        pipeline, _, _ = self.make_pipeline("First claim.")
        with self.assertRaisesRegex(ValueError, "verification_mode"):
            pipeline.run("Question?", verification_mode="other")

    def test_empty_claims_do_not_initialize_verifiers(self):
        pipeline, _, _ = self.make_pipeline("")
        with patch("src.rag.pipeline.BaselineVerifier") as baseline_ctor:
            result = pipeline.run("Question?", verification_mode="combined")
        self.assertEqual(result["extracted_claims"], [])
        self.assertEqual(result["claim_verification_results"], [])
        baseline_ctor.assert_not_called()
        self.assertEqual(result["overall_summary"]["total_claims"], 0)

    def test_combined_mode_is_available_in_cli_parser(self):
        args = create_argument_parser().parse_args(
            ["--verification-mode", "combined"]
        )
        self.assertEqual(args.verification_mode, "combined")

    def test_run_question_accepts_combined_configuration(self):
        config = {
            "knowledge_base": "knowledge.csv",
            "top_k": 3,
            "generator": "extractive",
            "verification_evidence": "top_1",
            "retrieval_method": "tfidf",
            "verification_mode": "combined",
        }
        expected = {"verification_mode": "combined"}
        with patch("src.rag.run_rag.BaselineRAG") as rag_class:
            rag_class.return_value.run.return_value = expected
            result = run_question("Question?", config)
        self.assertEqual(result, expected)
        self.assertEqual(
            rag_class.return_value.run.call_args.kwargs["verification_mode"],
            "combined",
        )

    def test_cli_displays_combined_verdict_baseline_and_evidence(self):
        result = {
            "question": "Question?",
            "retrieval_method": "tfidf",
            "retrieved_contexts": [],
            "generated_answer": "First claim.",
            "extracted_claims": ["First claim."],
            "claim_verification_results": [
                {
                    "claim_text": "First claim.",
                    "final_verdict": "supported",
                    "baseline_result": {
                        "prediction": "contradicted",
                        "confidence": 0.7,
                        "probabilities": {
                            "supported": 0.2,
                            "contradicted": 0.7,
                            "unverifiable": 0.1,
                        },
                        "disagreement": True,
                    },
                    "phase4_result": {
                        "semantic_similarity": 0.9,
                        "max_entailment_score": 0.9,
                        "max_contradiction_score": 0.02,
                        "max_neutral_score": 0.08,
                        "evidence_conflict": False,
                        "evidence_used": [
                            {
                                "source_document_id": "doc_001",
                                "document_id": "doc_001_sentence_1",
                                "text": "Supporting evidence.",
                                "entailment_score": 0.9,
                                "contradiction_score": 0.02,
                            }
                        ],
                        "nli_evidence_scores": [
                            {
                                "source_document_id": "doc_001",
                                "document_id": "doc_001_sentence_1",
                                "text": "Supporting evidence.",
                                "entailment_score": 0.9,
                                "contradiction_score": 0.02,
                                "neutral_score": 0.08,
                                "probabilities": {
                                    "entailment": 0.9,
                                    "contradiction": 0.02,
                                    "neutral": 0.08,
                                },
                            }
                        ],
                    },
                    "evidence": {
                        "document_id": "doc_001",
                        "sentence_id": "doc_001_sentence_1",
                        "text": "Supporting evidence.",
                    },
                    "verification_reason": "Evidence supports the claim.",
                }
            ],
            "verification_mode": "combined",
        }
        output = StringIO()
        with redirect_stdout(output):
            display_result(result)
        rendered = output.getvalue()
        for expected in (
            "First claim.",
            "SUPPORTED",
            "CONTRADICTED",
            "True",
            "independent maxima, not one distribution",
            "Per-evidence probabilities",
            "Supporting evidence.",
            "OVERALL RESULT",
        ):
            self.assertIn(expected, rendered)


if __name__ == "__main__":
    unittest.main()
