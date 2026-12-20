"""Unit tests for combining baseline and Phase 4 claim verification."""

import unittest
from unittest.mock import Mock

from src.rag.combined_verifier import CombinedVerifier


def make_phase4_result(
    claim,
    verdict="supported",
    claim_id="claim_001",
    evidence_conflict=False,
):
    evidence = {
        "document_id": "doc_001_sentence_1",
        "source_document_id": "doc_001",
        "text": "Evidence sentence.",
        "entailment_score": 0.91,
        "contradiction_score": 0.02,
        "neutral_score": 0.07,
        "probabilities": {
            "entailment": 0.91,
            "contradiction": 0.02,
            "neutral": 0.07,
        },
    }
    return {
        "claim_id": claim_id,
        "claim_text": claim,
        "verdict": verdict,
        "semantic_similarity": 0.88,
        "semantic_evidence_scores": [{"document_id": "doc_001"}],
        "sentence_semantic_similarity": 0.91,
        "sentence_semantic_evidence_scores": [evidence],
        "max_entailment_score": 0.91,
        "max_contradiction_score": 0.02,
        "max_neutral_score": 0.07,
        "evidence_document_id": "doc_001",
        "evidence_sentence_id": "doc_001_sentence_1",
        "evidence_text": "Evidence sentence.",
        "evidence_used": [evidence],
        "nli_evidence_scores": [evidence],
        "verification_reason": "Phase 4 reason.",
        "evidence_conflict": evidence_conflict,
    }


class CombinedVerifierTests(unittest.TestCase):
    def setUp(self):
        self.baseline = Mock()
        self.baseline.verify.return_value = {
            "prediction": "supported",
            "confidence": 0.8,
            "probabilities": {
                "supported": 0.8,
                "contradicted": 0.1,
                "unverifiable": 0.1,
            },
        }
        self.phase4 = Mock()
        self.phase4.verify_answer.side_effect = lambda answer, contexts, claims: [
            make_phase4_result(claim, claim_id=f"claim_{index:03d}")
            for index, claim in enumerate(claims, start=1)
        ]
        self.verifier = CombinedVerifier(self.baseline, self.phase4)
        self.contexts = [
            {"document_id": "doc_001", "text": "First evidence."},
            {"document_id": "doc_002", "text": "Second evidence."},
        ]

    def test_supported_claim_uses_phase4_verdict(self):
        result = self.verifier.verify_answer(
            "Claim.", self.contexts, claims=["Claim."]
        )[0]
        self.assertEqual(result["final_verdict"], "supported")

    def test_contradicted_claim(self):
        self.phase4.verify_answer.side_effect = None
        self.phase4.verify_answer.return_value = [
            make_phase4_result("Claim.", verdict="contradicted")
        ]
        result = self.verifier.verify_answer(
            "Claim.", self.contexts, claims=["Claim."]
        )[0]
        self.assertEqual(result["final_verdict"], "contradicted")

    def test_unverifiable_claim(self):
        self.phase4.verify_answer.side_effect = None
        self.phase4.verify_answer.return_value = [
            make_phase4_result("Claim.", verdict="unverifiable")
        ]
        result = self.verifier.verify_answer(
            "Claim.", [], claims=["Claim."]
        )[0]
        self.assertEqual(result["final_verdict"], "unverifiable")

    def test_agreement_is_recorded(self):
        result = self.verifier.verify_answer(
            "Claim.", self.contexts, claims=["Claim."]
        )[0]
        self.assertFalse(result["baseline_result"]["disagreement"])

    def test_disagreement_is_recorded(self):
        self.baseline.verify.return_value["prediction"] = "contradicted"
        result = self.verifier.verify_answer(
            "Claim.", self.contexts, claims=["Claim."]
        )[0]
        self.assertTrue(result["baseline_result"]["disagreement"])

    def test_baseline_never_overrides_phase4_verdict(self):
        self.baseline.verify.return_value["prediction"] = "supported"
        self.phase4.verify_answer.side_effect = None
        self.phase4.verify_answer.return_value = [
            make_phase4_result("Claim.", verdict="contradicted")
        ]
        result = self.verifier.verify_answer(
            "Claim.", self.contexts, claims=["Claim."]
        )[0]
        self.assertEqual(result["final_verdict"], "contradicted")

    def test_evidence_conflict_is_preserved(self):
        self.phase4.verify_answer.side_effect = None
        self.phase4.verify_answer.return_value = [
            make_phase4_result(
                "Claim.", verdict="unverifiable", evidence_conflict=True
            )
        ]
        result = self.verifier.verify_answer(
            "Claim.", self.contexts, claims=["Claim."]
        )[0]
        self.assertTrue(result["phase4_result"]["evidence_conflict"])
        self.assertEqual(result["final_verdict"], "unverifiable")

    def test_missing_evidence_is_supported_as_empty_baseline_input(self):
        self.verifier.verify_answer("Claim.", [], claims=["Claim."])
        self.baseline.verify.assert_called_once_with("Claim.", "")

    def test_empty_claims_returns_empty_results_without_verification(self):
        result = self.verifier.verify_answer("", self.contexts, claims=[])
        self.assertEqual(result, [])
        self.phase4.verify_answer.assert_not_called()
        self.baseline.verify.assert_not_called()

    def test_top_1_evidence_mode(self):
        self.verifier.verify_answer(
            "Claim.", self.contexts, claims=["Claim."],
            baseline_evidence_mode="top_1",
        )
        self.baseline.verify.assert_called_once_with("Claim.", "First evidence.")

    def test_combined_evidence_mode(self):
        self.verifier.verify_answer(
            "Claim.", self.contexts, claims=["Claim."],
            baseline_evidence_mode="combined",
        )
        self.baseline.verify.assert_called_once_with(
            "Claim.", "First evidence.\nSecond evidence."
        )

    def test_invalid_evidence_mode_raises(self):
        with self.assertRaisesRegex(ValueError, "baseline_evidence_mode"):
            self.verifier.verify_answer(
                "Claim.", [], claims=["Claim."], baseline_evidence_mode="all"
            )

    def test_invalid_baseline_prediction_raises(self):
        self.baseline.verify.return_value["prediction"] = "unknown"
        with self.assertRaisesRegex(ValueError, "invalid prediction"):
            self.verifier.verify_answer("Claim.", [], claims=["Claim."])

    def test_invalid_phase4_verdict_raises(self):
        self.phase4.verify_answer.side_effect = None
        self.phase4.verify_answer.return_value = [
            make_phase4_result("Claim.", verdict="unknown")
        ]
        with self.assertRaisesRegex(ValueError, "invalid verdict"):
            self.verifier.verify_answer("Claim.", [], claims=["Claim."])

    def test_multiple_claims_preserve_result_order_and_ids(self):
        claims = ["First.", "Second."]
        result = self.verifier.verify_answer("Answer", self.contexts, claims=claims)
        self.assertEqual([item["claim_text"] for item in result], claims)
        self.assertEqual(
            [item["claim_id"] for item in result], ["claim_001", "claim_002"]
        )
        self.assertEqual(self.baseline.verify.call_count, 2)

    def test_evidence_provenance_and_text_are_preserved(self):
        result = self.verifier.verify_answer(
            "Claim.", self.contexts, claims=["Claim."]
        )[0]
        self.assertEqual(result["evidence"]["document_id"], "doc_001")
        self.assertEqual(
            result["evidence"]["sentence_id"], "doc_001_sentence_1"
        )
        self.assertEqual(result["evidence"]["text"], "Evidence sentence.")
        self.assertIn("nli_evidence_scores", result["phase4_result"])
        self.assertEqual(
            result["phase4_result"]["nli_evidence_scores"][0]["probabilities"],
            {"entailment": 0.91, "contradiction": 0.02, "neutral": 0.07},
        )

    def test_malformed_phase4_result_count_raises(self):
        self.phase4.verify_answer.side_effect = None
        self.phase4.verify_answer.return_value = []
        with self.assertRaisesRegex(ValueError, "result count"):
            self.verifier.verify_answer("Claim.", [], claims=["Claim."])

    def test_malformed_phase4_fields_raise(self):
        self.phase4.verify_answer.side_effect = None
        self.phase4.verify_answer.return_value = [{"verdict": "supported"}]
        with self.assertRaisesRegex(ValueError, "missing required fields"):
            self.verifier.verify_answer("Claim.", [], claims=["Claim."])

    def test_claims_are_extracted_when_omitted(self):
        result = self.verifier.verify_answer("First. Second.", self.contexts)
        self.assertEqual(
            [item["claim_text"] for item in result], ["First.", "Second."]
        )


if __name__ == "__main__":
    unittest.main()
