import unittest

import numpy as np

from src.rag.semantic_verifier import SemanticVerifier


class FakeEmbeddingModel:
    def encode(self, texts, **kwargs):
        return np.asarray(
            [[1.0, 0.0] if "python" in text.lower() else [0.0, 1.0] for text in texts],
            dtype=np.float32,
        )


class SemanticVerifierTests(unittest.TestCase):
    def test_selects_best_evidence_and_marks_relevance(self):
        verifier = SemanticVerifier(FakeEmbeddingModel(), similarity_threshold=0.5)
        result = verifier.analyze(
            "Python is a language.",
            [
                {"document_id": "other", "text": "Water is a liquid."},
                {"document_id": "py", "text": "Python is a language."},
            ],
        )
        self.assertEqual(result["evidence_document_id"], "py")
        self.assertEqual(result["relevance_status"], "relevant")
        self.assertAlmostEqual(result["semantic_similarity"], 1.0)

    def test_missing_evidence_is_explicit(self):
        result = SemanticVerifier(FakeEmbeddingModel()).analyze("Claim.", [])
        self.assertEqual(result["relevance_status"], "no_evidence")
        self.assertIsNone(result["evidence_document_id"])


if __name__ == "__main__":
    unittest.main()
