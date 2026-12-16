import unittest

from src.rag.verifier import BaselineVerifier, VALID_LABELS


class BaselineVerifierTests(unittest.TestCase):
    def test_existing_model_returns_prediction_and_probabilities(self):
        verifier = BaselineVerifier()
        result = verifier.verify(
            "Python was created by Guido van Rossum.",
            "Python was created by Guido van Rossum and first released in 1991.",
        )
        self.assertIn(result["prediction"], VALID_LABELS)
        self.assertGreaterEqual(result["confidence"], 0)
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=5)
        self.assertEqual(set(result["probabilities"]), VALID_LABELS)


if __name__ == "__main__":
    unittest.main()
