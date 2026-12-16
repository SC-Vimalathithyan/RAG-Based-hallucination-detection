import unittest

from src.rag.claim_extractor import extract_claims


class ClaimExtractorTests(unittest.TestCase):
    def test_splits_sentences_and_keeps_punctuation(self):
        claims = extract_claims(
            "Python was created by Guido van Rossum. "
            "It was first released in 1991."
        )
        self.assertEqual(len(claims), 2)
        self.assertEqual(claims[0], "Python was created by Guido van Rossum.")

    def test_empty_answer_returns_no_claims(self):
        self.assertEqual(extract_claims("  \n "), [])


if __name__ == "__main__":
    unittest.main()
