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

    def test_bullets_headings_and_filler(self):
        claims = extract_claims(
            "### Answer\nHere is the answer:\n"
            "- Python was created by Guido van Rossum.\n"
            "2. It was released in 1991.\nI hope this helps."
        )
        self.assertEqual(
            claims,
            [
                "Python was created by Guido van Rossum.",
                "It was released in 1991.",
            ],
        )

    def test_splits_clear_multi_claim_clauses(self):
        claims = extract_claims(
            "The Taj Mahal is in Agra, and it is in India; construction began in 1632."
        )
        self.assertEqual(len(claims), 3)
        self.assertEqual(claims[1], "it is in India")


if __name__ == "__main__":
    unittest.main()
