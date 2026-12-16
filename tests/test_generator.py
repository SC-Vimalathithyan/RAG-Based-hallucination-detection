import unittest

from src.rag.generator import ExtractiveGenerator


class ExtractiveGeneratorTests(unittest.TestCase):
    def test_returns_retrieved_evidence_without_empty_output(self):
        answer = ExtractiveGenerator().generate(
            "Who created Python?",
            [{"text": "Python was created by Guido van Rossum."}],
        )
        self.assertEqual(answer, "Python was created by Guido van Rossum.")

    def test_empty_context_returns_empty_answer(self):
        self.assertEqual(ExtractiveGenerator().generate("Question?", []), "")


if __name__ == "__main__":
    unittest.main()
