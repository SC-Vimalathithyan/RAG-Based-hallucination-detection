import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.rag.retriever import TfidfRetriever


class TfidfRetrieverTests(unittest.TestCase):
    def test_python_query_ranks_python_document_first(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "knowledge.csv"
            pd.DataFrame(
                [
                    {
                        "document_id": "python",
                        "domain": "computer_science",
                        "text": "Python was created by Guido van Rossum.",
                    },
                    {
                        "document_id": "mars",
                        "domain": "astronomy",
                        "text": "Mars is the fourth planet from the Sun.",
                    },
                ]
            ).to_csv(path, index=False)
            retriever = TfidfRetriever(path, top_k=1)
            results = retriever.retrieve("Who created Python?")

        self.assertEqual(results[0]["document_id"], "python")
        self.assertGreater(results[0]["retrieval_score"], 0)


if __name__ == "__main__":
    unittest.main()
