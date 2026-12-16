import tempfile
import unittest
from pathlib import Path

from src.rag.retrieval_comparison import (
    compare_retrievers,
    create_annotation_template,
    load_annotations,
    retrieval_metrics,
)


class RetrievalComparisonTests(unittest.TestCase):
    def test_metric_calculations(self):
        retrieved = [{"document_id": "a"}, {"document_id": "b"}]
        scores = retrieval_metrics(retrieved, {"b", "c"}, 3)
        self.assertAlmostEqual(scores["precision_at_3"], 1 / 3)
        self.assertAlmostEqual(scores["recall_at_3"], 1 / 2)
        self.assertAlmostEqual(scores["reciprocal_rank"], 1 / 2)

    def test_blank_template_does_not_invent_relevance(self):
        with tempfile.TemporaryDirectory() as directory:
            path = create_annotation_template(
                [{"query_id": "q1", "query": "Who created Python?"}],
                Path(directory) / "annotations.csv",
            )
            self.assertEqual(load_annotations(path), {})

    def test_writes_comparison_outputs_with_unlabeled_metrics_undefined(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            result = compare_retrievers(
                root / "data/processed/knowledge_base.csv",
                [{"query_id": "q1", "query": "Who created Python?"}],
                {},
                directory,
            )
            self.assertIsNone(result["methods"]["tfidf"]["top_k"]["1"]["mrr"])
            self.assertTrue((Path(directory) / "retrieval_metrics.csv").is_file())
            self.assertTrue((Path(directory) / "retrieval_metrics.json").is_file())


if __name__ == "__main__":
    unittest.main()
