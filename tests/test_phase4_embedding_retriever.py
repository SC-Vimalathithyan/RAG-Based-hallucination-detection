import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.rag.embedding_retriever import EmbeddingRetriever


class FakeEmbeddingModel:
    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append(list(texts))
        vectors = []
        for text in texts:
            lowered = text.lower()
            if "python" in lowered:
                vectors.append([1.0, 0.0, 0.0])
            elif "taj" in lowered or "agra" in lowered:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return np.asarray(vectors, dtype=np.float32)


class EmbeddingRetrieverTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "kb.csv"
        pd.DataFrame(
            [
                {"document_id": "py", "domain": "cs", "text": "Python language"},
                {"document_id": "taj", "domain": "history", "text": "Taj Mahal Agra"},
                {"document_id": "water", "domain": "science", "text": "Water freezes"},
            ]
        ).to_csv(self.path, index=False)
        self.model = FakeEmbeddingModel()
        self.retriever = EmbeddingRetriever(
            self.path, model=self.model, top_k=3, minimum_relevance=0.2
        )
    
    def test_creates_embedding_cache(self):
        cache_dir = Path(self.temp.name) / "embedding_cache"

        EmbeddingRetriever(
            self.path,
            model=self.model,
            embedding_cache_directory=cache_dir,
        )

        cache_files = list(cache_dir.glob("*.npy"))
        metadata_files = list(cache_dir.glob("*.json"))

        self.assertEqual(len(cache_files), 1)
        self.assertEqual(len(metadata_files), 1)

    def test_reuses_cached_embeddings(self):
        cache_dir = Path(self.temp.name) / "embedding_cache"

        EmbeddingRetriever(
            self.path,
            model=self.model,
            embedding_cache_directory=cache_dir,
        )

        second_model = FakeEmbeddingModel()

        EmbeddingRetriever(
            self.path,
            model=second_model,
            embedding_cache_directory=cache_dir,
        )

        self.assertEqual(len(second_model.calls), 0)

    def test_rebuilds_cache_when_corpus_changes(self):
        cache_dir = Path(self.temp.name) / "embedding_cache"

        EmbeddingRetriever(
            self.path,
            model=self.model,
            embedding_cache_directory=cache_dir,
        )

        updated_data = pd.read_csv(self.path)
        updated_data.loc[0, "text"] = "Python programming language updated"
        updated_data.to_csv(self.path, index=False)

        second_model = FakeEmbeddingModel()

        EmbeddingRetriever(
            self.path,
            model=second_model,
            embedding_cache_directory=cache_dir,
        )

        self.assertEqual(len(second_model.calls), 1)
        self.assertEqual(len(second_model.calls[0]), 3)


    def tearDown(self):
        self.temp.cleanup()

    def test_ranks_and_respects_top_k(self):
        results = self.retriever.retrieve("Python", top_k=1)
        self.assertEqual(results[0]["document_id"], "py")
        self.assertEqual(len(results), 1)

    def test_omits_below_threshold_documents(self):
        results = self.retriever.retrieve("Python", top_k=5)
        self.assertEqual([item["document_id"] for item in results], ["py"])

    def test_document_vectors_are_computed_once_per_instance(self):
        self.assertEqual(len(self.model.calls), 1)
        self.retriever.retrieve("Python")
        self.assertEqual(len(self.model.calls), 2)
        self.assertEqual(len(self.model.calls[0]), 3)

    def test_empty_query_is_rejected(self):
        with self.assertRaises(ValueError):
            self.retriever.retrieve(" ")

    def test_missing_knowledge_base_is_reported(self):
        with self.assertRaises(FileNotFoundError):
            EmbeddingRetriever(Path(self.temp.name) / "missing.csv", model=self.model)


if __name__ == "__main__":
    unittest.main()
