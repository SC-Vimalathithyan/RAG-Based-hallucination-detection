"""TF-IDF retrieval over the project's small CSV knowledge base."""

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TfidfRetriever:
    """Retrieve the most query-relevant rows from a CSV knowledge base."""

    REQUIRED_COLUMNS = ("document_id", "domain", "text")

    def __init__(self, knowledge_base_path: str | Path, top_k: int = 3) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        self.knowledge_base_path = Path(knowledge_base_path)
        if not self.knowledge_base_path.is_file():
            raise FileNotFoundError(f"Knowledge base not found: {self.knowledge_base_path}")

        self.documents = pd.read_csv(self.knowledge_base_path)
        missing = set(self.REQUIRED_COLUMNS) - set(self.documents.columns)
        if missing:
            raise ValueError(
                "Knowledge base is missing required columns: "
                + ", ".join(sorted(missing))
            )
        self.documents = self.documents.dropna(subset=["text"]).reset_index(drop=True)
        if self.documents.empty:
            raise ValueError("Knowledge base contains no documents with text")

        self.top_k = top_k
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.document_vectors = self.vectorizer.fit_transform(
            self.documents["text"].astype(str)
        )

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """Return relevant documents sorted by descending cosine similarity."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        limit = self.top_k if top_k is None else top_k
        if limit < 1:
            raise ValueError("top_k must be at least 1")

        query_vector = self.vectorizer.transform([query.strip()])
        scores = cosine_similarity(query_vector, self.document_vectors).ravel()
        ranked_indices = sorted(
            range(len(scores)), key=lambda index: (-scores[index], index)
        )
        results: list[dict[str, Any]] = []
        for index in ranked_indices:
            score = float(scores[index])
            if score <= 0:
                continue
            row = self.documents.iloc[index]
            results.append(
                {
                    "document_id": str(row["document_id"]),
                    "domain": str(row["domain"]),
                    "text": str(row["text"]),
                    "retrieval_score": score,
                }
            )
            if len(results) >= limit:
                break
        return results
