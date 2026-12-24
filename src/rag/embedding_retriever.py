
"""CPU-capable sentence-embedding retrieval with persistent corpus caching."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class EmbeddingRetriever:
    """Rank knowledge-base documents by cosine similarity to a query."""

    REQUIRED_COLUMNS = ("document_id", "domain", "text")

    def __init__(
        self,
        knowledge_base_path: str | Path,
        top_k: int = 3,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        model_cache_directory: str | Path | None = None,
        minimum_relevance: float = 0.35,
        model: Any | None = None,
        embedding_cache_directory: str | Path | None = None,
        batch_size: int = 32,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if not -1.0 <= minimum_relevance <= 1.0:
            raise ValueError("minimum_relevance must be between -1 and 1")

        self.knowledge_base_path = Path(knowledge_base_path)
        if not self.knowledge_base_path.is_file():
            raise FileNotFoundError(
                f"Knowledge base not found: {self.knowledge_base_path}"
            )

        self.documents = pd.read_csv(self.knowledge_base_path)
        missing = set(self.REQUIRED_COLUMNS) - set(self.documents.columns)
        if missing:
            raise ValueError(
                "Knowledge base is missing required columns: "
                + ", ".join(sorted(missing))
            )

        self.documents = self.documents.dropna(
            subset=["text"]
        ).reset_index(drop=True)

        if self.documents.empty:
            raise ValueError("Knowledge base contains no documents with text")

        self.top_k = top_k
        self.minimum_relevance = float(minimum_relevance)
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size

        self.model = model if model is not None else self.load_model(
            model_name, device, model_cache_directory
        )

        self.embedding_cache_directory = (
            Path(embedding_cache_directory)
            if embedding_cache_directory is not None
            else None
        )

        self.document_embeddings = self._load_or_create_embeddings()

        if len(self.document_embeddings) != len(self.documents):
            raise ValueError(
                "Embedding model returned an unexpected document count"
            )

    @staticmethod
    def load_model(
        model_name: str,
        device: str,
        model_cache_directory: str | Path | None,
    ) -> Any:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Embedding retrieval requires sentence-transformers. "
                "Install Phase 4 dependencies with: "
                "python -m pip install -r requirements-phase4.txt"
            ) from exc

        kwargs: dict[str, Any] = {"device": device}
        if model_cache_directory is not None:
            kwargs["cache_folder"] = str(model_cache_directory)

        try:
            return SentenceTransformer(model_name, **kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load embedding model {model_name!r} "
                f"on {device!r}: {exc}"
            ) from exc

    def _cache_fingerprint(self) -> str:
        """Fingerprint model settings and ordered corpus content."""
        digest = hashlib.sha256()
        digest.update(self.model_name.encode("utf-8"))
        digest.update(b"\0")

        for column in self.REQUIRED_COLUMNS:
            digest.update(column.encode("utf-8"))
            digest.update(b"\0")

        for row in self.documents[list(self.REQUIRED_COLUMNS)].itertuples(
            index=False, name=None
        ):
            for value in row:
                digest.update(str(value).encode("utf-8"))
                digest.update(b"\0")

        return digest.hexdigest()

    def _load_or_create_embeddings(self) -> np.ndarray:
        if self.embedding_cache_directory is None:
            return self._encode(
                self.documents["text"].astype(str).tolist()
            )

        self.embedding_cache_directory.mkdir(
            parents=True, exist_ok=True
        )

        fingerprint = self._cache_fingerprint()
        cache_path = (
            self.embedding_cache_directory
            / f"{self.model_name.replace('/', '_')}_{fingerprint[:16]}.npy"
        )
        metadata_path = cache_path.with_suffix(".json")

        if cache_path.is_file() and metadata_path.is_file():
            try:
                metadata = json.loads(
                    metadata_path.read_text(encoding="utf-8")
                )
                embeddings = np.load(cache_path, allow_pickle=False)

                if (
                    metadata.get("fingerprint") == fingerprint
                    and metadata.get("document_count") == len(self.documents)
                    and embeddings.ndim == 2
                    and embeddings.shape[0] == len(self.documents)
                    and np.isfinite(embeddings).all()
                ):
                    print(
                        f"Loaded cached document embeddings: "
                        f"{len(embeddings)}"
                    )
                    return embeddings.astype(np.float32, copy=False)

            except (OSError, ValueError, json.JSONDecodeError):
                pass

        print(
            f"Generating embeddings for {len(self.documents)} documents..."
        )

        embeddings = self._encode(
            self.documents["text"].astype(str).tolist(),show_progress_bar=True
        )

        temporary_path = cache_path.with_suffix(".tmp.npy")
        np.save(temporary_path, embeddings)
        temporary_path.replace(cache_path)

        metadata = {
            "fingerprint": fingerprint,
            "model_name": self.model_name,
            "document_count": len(self.documents),
            "embedding_dimension": int(embeddings.shape[1]),
            "batch_size": self.batch_size,
        }

        metadata_path.write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

        print(f"Saved document embedding cache: {cache_path}")

        return embeddings

    def _encode(
    self,
    texts: list[str],
    show_progress_bar: bool = False,
) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=show_progress_bar,
        )

        array = np.asarray(embeddings, dtype=np.float32)

        if array.ndim == 1:
            array = array.reshape(1, -1)

        if array.ndim != 2 or not np.isfinite(array).all():
            raise ValueError("Embedding model returned invalid embeddings")

        return array

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return positive-relevance documents sorted by cosine similarity."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")

        limit = self.top_k if top_k is None else top_k
        if limit < 1:
            raise ValueError("top_k must be at least 1")

        query_embedding = self._encode([query.strip()])[0]

        if query_embedding.shape[0] != self.document_embeddings.shape[1]:
            raise ValueError(
                "Query and document embedding dimensions do not match"
            )

        scores = self.document_embeddings @ query_embedding
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: (-float(scores[index]), index),
        )

        results: list[dict[str, Any]] = []

        for index in ranked_indices:
            score = float(scores[index])

            if score <= 0.0 or score < self.minimum_relevance:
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
