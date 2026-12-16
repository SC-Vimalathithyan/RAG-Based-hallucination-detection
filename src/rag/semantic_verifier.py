"""Semantic relevance scoring for claims against retrieved evidence."""

from typing import Any

import numpy as np


class SemanticVerifier:
    """Identify the most semantically relevant evidence for a claim.

    This score is an evidence-relevance signal only. It never establishes that
    a claim is true or false.
    """

    def __init__(
        self,
        embedding_model: Any,
        similarity_threshold: float = 0.35,
    ) -> None:
        if not -1.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between -1 and 1")
        self.embedding_model = embedding_model
        self.similarity_threshold = float(similarity_threshold)
        self._evidence_cache: dict[tuple[str, str], np.ndarray] = {}

    def _encode(self, texts: list[str]) -> np.ndarray:
        embeddings = self.embedding_model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        array = np.asarray(embeddings, dtype=np.float32)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        return array

    def analyze(self, claim: str, evidence_documents: list[dict[str, Any]]) -> dict[str, Any]:
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("claim must be a non-empty string")
        if not evidence_documents:
            return {
                "claim": claim.strip(),
                "evidence_document_id": None,
                "evidence_text": "",
                "semantic_similarity": 0.0,
                "relevance_status": "no_evidence",
                "evidence_scores": [],
            }

        claim_embedding = self._encode([claim.strip()])[0]
        uncached: list[tuple[str, str]] = []
        keys: list[tuple[str, str]] = []
        for document in evidence_documents:
            text = str(document.get("text", "")).strip()
            key = (str(document.get("document_id", "")), text)
            keys.append(key)
            if text and key not in self._evidence_cache:
                uncached.append(key)
        if uncached:
            encoded = self._encode([text for _, text in uncached])
            self._evidence_cache.update(zip(uncached, encoded))

        scores: list[dict[str, Any]] = []
        for document, key in zip(evidence_documents, keys):
            text = key[1]
            if not text:
                continue
            vector = self._evidence_cache[key]
            similarity = float(vector @ claim_embedding)
            scores.append(
                {
                    "document_id": str(document.get("document_id", "")),
                    "text": text,
                    "semantic_similarity": similarity,
                    "relevance_status": (
                        "relevant"
                        if similarity >= self.similarity_threshold
                        else "below_threshold"
                    ),
                }
            )
        scores.sort(key=lambda item: item["semantic_similarity"], reverse=True)
        best = scores[0] if scores else None
        return {
            "claim": claim.strip(),
            "evidence_document_id": best["document_id"] if best else None,
            "evidence_text": best["text"] if best else "",
            "semantic_similarity": best["semantic_similarity"] if best else 0.0,
            "relevance_status": best["relevance_status"] if best else "no_evidence",
            "evidence_scores": scores,
        }
