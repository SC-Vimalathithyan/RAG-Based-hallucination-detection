
"""Claim-level integration of sentence-level semantic relevance and NLI."""

import re
from typing import Any

from .claim_extractor import extract_claims
from .nli_verifier import NLIVerifier
from .semantic_verifier import SemanticVerifier


class Phase4Verifier:
    """Select relevant evidence sentences and verify claims using NLI."""

    def __init__(
        self,
        semantic_verifier: SemanticVerifier,
        nli_verifier: NLIVerifier,
    ) -> None:
        self.semantic_verifier = semantic_verifier
        self.nli_verifier = nli_verifier

    @staticmethod
    def _split_into_sentences(
        document: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Split a document into traceable sentence-level evidence."""
        text = str(document.get("text", "")).strip()
        document_id = str(document.get("document_id", ""))

        if not text:
            return []

        # Split after sentence-ending punctuation followed by whitespace.
        parts = re.split(r"(?<=[.!?])\s+", text)

        sentences = []
        for index, part in enumerate(parts, start=1):
            sentence = part.strip()
            if not sentence:
                continue

            sentences.append(
                {
                    "document_id": f"{document_id}_sentence_{index}",
                    "source_document_id": document_id,
                    "sentence_index": index,
                    "text": sentence,
                }
            )

        return sentences

    def verify_answer(
        self,
        answer: str,
        retrieved_contexts: list[dict[str, Any]],
        claims: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        claims = extract_claims(answer) if claims is None else claims
        results: list[dict[str, Any]] = []

        for index, claim in enumerate(claims, start=1):

            # Stage 1: Identify relevant documents.
            document_semantic = self.semantic_verifier.analyze(
                claim, retrieved_contexts
            )

            relevant_documents = [
                item
                for item in document_semantic["evidence_scores"]
                if item["relevance_status"] == "relevant"
            ]

            # Stage 2: Split relevant documents into sentences.
            sentence_evidence = []
            for document in relevant_documents:
                sentence_evidence.extend(
                    self._split_into_sentences(document)
                )

            # Stage 3: Score individual sentences.
            sentence_semantic = self.semantic_verifier.analyze(
                claim, sentence_evidence
            )

            relevant_sentences = [
                item
                for item in sentence_semantic["evidence_scores"]
                if item["relevance_status"] == "relevant"
            ]

            if relevant_sentences:
                nli = self.nli_verifier.verify(
                    claim,
                    relevant_sentences,
                )
            else:
                nli = {
                    "verdict": "unverifiable",
                    "entailment_score": 0.0,
                    "contradiction_score": 0.0,
                    "neutral_score": 1.0,
                    "evidence_used": [],
                    "all_evidence_scores": [],
                    "verification_reason": (
                        "No evidence sentence met the configured semantic "
                        "relevance threshold; no NLI verdict was forced."
                    ),
                    "evidence_conflict": False,
                }

            # Map sentence IDs back to their original document IDs.
            sentence_metadata = {
                item["document_id"]: item
                for item in sentence_evidence
            }

            def add_source_metadata(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
                enriched = []
                for item in items:
                    metadata = sentence_metadata.get(
                        item.get("document_id"), {}
                    )
                    enriched.append(
                        {
                            **item,
                            "source_document_id": metadata.get(
                                "source_document_id"
                            ),
                            "sentence_index": metadata.get(
                                "sentence_index"
                            ),
                        }
                    )
                return enriched

            used = add_source_metadata(nli.get("evidence_used", []))
            all_nli_scores = add_source_metadata(
                nli.get("all_evidence_scores", [])
            )

            primary_evidence = used[0] if used else None

            support_docs = [
                item
                for item in all_nli_scores
                if item["entailment_score"]
                >= self.nli_verifier.confidence_thresholds["entailment"]
            ]

            result = {
                "claim_id": f"claim_{index:03d}",
                "claim_text": claim,
                "verdict": nli["verdict"],

                # Preserve document-level relevance information.
                "semantic_similarity": (
                    document_semantic["semantic_similarity"]
                ),
                "semantic_evidence_scores": (
                    document_semantic["evidence_scores"]
                ),

                # Add sentence-level relevance information.
                "sentence_semantic_similarity": (
                    sentence_semantic["semantic_similarity"]
                ),
                "sentence_semantic_evidence_scores": (
                    sentence_semantic["evidence_scores"]
                ),

                "entailment_score": nli["entailment_score"],
                "contradiction_score": nli["contradiction_score"],
                "neutral_score": nli["neutral_score"],
                "supporting_evidence": support_docs,

                "evidence_document_id": (
                    primary_evidence["source_document_id"]
                    if primary_evidence
                    else document_semantic.get("evidence_document_id")
                ),
                "evidence_sentence_id": (
                    primary_evidence["document_id"]
                    if primary_evidence
                    else None
                ),
                "evidence_text": (
                    primary_evidence["text"]
                    if primary_evidence
                    else ""
                ),

                "evidence_used": used,
                "nli_evidence_scores": all_nli_scores,
                "verification_reason": nli["verification_reason"],
                "evidence_conflict": nli.get(
                    "evidence_conflict", False
                ),
            }

            results.append(result)

        return results


def summarize_verification(
    results: list[dict[str, Any]]
) -> dict[str, Any]:
    counts = {
        label: 0
        for label in ("supported", "contradicted", "unverifiable")
    }

    for result in results:
        verdict = result.get("verdict")
        if verdict in counts:
            counts[verdict] += 1

    return {
        "total_claims": len(results),
        **counts,
        "potentially_unsupported": (
            counts["contradicted"] + counts["unverifiable"]
        ),
    }
