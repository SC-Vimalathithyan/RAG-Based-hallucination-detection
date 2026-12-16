"""Claim-level integration of semantic relevance and NLI verification."""

from typing import Any

from .claim_extractor import extract_claims
from .nli_verifier import NLIVerifier
from .semantic_verifier import SemanticVerifier


class Phase4Verifier:
    """Use semantic similarity to select relevant evidence and NLI to decide."""

    def __init__(
        self,
        semantic_verifier: SemanticVerifier,
        nli_verifier: NLIVerifier,
    ) -> None:
        self.semantic_verifier = semantic_verifier
        self.nli_verifier = nli_verifier

    def verify_answer(
        self,
        answer: str,
        retrieved_contexts: list[dict[str, Any]],
        claims: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        claims = extract_claims(answer) if claims is None else claims
        results: list[dict[str, Any]] = []
        for index, claim in enumerate(claims, start=1):
            semantic = self.semantic_verifier.analyze(claim, retrieved_contexts)
            relevant = [
                {
                    "document_id": item["document_id"],
                    "text": item["text"],
                }
                for item in semantic["evidence_scores"]
                if item["relevance_status"] == "relevant"
            ]
            if relevant:
                nli = self.nli_verifier.verify(claim, relevant)
            else:
                nli = {
                    "verdict": "unverifiable",
                    "entailment_score": 0.0,
                    "contradiction_score": 0.0,
                    "neutral_score": 1.0,
                    "evidence_used": [],
                    "verification_reason": (
                        "No retrieved passage met the configured semantic "
                        "relevance threshold; no NLI verdict was forced."
                    ),
                    "evidence_conflict": False,
                }
            used = nli.get("evidence_used", [])
            primary_evidence = used[0] if used else None
            support_docs = [
                item
                for item in nli.get("all_evidence_scores", [])
                if item["entailment_score"]
                >= self.nli_verifier.confidence_thresholds["entailment"]
            ]
            result = {
                "claim_id": f"claim_{index:03d}",
                "claim_text": claim,
                "verdict": nli["verdict"],
                "semantic_similarity": semantic["semantic_similarity"],
                "semantic_evidence_scores": semantic["evidence_scores"],
                "entailment_score": nli["entailment_score"],
                "contradiction_score": nli["contradiction_score"],
                "neutral_score": nli["neutral_score"],
                "supporting_evidence": support_docs,
                "evidence_document_id": (
                    primary_evidence["document_id"]
                    if primary_evidence
                    else semantic.get("evidence_document_id")
                ),
                "evidence_text": (
                    primary_evidence["text"]
                    if primary_evidence
                    else semantic.get("evidence_text", "")
                ),
                "evidence_used": used,
                "nli_evidence_scores": nli.get("all_evidence_scores", []),
                "verification_reason": nli["verification_reason"],
                "evidence_conflict": nli.get("evidence_conflict", False),
            }
            results.append(result)
        return results


def summarize_verification(results: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {label: 0 for label in ("supported", "contradicted", "unverifiable")}
    for result in results:
        verdict = result.get("verdict")
        if verdict in counts:
            counts[verdict] += 1
    return {
        "total_claims": len(results),
        **counts,
        "potentially_unsupported": counts["contradicted"] + counts["unverifiable"],
    }
