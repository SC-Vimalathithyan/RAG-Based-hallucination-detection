"""Combine baseline predictions with authoritative Phase 4 verification."""

from collections.abc import Mapping
import math
from typing import Any

from .claim_extractor import extract_claims
from .verifier import VALID_LABELS


class CombinedVerifier:
    """Run the baseline and Phase 4 verifiers for each answer claim.

    Phase 4 supplies the final verdict. Baseline predictions and probabilities
    are retained for comparison and never affect that verdict.
    """

    def __init__(self, baseline_verifier: Any, phase4_verifier: Any) -> None:
        if not callable(getattr(baseline_verifier, "verify", None)):
            raise TypeError("baseline_verifier must provide a verify method")
        if not callable(getattr(phase4_verifier, "verify_answer", None)):
            raise TypeError("phase4_verifier must provide a verify_answer method")
        self.baseline_verifier = baseline_verifier
        self.phase4_verifier = phase4_verifier

    def verify_answer(
        self,
        answer: str,
        retrieved_contexts: list[dict[str, Any]],
        claims: list[str] | None = None,
        baseline_evidence_mode: str = "top_1",
    ) -> list[dict[str, Any]]:
        """Return combined claim results, preserving Phase 4 as authoritative."""
        if not isinstance(answer, str):
            raise TypeError("answer must be a string")
        if not isinstance(retrieved_contexts, list):
            raise TypeError("retrieved_contexts must be a list")
        for index, context in enumerate(retrieved_contexts):
            if not isinstance(context, Mapping):
                raise TypeError(f"retrieved_contexts[{index}] must be a mapping")
        if baseline_evidence_mode not in {"top_1", "combined"}:
            raise ValueError("baseline_evidence_mode must be 'top_1' or 'combined'")

        claim_list = extract_claims(answer) if claims is None else claims
        if not isinstance(claim_list, list):
            raise TypeError("claims must be a list of non-empty strings")
        for index, claim in enumerate(claim_list):
            if not isinstance(claim, str) or not claim.strip():
                raise ValueError(f"claims[{index}] must be a non-empty string")
        if not claim_list:
            return []

        if baseline_evidence_mode == "top_1":
            baseline_evidence = (
                str(retrieved_contexts[0].get("text", ""))
                if retrieved_contexts
                else ""
            )
        else:
            baseline_evidence = "\n".join(
                str(context.get("text", "")) for context in retrieved_contexts
            )

        phase4_results = self.phase4_verifier.verify_answer(
            answer, retrieved_contexts, claims=claim_list
        )
        if not isinstance(phase4_results, list):
            raise ValueError("Phase 4 verifier must return a list of results")
        if len(phase4_results) != len(claim_list):
            raise ValueError(
                "Phase 4 result count does not match the number of claims "
                f"({len(phase4_results)} != {len(claim_list)})"
            )

        combined: list[dict[str, Any]] = []
        for index, (claim, phase4_result) in enumerate(
            zip(claim_list, phase4_results), start=1
        ):
            if not isinstance(phase4_result, Mapping):
                raise ValueError(f"Phase 4 result {index} must be a mapping")
            required_phase4_fields = {
                "semantic_similarity",
                "max_entailment_score",
                "max_contradiction_score",
                "max_neutral_score",
                "evidence_conflict",
                "verification_reason",
                "evidence_document_id",
                "evidence_sentence_id",
                "evidence_text",
            }
            missing_fields = required_phase4_fields.difference(phase4_result)
            if missing_fields:
                missing = ", ".join(sorted(missing_fields))
                raise ValueError(
                    f"Phase 4 result {index} is missing required fields: {missing}"
                )
            phase4_verdict = phase4_result.get("verdict")
            if not isinstance(phase4_verdict, str) or phase4_verdict not in VALID_LABELS:
                raise ValueError(
                    f"Phase 4 result {index} has invalid verdict: "
                    f"{phase4_verdict!r}"
                )

            baseline_result = self.baseline_verifier.verify(
                claim, baseline_evidence
            )
            baseline_result = self._validate_baseline_result(
                baseline_result, index
            )
            baseline_prediction = baseline_result["prediction"]

            phase4_copy = dict(phase4_result)
            evidence = {
                "document_id": phase4_result.get("evidence_document_id"),
                "sentence_id": phase4_result.get("evidence_sentence_id"),
                "text": phase4_result.get("evidence_text", ""),
            }
            combined.append(
                {
                    "claim_id": phase4_result.get(
                        "claim_id", f"claim_{index:03d}"
                    ),
                    "claim_text": phase4_result.get("claim_text", claim),
                    "final_verdict": phase4_verdict,
                    "baseline_result": {
                        "prediction": baseline_prediction,
                        "confidence": baseline_result["confidence"],
                        "probabilities": baseline_result["probabilities"],
                        "disagreement": baseline_prediction != phase4_verdict,
                    },
                    "phase4_result": phase4_copy,
                    "evidence": evidence,
                    "verification_reason": phase4_result.get(
                        "verification_reason", ""
                    ),
                }
            )
        return combined

    @staticmethod
    def _validate_baseline_result(
        result: Any, claim_index: int
    ) -> dict[str, Any]:
        """Validate and normalize the baseline output needed by the schema."""
        if not isinstance(result, Mapping):
            raise ValueError(f"Baseline result {claim_index} must be a mapping")
        prediction = result.get("prediction")
        if not isinstance(prediction, str) or prediction not in VALID_LABELS:
            raise ValueError(
                f"Baseline result {claim_index} has invalid prediction: "
                f"{prediction!r}"
            )
        confidence = result.get("confidence")
        if (
            not isinstance(confidence, (int, float))
            or isinstance(confidence, bool)
            or not math.isfinite(confidence)
            or not 0.0 <= confidence <= 1.0
        ):
            raise ValueError(
                f"Baseline result {claim_index} must include finite confidence"
            )
        probabilities = result.get("probabilities")
        if not isinstance(probabilities, Mapping):
            raise ValueError(
                f"Baseline result {claim_index} must include a probability mapping"
            )
        normalized_probabilities: dict[str, float] = {}
        for label, value in probabilities.items():
            if (
                label not in VALID_LABELS
                or not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or not 0.0 <= value <= 1.0
            ):
                raise ValueError(
                    f"Baseline result {claim_index} has an invalid probability"
                )
            normalized_probabilities[str(label)] = float(value)
        if set(normalized_probabilities) != VALID_LABELS:
            raise ValueError(
                f"Baseline result {claim_index} must include probabilities "
                "for supported, contradicted, and unverifiable"
            )
        return {
            "prediction": prediction,
            "confidence": float(confidence),
            "probabilities": normalized_probabilities,
        }
