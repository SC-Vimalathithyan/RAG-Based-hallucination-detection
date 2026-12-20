"""Pretrained NLI verification with explicit label mapping and aggregation."""

from pathlib import Path
from typing import Any

import numpy as np


class NLIVerifier:
    """Evaluate evidence/claim pairs and aggregate evidence conservatively.

    A verdict requires the configured NLI probability threshold. Neutral does
    not imply contradiction. Simultaneous high entailment and contradiction
    from different passages is reported as an evidence conflict.

    Top-level ``max_*_score`` values are independent maxima over evidence
    passages. They do not form a probability distribution. Each item's
    ``probabilities`` mapping in ``all_evidence_scores`` is a per-passage
    distribution. When no usable passage is evaluated, the existing fallback
    values are 0.0, 0.0, and 1.0 for entailment, contradiction, and neutral.
    The fallback is not an observed NLI probability distribution.
    """

    CANONICAL_LABELS = {"entailment", "contradiction", "neutral"}

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-small",
        device: str = "cpu",
        maximum_evidence_length: int = 384,
        confidence_thresholds: dict[str, float] | None = None,
        aggregation_strategy: str = "threshold_conflict",
        model_cache_directory: str | Path | None = None,
        tokenizer: Any | None = None,
        model: Any | None = None,
    ) -> None:
        if maximum_evidence_length < 8:
            raise ValueError("maximum_evidence_length must be at least 8 tokens")
        self.model_name = model_name
        self.device = device
        self.maximum_evidence_length = maximum_evidence_length
        if aggregation_strategy != "threshold_conflict":
            raise ValueError(
                "aggregation_strategy must be 'threshold_conflict'"
            )
        self.aggregation_strategy = aggregation_strategy
        self.confidence_thresholds = confidence_thresholds or {
            "entailment": 0.75,
            "contradiction": 0.75,
        }
        for label in ("entailment", "contradiction"):
            value = self.confidence_thresholds.get(label)
            if value is None or not 0.0 <= value <= 1.0:
                raise ValueError(f"A 0..1 {label} confidence threshold is required")

        self._torch = None
        if tokenizer is None or model is None:
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
            except ImportError as exc:
                raise ImportError(
                    "NLI verification requires torch and transformers. Install Phase 4 "
                    "dependencies with: python -m pip install -r requirements-phase4.txt"
                ) from exc
            self._torch = torch
            cache_dir = (
                str(model_cache_directory)
                if model_cache_directory is not None
                else None
            )
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    model_name, cache_dir=cache_dir
                )
                model = AutoModelForSequenceClassification.from_pretrained(
                    model_name, cache_dir=cache_dir
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Could not load NLI model {model_name!r}: {exc}"
                ) from exc
        self.tokenizer = tokenizer
        self.model = model
        self._validate_label_mapping()
        if hasattr(self.model, "to"):
            self.model.to(device)
        if hasattr(self.model, "eval"):
            self.model.eval()

    def _validate_label_mapping(self) -> None:
        raw = getattr(getattr(self.model, "config", None), "id2label", None)
        if not isinstance(raw, dict) or not raw:
            raise ValueError("NLI model config must provide an id2label mapping")
        mapping: dict[int, str] = {}
        for class_id, name in raw.items():
            try:
                index = int(class_id)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid NLI class ID: {class_id!r}") from exc
            normalized = str(name).strip().casefold().replace(" ", "_")
            if normalized not in self.CANONICAL_LABELS:
                raise ValueError(
                    f"Unsupported NLI label {name!r}; expected entailment, "
                    "contradiction, and neutral"
                )
            mapping[index] = normalized
        if set(mapping.values()) != self.CANONICAL_LABELS:
            raise ValueError(f"NLI model must expose all three labels: {mapping}")
        if set(mapping) != set(range(len(mapping))):
            raise ValueError(f"NLI class IDs must be contiguous from zero: {mapping}")
        self.id2label = mapping

    def _pair_probabilities(self, premise: str, hypothesis: str) -> dict[str, float]:
        inputs = self.tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation="only_first",
            max_length=self.maximum_evidence_length,
        )
        if self._torch is not None:
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with self._torch.inference_mode():
                logits = self.model(**inputs).logits
        else:
            logits = self.model(**inputs).logits
        if hasattr(logits, "detach"):
            logits = logits.detach().cpu().numpy()
        values = np.asarray(logits, dtype=np.float64).reshape(-1)
        if len(values) != len(self.id2label):
            raise ValueError("NLI model logits do not match its configured labels")
        values -= values.max()
        probs = np.exp(values)
        probs /= probs.sum()
        return {self.id2label[index]: float(probs[index]) for index in self.id2label}

    def verify(self, claim: str, evidence_documents: list[dict[str, Any]]) -> dict[str, Any]:
        """Verify a claim against each passage and conservatively aggregate."""
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("claim must be a non-empty string")
        if not evidence_documents:
            return {
                "verdict": "unverifiable",
                "max_entailment_score": 0.0,
                "max_contradiction_score": 0.0,
                "max_neutral_score": 1.0,
                "evidence_used": [],
                "verification_reason": "No retrieved evidence was available.",
                "evidence_conflict": False,
            }

        evaluated: list[dict[str, Any]] = []
        for document in evidence_documents:
            evidence_text = str(document.get("text", "")).strip()
            if not evidence_text:
                continue
            probs = self._pair_probabilities(evidence_text, claim.strip())
            evaluated.append(
                {
                    "document_id": str(document.get("document_id", "")),
                    "text": evidence_text,
                    "entailment_score": probs["entailment"],
                    "contradiction_score": probs["contradiction"],
                    "neutral_score": probs["neutral"],
                    "probabilities": probs,
                }
            )
        if not evaluated:
            return {
                "verdict": "unverifiable",
                "max_entailment_score": 0.0,
                "max_contradiction_score": 0.0,
                "max_neutral_score": 1.0,
                "evidence_used": [],
                "verification_reason": "Retrieved passages contained no usable text.",
                "evidence_conflict": False,
            }

        entailment_threshold = self.confidence_thresholds["entailment"]
        contradiction_threshold = self.confidence_thresholds["contradiction"]
        support = [
            item for item in evaluated
            if item["entailment_score"] >= entailment_threshold
        ]
        contradiction = [
            item for item in evaluated
            if item["contradiction_score"] >= contradiction_threshold
        ]
        support.sort(key=lambda item: item["entailment_score"], reverse=True)
        contradiction.sort(
            key=lambda item: item["contradiction_score"], reverse=True
        )
        has_conflict = bool(support and contradiction)
        if has_conflict:
            verdict = "unverifiable"
            reason = (
                "Conflicting retrieved evidence crossed the entailment and "
                "contradiction thresholds."
            )
            used = [support[0], contradiction[0]]
        elif support:
            verdict = "supported"
            reason = (
                "At least one evidence passage crossed the configured entailment "
                "threshold, with no threshold-level contradiction found."
            )
            used = [support[0]]
        elif contradiction:
            verdict = "contradicted"
            reason = (
                "At least one evidence passage crossed the configured contradiction "
                "threshold, with no threshold-level entailment found."
            )
            used = [contradiction[0]]
        else:
            verdict = "unverifiable"
            reason = (
                "No evidence passage crossed the configured entailment or "
                "contradiction threshold; neutral is not treated as contradiction."
            )
            used = [max(evaluated, key=lambda item: item["neutral_score"])]

        return {
            "verdict": verdict,
            "max_entailment_score": max(
                x["entailment_score"] for x in evaluated
            ),
            "max_contradiction_score": max(
                x["contradiction_score"] for x in evaluated
            ),
            "max_neutral_score": max(x["neutral_score"] for x in evaluated),
            "evidence_used": used,
            "all_evidence_scores": evaluated,
            "verification_reason": reason,
            "evidence_conflict": has_conflict,
        }
