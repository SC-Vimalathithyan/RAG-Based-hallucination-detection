"""Adapter for the existing baseline claim/evidence classifier."""

import pickle
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "baseline" / "hallucination_detector.pkl"
VALID_LABELS = {"supported", "contradicted", "unverifiable"}


class BaselineVerifier:
    """Load and call the existing trained baseline without modifying it."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Baseline model not found: {self.model_path}")
        with self.model_path.open("rb") as model_file:
            self.model = pickle.load(model_file)
        try:
            classes = self.model.named_steps["clf"].classes_
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError(
                "Baseline model must expose named_steps['clf'].classes_"
            ) from exc
        self.classes = [str(label) for label in classes]
        valid = {"supported", "contradicted", "unverifiable"}
        if not set(self.classes).issubset(valid):
            raise ValueError(f"Unexpected classes in baseline model: {self.classes}")

    def verify(self, claim: str, evidence: str) -> dict[str, Any]:
        """Predict a label and class probabilities for one claim and evidence."""
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("claim must be a non-empty string")
        if not isinstance(evidence, str):
            raise ValueError("evidence must be a string")
        model_input = claim.strip() + " [EVIDENCE] " + evidence.strip()
        prediction = str(self.model.predict([model_input])[0])
        raw_probabilities = self.model.predict_proba([model_input])[0]
        probabilities = {
            label: float(probability)
            for label, probability in zip(self.classes, raw_probabilities)
        }
        return {
            "claim": claim.strip(),
            "prediction": prediction,
            "confidence": float(max(raw_probabilities)),
            "probabilities": probabilities,
        }
