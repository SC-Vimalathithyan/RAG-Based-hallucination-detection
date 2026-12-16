"""Evidence-grounded answer generators for the Phase 3 baseline."""

from typing import Any, Protocol


class AnswerGenerator(Protocol):
    def generate(self, question: str, contexts: list[dict[str, Any]]) -> str:
        """Generate an answer using the supplied retrieved contexts."""


class ExtractiveGenerator:
    """Return retrieved evidence verbatim, without adding generated facts."""

    def generate(self, question: str, contexts: list[dict[str, Any]]) -> str:
        del question
        evidence = [str(context.get("text", "")).strip() for context in contexts]
        evidence = list(dict.fromkeys(text for text in evidence if text))
        return " ".join(evidence)


class FlanT5Generator:
    """Optional FLAN-T5 generator; heavy dependencies are imported lazily."""

    def __init__(self, model_name: str = "google/flan-t5-small") -> None:
        try:
            import sentencepiece
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "FLAN-T5 mode requires the optional packages transformers, torch, "
                "and sentencepiece. Install them with: "
                "python -m pip install transformers torch sentencepiece"
            ) from exc
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    def generate(self, question: str, contexts: list[dict[str, Any]]) -> str:
        evidence = "\n".join(
            str(context.get("text", "")).strip()
            for context in contexts
            if str(context.get("text", "")).strip()
        )
        if not evidence:
            return ""
        prompt = (
            "Answer the question using only the evidence. If the evidence does not "
            "answer it, say so.\n"
            f"Evidence: {evidence}\nQuestion: {question}\nAnswer:"
        )
        inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True)
        output = self._model.generate(**inputs, max_new_tokens=160)
        return self._tokenizer.decode(output[0], skip_special_tokens=True).strip()
