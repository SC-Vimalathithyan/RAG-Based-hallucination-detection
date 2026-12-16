"""Orchestration for retrieval and answer generation."""

from pathlib import Path
from typing import Any

from .generator import ExtractiveGenerator, FlanT5Generator
from .retriever import TfidfRetriever


class BaselineRAG:
    """Retrieve evidence and generate an answer with a selectable generator."""

    def __init__(
        self,
        knowledge_base_path: str | Path,
        top_k: int = 3,
        generator: str = "extractive",
    ) -> None:
        self.retriever = TfidfRetriever(knowledge_base_path, top_k=top_k)
        if generator == "extractive":
            self.generator = ExtractiveGenerator()
        elif generator == "flan-t5":
            self.generator = FlanT5Generator()
        else:
            raise ValueError("generator must be either 'extractive' or 'flan-t5'")

    def run(self, question: str) -> dict[str, Any]:
        contexts = self.retriever.retrieve(question)
        answer = self.generator.generate(question, contexts)
        return {
            "question": question,
            "retrieved_contexts": contexts,
            "answer": answer,
        }
