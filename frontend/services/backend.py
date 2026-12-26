"""Thin, cached-pipeline adapter for the existing RAG implementation."""

from collections.abc import Callable, Mapping
from pathlib import Path
from threading import RLock
from typing import Any

from src.rag.pipeline import BaselineRAG
from src.rag.run_rag import (
    CONFIG_PATH,
    PHASE4_CONFIG_PATH,
    PROJECT_ROOT,
    load_config,
)


RETRIEVAL_METHODS = ("tfidf", "embedding")
VERIFICATION_MODES = ("none", "baseline", "nli", "combined")


class RagService:
    """Run questions through cached instances of the existing ``BaselineRAG``."""

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        phase4_config: Mapping[str, Any] | None = None,
        project_root: str | Path = PROJECT_ROOT,
        pipeline_factory: Callable[..., Any] = BaselineRAG,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.config = dict(config) if config is not None else load_config(CONFIG_PATH)
        if phase4_config is None:
            phase4_path = Path(PHASE4_CONFIG_PATH)
            self.phase4_config = (
                load_config(phase4_path) if phase4_path.is_file() else {}
            )
        else:
            self.phase4_config = dict(phase4_config)

        self.default_retrieval_method = self.config.get(
            "retrieval_method",
            self.phase4_config.get("default_retrieval_method", "tfidf"),
        )
        self.default_verification_mode = self.config.get(
            "verification_mode", "baseline"
        )
        self.generator_name = str(self.config["generator"])
        self._pipeline_factory = pipeline_factory
        self._pipelines: dict[str, Any] = {}
        self._lock = RLock()

    def top_k_for(self, retrieval_method: str) -> int:
        """Return the same configured top-K used by ``run_question``."""
        if retrieval_method == "embedding":
            return int(self.phase4_config.get("top_k", self.config["top_k"]))
        return int(self.config["top_k"])

    def run_question(
        self,
        question: str,
        retrieval_method: str | None = None,
        verification_mode: str | None = None,
    ) -> dict[str, Any]:
        """Run one question and return the backend's unmodified result mapping."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("A non-empty question is required.")

        method = retrieval_method or self.default_retrieval_method
        mode = verification_mode or self.default_verification_mode
        if method not in RETRIEVAL_METHODS:
            raise ValueError(
                f"retrieval_method must be one of {RETRIEVAL_METHODS}"
            )
        if mode not in VERIFICATION_MODES:
            raise ValueError(f"verification_mode must be one of {VERIFICATION_MODES}")

        # The cached pipeline contains mutable verifier caches; serialize calls
        # so concurrent Streamlit sessions cannot mutate those caches at once.
        with self._lock:
            pipeline = self._get_pipeline(method)
            return pipeline.run(
                question.strip(),
                verification_mode=mode,
                baseline_evidence_mode=self.config.get(
                    "verification_evidence", "top_1"
                ),
            )

    def _get_pipeline(self, retrieval_method: str) -> Any:
        pipeline = self._pipelines.get(retrieval_method)
        if pipeline is not None:
            return pipeline

        knowledge_base = Path(self.config["knowledge_base"])
        if not knowledge_base.is_absolute():
            knowledge_base = self.project_root / knowledge_base

        phase4 = dict(self.phase4_config)
        cache_directory = phase4.get("model_cache_directory")
        if cache_directory and not Path(cache_directory).is_absolute():
            phase4["model_cache_directory"] = self.project_root / cache_directory

        pipeline = self._pipeline_factory(
            knowledge_base_path=knowledge_base,
            top_k=self.top_k_for(retrieval_method),
            generator=self.generator_name,
            retrieval_method=retrieval_method,
            phase4_config=phase4,
        )
        self._pipelines[retrieval_method] = pipeline
        return pipeline
