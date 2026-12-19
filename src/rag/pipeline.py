"""Orchestration for retrieval and answer generation."""

from pathlib import Path
from typing import Any

from .claim_extractor import extract_claims
from .combined_verifier import CombinedVerifier
from .embedding_retriever import EmbeddingRetriever
from .generator import ExtractiveGenerator, FlanT5Generator
from .phase4_verifier import Phase4Verifier, summarize_verification
from .retriever import TfidfRetriever
from .semantic_verifier import SemanticVerifier
from .verifier import BaselineVerifier


class BaselineRAG:
    """Retrieve evidence and generate an answer with a selectable generator."""

    def __init__(
        self,
        knowledge_base_path: str | Path,
        top_k: int = 3,
        generator: str = "extractive",
        retrieval_method: str = "tfidf",
        phase4_config: dict[str, Any] | None = None,
    ) -> None:
        self.phase4_config = phase4_config or {}
        self.retrieval_method = retrieval_method
        self._baseline_verifier: BaselineVerifier | None = None
        self._phase4_verifier: Phase4Verifier | None = None
        self._combined_verifier: CombinedVerifier | None = None
        if retrieval_method == "tfidf":
            self.retriever = TfidfRetriever(knowledge_base_path, top_k=top_k)
        elif retrieval_method == "embedding":
            self.retriever = EmbeddingRetriever(
                knowledge_base_path=knowledge_base_path,
                top_k=top_k,
                model_name=self.phase4_config.get(
                    "embedding_model_name", "sentence-transformers/all-MiniLM-L6-v2"
                ),
                device=self.phase4_config.get("device", "cpu"),
                model_cache_directory=self.phase4_config.get(
                    "model_cache_directory"
                ),
                minimum_relevance=self.phase4_config.get(
                    "semantic_similarity_threshold", 0.35
                ),
            )
        else:
            raise ValueError("retrieval_method must be either 'tfidf' or 'embedding'")
        if generator == "extractive":
            self.generator = ExtractiveGenerator()
        elif generator == "flan-t5":
            self.generator = FlanT5Generator()
        else:
            raise ValueError("generator must be either 'extractive' or 'flan-t5'")

    def run(
        self,
        question: str,
        verification_mode: str = "none",
        baseline_evidence_mode: str = "top_1",
    ) -> dict[str, Any]:
        contexts = self.retriever.retrieve(question)
        answer = self.generator.generate(question, contexts)
        claims = extract_claims(answer)
        verification_results: list[dict[str, Any]] = []
        if verification_mode == "baseline":
            if baseline_evidence_mode == "top_1":
                evidence = contexts[0]["text"] if contexts else ""
            elif baseline_evidence_mode == "combined":
                evidence = "\n".join(item["text"] for item in contexts)
            else:
                raise ValueError(
                    "baseline_evidence_mode must be either 'top_1' or 'combined'"
                )
            if claims and self._baseline_verifier is None:
                self._baseline_verifier = BaselineVerifier()
            for index, claim in enumerate(claims, start=1):
                result = self._baseline_verifier.verify(claim, evidence)
                verification_results.append(
                    {
                        "claim_id": f"claim_{index:03d}",
                        "claim_text": claim,
                        "verdict": result["prediction"],
                        "confidence": result["confidence"],
                        "probabilities": result["probabilities"],
                        "evidence_document_id": (
                            contexts[0]["document_id"] if contexts else None
                        ),
                        "evidence_text": evidence,
                        "verification_reason": "Existing TF-IDF + Logistic Regression baseline.",
                    }
                )
        elif verification_mode == "nli":
            if claims and self._phase4_verifier is None:
                self._phase4_verifier = self._create_phase4_verifier()
            if claims:
                verification_results = self._phase4_verifier.verify_answer(
                    answer, contexts, claims=claims
                )
        elif verification_mode == "combined":
            if claims and self._combined_verifier is None:
                if self._baseline_verifier is None:
                    self._baseline_verifier = BaselineVerifier()
                if self._phase4_verifier is None:
                    self._phase4_verifier = self._create_phase4_verifier()
                self._combined_verifier = CombinedVerifier(
                    self._baseline_verifier, self._phase4_verifier
                )
            if claims:
                verification_results = self._combined_verifier.verify_answer(
                    answer,
                    contexts,
                    claims=claims,
                    baseline_evidence_mode=baseline_evidence_mode,
                )
        elif verification_mode != "none":
            raise ValueError(
                "verification_mode must be 'none', 'baseline', 'nli', or 'combined'"
            )

        summary = (
            summarize_verification(
                [
                    {"verdict": result["final_verdict"]}
                    for result in verification_results
                ]
                if verification_mode == "combined"
                else verification_results
            )
            if verification_mode != "none"
            else {
                "total_claims": len(claims),
                "supported": 0,
                "contradicted": 0,
                "unverifiable": 0,
                "potentially_unsupported": 0,
                "verification_enabled": False,
            }
        )
        return {
            "question": question,
            "retrieval_method": self.retrieval_method,
            "retrieved_contexts": contexts,
            "generated_answer": answer,
            "answer": answer,
            "extracted_claims": claims,
            "claim_verification_results": verification_results,
            "overall_summary": summary,
            "verification_mode": verification_mode,
        }

    def _create_phase4_verifier(self) -> Phase4Verifier:
        """Create the semantic and NLI verifiers from the Phase 4 settings."""
        config = self.phase4_config
        cache_dir = config.get("model_cache_directory")
        embedder = getattr(self.retriever, "model", None)
        if embedder is None:
            embedder = EmbeddingRetriever.load_model(
                config.get(
                    "embedding_model_name", "sentence-transformers/all-MiniLM-L6-v2"
                ),
                config.get("device", "cpu"),
                cache_dir,
            )
        semantic_verifier = SemanticVerifier(
            embedder,
            similarity_threshold=config.get(
                "semantic_similarity_threshold", 0.35
            ),
        )
        from .nli_verifier import NLIVerifier

        nli_verifier = NLIVerifier(
            model_name=config.get(
                "nli_model_name", "cross-encoder/nli-deberta-v3-small"
            ),
            device=config.get("device", "cpu"),
            maximum_evidence_length=config.get("maximum_evidence_length", 384),
            confidence_thresholds=config.get(
                "nli_confidence_thresholds",
                {"entailment": 0.75, "contradiction": 0.75},
            ),
            aggregation_strategy=config.get(
                "evidence_aggregation_strategy", "threshold_conflict"
            ),
            model_cache_directory=cache_dir,
        )
        return Phase4Verifier(semantic_verifier, nli_verifier)
