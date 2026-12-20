"""Run real-model Phase 5 controlled and end-to-end validation checks."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.pipeline import BaselineRAG


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def scenario_record(name: str, claim: str, contexts: list[dict[str, str]]) -> dict[str, Any]:
    combined = PIPELINE._combined_verifier
    if combined is None:
        raise RuntimeError("Combined verifier was not initialized by pipeline run")
    answer = claim
    results = combined.verify_answer(
        answer,
        contexts,
        claims=[claim],
        baseline_evidence_mode=RAG_CONFIG.get("verification_evidence", "top_1"),
    )
    result = results[0]
    phase4 = result["phase4_result"]
    evidence = [
        {
            "document_id": item.get("source_document_id", item.get("document_id")),
            "sentence_id": item.get("document_id"),
            "text": item.get("text", ""),
            "entailment_score": item.get("entailment_score"),
            "contradiction_score": item.get("contradiction_score"),
            "neutral_score": item.get("neutral_score"),
        }
        for item in phase4.get("evidence_used", [])
    ]
    return {
        "scenario": name,
        "claim": claim,
        "input_document_ids": [item.get("document_id") for item in contexts],
        "phase4_verdict": phase4["verdict"],
        "final_verdict": result["final_verdict"],
        "baseline_prediction": result["baseline_result"]["prediction"],
        "baseline_confidence": result["baseline_result"]["confidence"],
        "baseline_probabilities": result["baseline_result"]["probabilities"],
        "baseline_disagreement": result["baseline_result"]["disagreement"],
        "evidence_conflict": phase4["evidence_conflict"],
        "semantic_similarity": phase4["semantic_similarity"],
        "sentence_semantic_similarity": phase4.get(
            "sentence_semantic_similarity"
        ),
        "max_entailment_score": phase4["max_entailment_score"],
        "max_contradiction_score": phase4["max_contradiction_score"],
        "max_neutral_score": phase4["max_neutral_score"],
        "evidence": evidence,
        "verification_reason": result["verification_reason"],
    }


def print_json(label: str, value: Any) -> None:
    print(f"\n{label}")
    print(json.dumps(value, indent=2, ensure_ascii=False))


RAG_CONFIG: dict[str, Any]
PIPELINE: BaselineRAG


def main() -> int:
    global RAG_CONFIG, PIPELINE

    rag_config = load_json(PROJECT_ROOT / "configs" / "rag_config.json")
    phase4_config = load_json(PROJECT_ROOT / "configs" / "phase4_config.json")
    configured_cache = phase4_config.get("model_cache_directory")
    if configured_cache:
        cache_path = Path(configured_cache)
        if not cache_path.is_absolute():
            cache_path = PROJECT_ROOT / cache_path
        cache_path.mkdir(parents=True, exist_ok=True)
        phase4_config["model_cache_directory"] = str(cache_path)
    RAG_CONFIG = rag_config

    knowledge_base = Path(rag_config["knowledge_base"])
    if not knowledge_base.is_absolute():
        knowledge_base = PROJECT_ROOT / knowledge_base
    retrieval_method = rag_config.get("retrieval_method", "tfidf")
    top_k = (
        phase4_config.get("top_k", rag_config["top_k"])
        if retrieval_method == "embedding"
        else rag_config["top_k"]
    )
    PIPELINE = BaselineRAG(
        knowledge_base_path=knowledge_base,
        top_k=int(top_k),
        generator=rag_config.get("generator", "extractive"),
        retrieval_method=retrieval_method,
        phase4_config=phase4_config,
    )

    run_record: dict[str, Any] = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "torch": package_version("torch"),
            "transformers": package_version("transformers"),
            "sentence-transformers": package_version("sentence-transformers"),
            "configured_embedding_model": phase4_config["embedding_model_name"],
            "configured_nli_model": phase4_config["nli_model_name"],
            "effective_model_cache_directory": phase4_config.get(
                "model_cache_directory"
            ),
            "semantic_similarity_threshold": phase4_config[
                "semantic_similarity_threshold"
            ],
            "nli_confidence_thresholds": phase4_config[
                "nli_confidence_thresholds"
            ],
            "aggregation_strategy": phase4_config[
                "evidence_aggregation_strategy"
            ],
            "device": phase4_config["device"],
        },
        "pipeline_smoke_tests": {},
        "controlled_scenarios": [],
    }

    question = "Who created Python?"
    combined_error: str | None = None
    try:
        combined_pipeline_result = PIPELINE.run(
            question,
            verification_mode="combined",
            baseline_evidence_mode=rag_config.get("verification_evidence", "top_1"),
        )
        run_record["pipeline_smoke_tests"]["combined"] = {
            "status": "passed",
            "question": question,
            "retrieved_context_count": len(
                combined_pipeline_result["retrieved_contexts"]
            ),
            "generated_answer": combined_pipeline_result["generated_answer"],
            "extracted_claims": combined_pipeline_result["extracted_claims"],
            "claim_results": combined_pipeline_result[
                "claim_verification_results"
            ],
            "overall_summary": combined_pipeline_result["overall_summary"],
        }
    except Exception as exc:
        combined_error = f"{type(exc).__name__}: {exc}"
        run_record["pipeline_smoke_tests"]["combined"] = {
            "status": "blocked",
            "question": question,
            "error": combined_error,
        }
    if combined_error is None:
        run_record["model_loading"] = {
            "embedding_model": "loaded",
            "nli_model": "loaded",
        }
    elif "Could not load NLI model" in combined_error:
        run_record["model_loading"] = {
            "embedding_model": "loaded",
            "nli_model": "blocked",
            "nli_error": combined_error,
        }
    else:
        run_record["model_loading"] = {
            "embedding_model": "not confirmed",
            "nli_model": "not initialized",
            "error": combined_error,
        }

    for mode in ("none", "baseline"):
        try:
            result = PIPELINE.run(question, verification_mode=mode)
            run_record["pipeline_smoke_tests"][mode] = {
                "status": "passed",
                "retrieved_context_count": len(result["retrieved_contexts"]),
                "generated_answer": result["generated_answer"],
                "extracted_claims": result["extracted_claims"],
                "claim_results": result["claim_verification_results"],
                "overall_summary": result["overall_summary"],
            }
        except Exception as exc:
            run_record["pipeline_smoke_tests"][mode] = {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }

    if combined_error is None:
        try:
            result = PIPELINE.run(question, verification_mode="nli")
            run_record["pipeline_smoke_tests"]["nli"] = {
                "status": "passed",
                "retrieved_context_count": len(result["retrieved_contexts"]),
                "generated_answer": result["generated_answer"],
                "extracted_claims": result["extracted_claims"],
                "claim_results": result["claim_verification_results"],
                "overall_summary": result["overall_summary"],
            }
        except Exception as exc:
            run_record["pipeline_smoke_tests"]["nli"] = {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
    else:
        run_record["pipeline_smoke_tests"]["nli"] = {
            "status": "blocked",
            "error": "Phase 4 initialization already failed during combined mode",
            "cause": combined_error,
        }

    scenarios = [
        (
            "supported",
            "Python was created by Guido van Rossum.",
            [{"document_id": "support_python", "text": "Python was created by Guido van Rossum and first released in 1991."}],
        ),
        (
            "contradicted",
            "Python was created by James Gosling.",
            [{"document_id": "contradict_python", "text": "Python was created by Guido van Rossum and first released in 1991."}],
        ),
        (
            "unverifiable",
            "Python became the most-used programming language in 2026.",
            [{"document_id": "uncertain_python", "text": "Python was created by Guido van Rossum and first released in 1991."}],
        ),
        (
            "missing_evidence",
            "Earth orbits the Sun.",
            [],
        ),
        (
            "conflicting_evidence",
            "The capital of France is Paris.",
            [
                {"document_id": "france_support", "text": "The capital of France is Paris."},
                {"document_id": "france_conflict", "text": "The capital of France is Lyon."},
            ],
        ),
        (
            "baseline_agreement_candidate",
            "Python was created by Guido van Rossum.",
            [{"document_id": "agreement_python", "text": "Python was created by Guido van Rossum and first released in 1991."}],
        ),
        (
            "baseline_disagreement_candidate",
            "Python was created by James Gosling.",
            [{"document_id": "disagreement_python", "text": "Python was created by Guido van Rossum and first released in 1991."}],
        ),
        (
            "neutral_nli_candidate",
            "The Eiffel Tower was completed in 1889.",
            [{"document_id": "neutral_eiffel", "text": "The Eiffel Tower is located in Paris, France."}],
        ),
    ]
    if combined_error is None:
        for name, claim, contexts in scenarios:
            try:
                run_record["controlled_scenarios"].append(
                    scenario_record(name, claim, contexts)
                )
            except Exception as exc:
                run_record["controlled_scenarios"].append(
                    {
                        "scenario": name,
                        "claim": claim,
                        "input_document_ids": [
                            item["document_id"] for item in contexts
                        ],
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    else:
        run_record["controlled_scenarios_status"] = "blocked by model initialization"
        run_record["controlled_scenarios_error"] = combined_error
        run_record["controlled_scenarios"] = [
            {
                "scenario": name,
                "claim": claim,
                "input_document_ids": [
                    item["document_id"] for item in contexts
                ],
                "status": "blocked",
                "error": combined_error,
            }
            for name, claim, contexts in scenarios
        ]

    output_path = PROJECT_ROOT / "results" / "phase5" / "phase5_validation_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(run_record, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print_json("Phase 5 validation run", run_record)
    print(f"\nSaved structured results to {output_path}")
    return 0 if combined_error is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
