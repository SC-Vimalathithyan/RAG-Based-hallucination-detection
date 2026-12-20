"""Run the Phase 3 or Phase 4 RAG pipeline from the project root."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from rag.pipeline import BaselineRAG
else:
    from .pipeline import BaselineRAG


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "rag_config.json"
PHASE4_CONFIG_PATH = PROJECT_ROOT / "configs" / "phase4_config.json"


def load_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with config_path.open(encoding="utf-8") as config_file:
        return json.load(config_file)


def run_question(
    question: str,
    config: dict[str, Any],
    retrieval_method: str | None = None,
    verification_mode: str | None = None,
    phase4_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    kb_path = Path(config["knowledge_base"])
    if not kb_path.is_absolute():
        kb_path = PROJECT_ROOT / kb_path
    phase4 = dict(phase4_config or {})
    method = retrieval_method or config.get(
        "retrieval_method", phase4.get("default_retrieval_method", "tfidf")
    )
    mode = verification_mode or config.get("verification_mode", "baseline")
    configured_top_k = (
        phase4.get("top_k", config["top_k"])
        if method == "embedding"
        else config["top_k"]
    )
    cache_directory = phase4.get("model_cache_directory")
    if cache_directory and not Path(cache_directory).is_absolute():
        phase4["model_cache_directory"] = PROJECT_ROOT / cache_directory

    pipeline = BaselineRAG(
        knowledge_base_path=kb_path,
        top_k=int(configured_top_k),
        generator=str(config["generator"]),
        retrieval_method=method,
        phase4_config=phase4,
    )
    return pipeline.run(
        question,
        verification_mode=mode,
        baseline_evidence_mode=config.get("verification_evidence", "top_1"),
    )


def display_result(result: dict[str, Any]) -> None:
    print("\n" + "=" * 50 + "\nQUESTION\n" + "=" * 50)
    print(result["question"])
    print("\n" + "=" * 50 + "\nRETRIEVED EVIDENCE\n" + "=" * 50)
    contexts = result["retrieved_contexts"]
    if not contexts:
        print("No relevant evidence was retrieved.")
    for index, context in enumerate(contexts, start=1):
        print(f"\n[{index}] {context['document_id']} ({context['domain']})")
        print(f"Score: {context['retrieval_score']:.4f}")
        print(f"Text: {context['text']}")

    print("\n" + "=" * 50 + "\nGENERATED ANSWER\n" + "=" * 50)
    print(result["generated_answer"] or "No answer generated from the retrieved evidence.")
    print("\n" + "=" * 50 + "\nCLAIM ANALYSIS\n" + "=" * 50)
    analyses = result["claim_verification_results"]
    if not analyses:
        if result["extracted_claims"]:
            print("Claims extracted; verification is disabled.")
            for claim in result["extracted_claims"]:
                print(f"- {claim}")
        else:
            print("No claims to analyze.")
    for index, analysis in enumerate(analyses, start=1):
        claim_text = analysis.get("claim_text", "")
        print(f"\nClaim {index}:\n{claim_text}")
        if result["verification_mode"] == "combined":
            phase4 = analysis["phase4_result"]
            baseline = analysis["baseline_result"]
            print(f"\nFinal verdict:\n{analysis['final_verdict'].upper()}")
            print(f"Baseline prediction:\n{baseline['prediction'].upper()}")
            print(f"Baseline disagrees with Phase 4:\n{baseline['disagreement']}")
            print("Baseline probabilities:")
            for label, probability in baseline["probabilities"].items():
                print(f"  {label}: {probability:.4f}")
            if not phase4.get("nli_evidence_scores"):
                print(
                    "No evidence sentence was scored; the 0.0 / 0.0 / 1.0 "
                    "values below are no-evidence fallbacks."
                )
            print(
                "Semantic similarity:\n"
                f"{phase4['semantic_similarity']:.4f}"
            )
            print(
                "Maximum NLI scores (independent maxima, not one distribution):\n"
                f"  Entailment: {phase4['max_entailment_score']:.4f}\n"
                f"  Contradiction: {phase4['max_contradiction_score']:.4f}\n"
                f"  Neutral: {phase4['max_neutral_score']:.4f}"
            )
            print(f"Evidence conflict:\n{phase4['evidence_conflict']}")
            evidence_items = phase4.get("evidence_used", [])
            if evidence_items:
                print("Evidence used by Phase 4 and per-evidence NLI probabilities:")
                for evidence in evidence_items:
                    source_id = evidence.get(
                        "source_document_id", evidence.get("document_id")
                    )
                    sentence_id = evidence.get("document_id")
                    print(f"  Document: {source_id}")
                    if sentence_id:
                        print(f"  Sentence: {sentence_id}")
                    print(f"  Text: {evidence.get('text', '')}")
                    probabilities = evidence.get("probabilities", {})
                    print(
                        "  Per-evidence probabilities "
                        f"(entailment / contradiction / neutral): "
                        f"{probabilities.get('entailment', evidence.get('entailment_score', 0.0)):.4f} / "
                        f"{probabilities.get('contradiction', evidence.get('contradiction_score', 0.0)):.4f} / "
                        f"{probabilities.get('neutral', evidence.get('neutral_score', 0.0)):.4f}"
                    )
            else:
                print("Evidence used by Phase 4: none")
            print(f"Reason:\n{analysis['verification_reason']}")
        else:
            print(f"\nPrediction:\n{analysis['verdict'].upper()}")
        if result["verification_mode"] == "combined":
            continue
        if "confidence" in analysis:
            print(f"Confidence:\n{analysis['confidence']:.4f}")
            print("Probabilities:")
            for label, probability in analysis["probabilities"].items():
                print(f"  {label}: {probability:.4f}")
        else:
            print(f"Semantic similarity: {analysis['semantic_similarity']:.4f}")
            if not analysis.get("nli_evidence_scores"):
                print(
                    "No evidence sentence was scored; the 0.0 / 0.0 / 1.0 "
                    "values below are no-evidence fallbacks."
                )
            print(
                "Maximum NLI scores (independent maxima, not one distribution):"
            )
            print(f"Entailment: {analysis['max_entailment_score']:.4f}")
            print(f"Contradiction: {analysis['max_contradiction_score']:.4f}")
            print(f"Neutral: {analysis['max_neutral_score']:.4f}")
            print(f"Evidence: {analysis['evidence_document_id']}")
            print(f"Reason: {analysis['verification_reason']}")

    verdict_key = "final_verdict" if result["verification_mode"] == "combined" else "verdict"
    counts = Counter(item[verdict_key] for item in analyses)
    print("\n" + "=" * 50 + "\nOVERALL RESULT\n" + "=" * 50)
    print(f"Retrieval method: {result['retrieval_method']}")
    print(f"Verification mode: {result['verification_mode']}")
    print(f"Total claims: {len(result['extracted_claims'])}")
    print(f"Supported: {counts['supported']}")
    print(f"Contradicted: {counts['contradicted']}")
    print(f"Unverifiable: {counts['unverifiable']}")
    print(
        "Potentially unsupported claims: "
        f"{counts['contradicted'] + counts['unverifiable']}"
    )
    print("Unverifiable does not establish that a claim is false.")


def create_argument_parser() -> argparse.ArgumentParser:
    """Build the command-line parser, including supported verification modes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-method", choices=("tfidf", "embedding"))
    parser.add_argument(
        "--verification-mode",
        choices=("none", "baseline", "nli", "combined"),
    )
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--phase4-config", type=Path, default=PHASE4_CONFIG_PATH)
    return parser


def main() -> None:
    parser = create_argument_parser()
    args = parser.parse_args()

    config = load_config(args.config)
    phase4_config = (
        load_config(args.phase4_config) if args.phase4_config.is_file() else {}
    )
    question = input("Enter your question: ").strip()
    if not question:
        raise SystemExit("A non-empty question is required.")
    try:
        result = run_question(
            question,
            config,
            retrieval_method=args.retrieval_method,
            verification_mode=args.verification_mode,
            phase4_config=phase4_config,
        )
    except (ImportError, RuntimeError) as exc:
        parser.exit(2, f"Pipeline dependency or model-loading error: {exc}\n")
    display_result(result)


if __name__ == "__main__":
    main()
