"""Run the Phase 3 RAG and claim-verification baseline from the project root."""

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.claim_extractor import extract_claims
from rag.pipeline import BaselineRAG
from rag.verifier import BaselineVerifier


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "rag_config.json"


def load_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with config_path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    required = {"knowledge_base", "top_k", "generator", "verification_evidence"}
    missing = required - set(config)
    if missing:
        raise ValueError("Configuration is missing: " + ", ".join(sorted(missing)))
    return config


def run_question(question: str, config: dict[str, Any]) -> dict[str, Any]:
    kb_path = Path(config["knowledge_base"])
    if not kb_path.is_absolute():
        kb_path = PROJECT_ROOT / kb_path
    pipeline = BaselineRAG(
        knowledge_base_path=kb_path,
        top_k=int(config["top_k"]),
        generator=str(config["generator"]),
    )
    result = pipeline.run(question)
    contexts = result["retrieved_contexts"]
    claims = extract_claims(result["answer"])

    evidence_mode = config["verification_evidence"]
    if evidence_mode == "top_1":
        evidence = contexts[0]["text"] if contexts else ""
    elif evidence_mode == "combined":
        evidence = "\n".join(context["text"] for context in contexts)
    else:
        raise ValueError("verification_evidence must be either 'top_1' or 'combined'")

    verifier = BaselineVerifier() if claims else None
    result["claims"] = claims
    result["claim_analysis"] = (
        [verifier.verify(claim, evidence) for claim in claims] if verifier else []
    )
    return result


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
    print(result["answer"] or "No answer generated from the retrieved evidence.")
    print("\n" + "=" * 50 + "\nCLAIM ANALYSIS\n" + "=" * 50)
    if not result["claim_analysis"]:
        print("No claims to analyze.")
    for index, analysis in enumerate(result["claim_analysis"], start=1):
        print(f"\nClaim {index}:\n{analysis['claim']}")
        print(f"\nPrediction:\n{analysis['prediction'].upper()}")
        print(f"Confidence:\n{analysis['confidence']:.4f}")
        print("Probabilities:")
        for label, probability in analysis["probabilities"].items():
            print(f"  {label}: {probability:.4f}")

    counts = Counter(item["prediction"] for item in result["claim_analysis"])
    potentially_unsupported = counts["contradicted"] + counts["unverifiable"]
    print("\n" + "=" * 50 + "\nOVERALL RESULT\n" + "=" * 50)
    print(f"Total claims: {len(result['claim_analysis'])}")
    print(f"Supported: {counts['supported']}")
    print(f"Contradicted: {counts['contradicted']}")
    print(f"Unverifiable: {counts['unverifiable']}")
    print(f"Potentially unsupported claims: {potentially_unsupported}")
    print("Unverifiable means the supplied evidence does not establish the claim.")


def main() -> None:
    config = load_config()
    question = input("Enter your question: ").strip()
    if not question:
        raise SystemExit("A non-empty question is required.")
    display_result(run_question(question, config))


if __name__ == "__main__":
    main()
