
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.embedding_retriever import EmbeddingRetriever
from src.rag.nli_verifier import NLIVerifier
from src.rag.phase4_verifier import Phase4Verifier
from src.rag.phase6_eligibility import (
    DEFAULT_VERSIONED_OUTPUT_DIR,
    filter_verifier_evaluation_inputs,
    load_phase6_population,
)
from src.rag.semantic_verifier import SemanticVerifier
from src.rag.verifier import BaselineVerifier


INPUT_DIR = (
    PROJECT_ROOT / "results" / "phase6" / "4_4_clean_sentence_text"
)
OUTPUT_DIR = DEFAULT_VERSIONED_OUTPUT_DIR / "verifier_only"

PRIMARY_FILE = INPUT_DIR / "primary_verifier_inputs.jsonl"
NEI_FILE = INPUT_DIR / "nei_verifier_inputs.jsonl"

BASELINE_MODEL = (
    PROJECT_ROOT
    / "models"
    / "phase6"
    / "fever_baseline"
    / "hallucination_detector.pkl"
)

CONFIG_FILE = PROJECT_ROOT / "configs" / "phase4_config.json"

SPLIT = "paper_dev"

LABEL_MAP = {
    "SUPPORTS": "supported",
    "REFUTES": "contradicted",
    "NOT ENOUGH INFO": "unverifiable",
}

CLASSES = ["supported", "contradicted", "unverifiable"]

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path, expected_type: str) -> list[dict[str, Any]]:
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}"
                ) from exc

            if record.get("input_type") != expected_type:
                raise ValueError(
                    f"Unexpected input type in {path}, line {line_number}"
                )

            split = record.get("split")

            if split not in {"train", "paper_dev", "paper_test"}:
                raise ValueError(f"Unexpected split: {split}")

            if split == SPLIT:
                records.append(record)

    return records


def load_config() -> dict[str, Any]:
    with CONFIG_FILE.open("r", encoding="utf-8") as file:
        return json.load(file)


def create_verifiers(config: dict[str, Any]):
    print("\nLoading FEVER baseline...")
    baseline = BaselineVerifier(model_path=BASELINE_MODEL)

    cache_dir = config.get("model_cache_directory")
    embedding_name = config.get(
        "embedding_model_name",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    device = config.get("device", "cpu")

    print("Loading embedding model...")
    embedding_model = EmbeddingRetriever.load_model(
        embedding_name,
        device,
        cache_dir,
    )

    semantic = SemanticVerifier(
        embedding_model,
        similarity_threshold=config.get(
            "semantic_similarity_threshold", 0.35
        ),
    )

    print("Loading NLI model...")
    nli = NLIVerifier(
        model_name=config.get(
            "nli_model_name",
            "cross-encoder/nli-deberta-v3-small",
        ),
        device=device,
        maximum_evidence_length=config.get(
            "maximum_evidence_length", 384
        ),
        confidence_thresholds=config.get(
            "nli_confidence_thresholds",
            {"entailment": 0.75, "contradiction": 0.75},
        ),
        aggregation_strategy=config.get(
            "evidence_aggregation_strategy",
            "threshold_conflict",
        ),
        model_cache_directory=cache_dir,
    )

    phase4 = Phase4Verifier(semantic, nli)

    print("All verifier models loaded.")
    return baseline, phase4


def build_contexts(record: dict[str, Any]) -> list[dict[str, str]]:
    contexts = []

    for item in record.get("evidence", []):
        text = str(item.get("text", "")).strip()

        if not text:
            raise ValueError(
                f"Empty evidence in {record.get('claim_id')}"
            )

        contexts.append({
            "document_id": str(item["evidence_document_id"]),
            "text": text,
        })

    return contexts


def run_one(
    record: dict[str, Any],
    baseline: BaselineVerifier,
    phase4: Phase4Verifier,
) -> dict[str, Any]:
    claim = str(record["claim"]).strip()
    contexts = build_contexts(record)

    # The baseline receives all evidence passages separated by
    # the protocol's explicit [EVIDENCE] delimiter.
    baseline_evidence = " [EVIDENCE] ".join(
        context["text"] for context in contexts
    )

    baseline_result = baseline.verify(claim, baseline_evidence)
    baseline_prediction = baseline_result["prediction"]

    # Phase 4 receives the original evidence documents.
    phase4_results = phase4.verify_answer(
        claim,
        contexts,
        claims=[claim],
    )

    if len(phase4_results) != 1:
        raise ValueError(
            f"Unexpected Phase 4 result count for {record['claim_id']}"
        )

    phase4_result = phase4_results[0]
    phase4_prediction = phase4_result["verdict"]

    if baseline_prediction not in CLASSES:
        raise ValueError(f"Invalid baseline prediction: {baseline_prediction}")

    if phase4_prediction not in CLASSES:
        raise ValueError(f"Invalid Phase 4 prediction: {phase4_prediction}")

    return {
        "claim_id": record["claim_id"],
        "source_record_id": record["source_record_id"],
        "source_label": record["source_label"],
        "gold_label": LABEL_MAP[record["source_label"]],
        "split": SPLIT,
        "input_type": record["input_type"],
        "evidence_set_index": record.get("evidence_set_index"),
        "claim": claim,
        "evidence_count": len(contexts),
        "baseline_prediction": baseline_prediction,
        "baseline_confidence": baseline_result["confidence"],
        "baseline_probabilities": baseline_result["probabilities"],
        "phase4_prediction": phase4_prediction,
        "phase4_semantic_similarity": phase4_result[
            "semantic_similarity"
        ],
        "phase4_max_entailment_score": phase4_result[
            "max_entailment_score"
        ],
        "phase4_max_contradiction_score": phase4_result[
            "max_contradiction_score"
        ],
        "phase4_max_neutral_score": phase4_result[
            "max_neutral_score"
        ],
        "phase4_evidence_conflict": phase4_result["evidence_conflict"],
        "phase4_verification_reason": phase4_result[
            "verification_reason"
        ],
        # CombinedVerifier's final verdict is Phase 4's verdict.
        "combined_final_verdict": phase4_prediction,
        "baseline_phase4_disagreement": (
            baseline_prediction != phase4_prediction
        ),
    }


def strict_majority(predictions: list[str]) -> str:
    if not predictions:
        return "unverifiable"

    counts = Counter(predictions)
    winner, count = counts.most_common(1)[0]

    if count > len(predictions) / 2:
        return winner

    return "unverifiable"


def aggregate_claims(
    alternative_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped = defaultdict(list)

    for result in alternative_results:
        grouped[result["claim_id"]].append(result)

    claim_results = []

    for claim_id, rows in sorted(grouped.items()):
        gold_labels = {row["gold_label"] for row in rows}
        claim_texts = {row["claim"] for row in rows}
        source_record_ids = {row["source_record_id"] for row in rows}

        if (
            len(gold_labels) != 1
            or len(claim_texts) != 1
            or len(source_record_ids) != 1
        ):
            raise ValueError(
                f"Inconsistent records for claim {claim_id}"
            )

        baseline_predictions = [
            row["baseline_prediction"] for row in rows
        ]
        phase4_predictions = [
            row["phase4_prediction"] for row in rows
        ]

        baseline_final = strict_majority(baseline_predictions)
        phase4_final = strict_majority(phase4_predictions)

        claim_results.append({
            "claim_id": claim_id,
            "source_record_id": next(iter(source_record_ids)),
            "gold_label": next(iter(gold_labels)),
            "claim": next(iter(claim_texts)),
            "alternative_set_count": len(rows),
            "baseline_prediction": baseline_final,
            "phase4_prediction": phase4_final,
            "combined_final_verdict": phase4_final,
            "baseline_alternative_predictions": dict(
                Counter(baseline_predictions)
            ),
            "phase4_alternative_predictions": dict(
                Counter(phase4_predictions)
            ),
            "baseline_phase4_disagreement": (
                baseline_final != phase4_final
            ),
        })

    return claim_results


def calculate_metrics(
    claim_results: list[dict[str, Any]],
    prediction_key: str,
) -> dict[str, Any]:
    y_true = [row["gold_label"] for row in claim_results]
    y_pred = [row[prediction_key] for row in claim_results]

    return {
        "claim_count": len(claim_results),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true, y_pred, labels=CLASSES,
            average="macro", zero_division=0,
        ),
        "macro_precision": precision_score(
            y_true, y_pred, labels=CLASSES,
            average="macro", zero_division=0,
        ),
        "macro_recall": recall_score(
            y_true, y_pred, labels=CLASSES,
            average="macro", zero_division=0,
        ),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=CLASSES
        ).tolist(),
        "confusion_matrix_labels": CLASSES,
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=CLASSES,
            target_names=CLASSES,
            output_dict=True,
            zero_division=0,
        ),
        "prediction_distribution": dict(Counter(y_pred)),
    }


def write_json(path: Path, data: Any) -> None:
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_claim_csv(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return

    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys()),
        )
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    for path in (PRIMARY_FILE, NEI_FILE, BASELINE_MODEL, CONFIG_FILE):
        if not path.is_file():
            raise FileNotFoundError(path)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite verifier evaluation outputs: {OUTPUT_DIR}"
        )

    print("Loading paper_dev verifier inputs...")

    primary = read_jsonl(PRIMARY_FILE, "primary_verifier")
    nei = read_jsonl(NEI_FILE, "nei_verifier_only")
    population = load_phase6_population()
    primary, nei, population_counts = filter_verifier_evaluation_inputs(
        primary,
        nei,
        population,
        SPLIT,
    )

    primary_claim_ids = {row["claim_id"] for row in primary}
    nei_claim_ids = {row["claim_id"] for row in nei}

    if primary_claim_ids.intersection(nei_claim_ids):
        raise ValueError("Claim IDs overlap between primary and NEI inputs.")

    print(f"Primary alternative sets: {len(primary)}")
    print(f"Primary unique claims: {len(primary_claim_ids)}")
    print(f"NEI claims: {len(nei)}")
    print(f"Excluded records: {json.dumps(population_counts, sort_keys=True)}")

    config = load_config()
    baseline, phase4 = create_verifiers(config)

    all_inputs = primary + nei
    alternative_results = []

    print(f"\nEvaluating {len(all_inputs)} verifier inputs...")

    for index, record in enumerate(all_inputs, start=1):
        result = run_one(record, baseline, phase4)
        alternative_results.append(result)

        if index % 100 == 0 or index == len(all_inputs):
            print(f"Processed {index}/{len(all_inputs)}")

    claim_results = aggregate_claims(alternative_results)

    if len(claim_results) != len(primary_claim_ids) + len(nei_claim_ids):
        raise ValueError("Unexpected aggregated claim count.")

    # Claim-level metrics use strict-majority predictions.
    metrics = {
        "baseline": calculate_metrics(
            claim_results, "baseline_prediction"
        ),
        "phase4": calculate_metrics(
            claim_results, "phase4_prediction"
        ),
        "combined": calculate_metrics(
            claim_results, "combined_final_verdict"
        ),
    }

    disagreement_count = sum(
        row["baseline_phase4_disagreement"]
        for row in alternative_results
    )
    claim_disagreement_count = sum(
        row["baseline_phase4_disagreement"]
        for row in claim_results
    )

    summary = {
        "experiment": "Phase 6.4.7 FEVER verifier-only evaluation",
        "split": SPLIT,
        "evaluation_protocol": {
            "primary_alternative_sets_evaluated_independently": True,
            "alternative_aggregation": "strict_majority",
            "no_majority_verdict": "unverifiable",
            "nei_empty_evidence": True,
            "gold_evidence_used_for_verifier": True,
            "gold_evidence_used_for_retrieval": False,
            "baseline_evidence_delimiter": " [EVIDENCE] ",
            "combined_final_verdict_source": "Phase 4",
            "retrieval_used": False,
            "paper_test_used": False,
        },
        "input_counts": {
            "primary_alternative_sets": len(primary),
            "primary_unique_claims": len(primary_claim_ids),
            "nei_claims": len(nei),
            "total_verifier_inputs": len(all_inputs),
            "total_unique_claims": len(claim_results),
            "population": population_counts,
        },
        "metrics": metrics,
        "disagreement": {
            "alternative_set_count": disagreement_count,
            "alternative_set_total": len(alternative_results),
            "alternative_set_rate": (
                disagreement_count / len(alternative_results)
            ),
            "claim_count": claim_disagreement_count,
            "claim_total": len(claim_results),
            "claim_rate": (
                claim_disagreement_count / len(claim_results)
            ),
        },
        "model_configuration": {
            "baseline_model": str(
                BASELINE_MODEL.relative_to(PROJECT_ROOT)
            ),
            "embedding_model": config["embedding_model_name"],
            "nli_model": config["nli_model_name"],
            "device": config["device"],
            "semantic_similarity_threshold": config[
                "semantic_similarity_threshold"
            ],
            "nli_confidence_thresholds": config[
                "nli_confidence_thresholds"
            ],
            "maximum_evidence_length": config[
                "maximum_evidence_length"
            ],
            "evidence_aggregation_strategy": config[
                "evidence_aggregation_strategy"
            ],
        },
        "input_file_hashes": {
            PRIMARY_FILE.name: sha256_file(PRIMARY_FILE),
            NEI_FILE.name: sha256_file(NEI_FILE),
            BASELINE_MODEL.name: sha256_file(BASELINE_MODEL),
            CONFIG_FILE.name: sha256_file(CONFIG_FILE),
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    write_jsonl(
        OUTPUT_DIR / "alternative_set_predictions.jsonl",
        alternative_results,
    )
    write_jsonl(
        OUTPUT_DIR / "claim_level_predictions.jsonl",
        claim_results,
    )
    write_claim_csv(
        OUTPUT_DIR / "claim_level_predictions.csv",
        claim_results,
    )
    write_json(
        OUTPUT_DIR / "verifier_evaluation_summary.json",
        summary,
    )

    print("\nEvaluation completed.")
    print(f"Alternative-set predictions: {len(alternative_results)}")
    print(f"Claim-level predictions: {len(claim_results)}")

    print("\nCLAIM-LEVEL RESULTS")
    for name, result in metrics.items():
        print(
            f"{name}: "
            f"Macro F1={result['macro_f1']:.4f}, "
            f"Balanced Accuracy={result['balanced_accuracy']:.4f}, "
            f"Accuracy={result['accuracy']:.4f}"
        )

    print("\nBaseline vs Phase 4 disagreements:")
    print(
        f"Alternative sets: {disagreement_count}/"
        f"{len(alternative_results)}"
    )
    print(
        f"Claims: {claim_disagreement_count}/{len(claim_results)}"
    )

    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
