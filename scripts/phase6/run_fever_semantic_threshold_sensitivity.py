from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.rag.embedding_retriever import EmbeddingRetriever
from src.rag.semantic_verifier import SemanticVerifier
from src.rag.nli_verifier import NLIVerifier
from src.rag.phase4_verifier import Phase4Verifier

INPUT_DIR = ROOT / "results/phase6/4_4_clean_sentence_text"
CONTROL_DIR = ROOT / "results/phase6/4_7_sentence_splitter_fixed"
CONFIG_FILE = ROOT / "configs/phase4_config.json"
OUTPUT_ROOT = ROOT / "results/phase6/4_9_sentence_splitter_fixed"

PRIMARY_FILE = INPUT_DIR / "primary_verifier_inputs.jsonl"
NEI_FILE = INPUT_DIR / "nei_verifier_inputs.jsonl"
CONTROL_FILE = CONTROL_DIR / "claim_level_predictions.jsonl"

THRESHOLDS = [0.35, 0.30, 0.25]
CLASSES = ["supported", "contradicted", "unverifiable"]

LABEL_MAP = {
    "SUPPORTS": "supported",
    "REFUTES": "contradicted",
    "NOT ENOUGH INFO": "unverifiable",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path, expected_type: str) -> list[dict]:
    records = []

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            record = json.loads(line)

            if record.get("input_type") != expected_type:
                raise ValueError(
                    f"Unexpected input type at {path}:{line_number}"
                )

            if record.get("split") == "paper_dev":
                records.append(record)

    return records


def write_json(path: Path, data) -> None:
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def strict_majority(predictions: list[str]) -> str:
    if not predictions:
        return "unverifiable"

    counts = Counter(predictions)
    winner, count = counts.most_common(1)[0]

    return winner if count > len(predictions) / 2 else "unverifiable"


def aggregate_claims(records: list[dict]) -> list[dict]:
    grouped = defaultdict(list)

    for record in records:
        grouped[record["claim_id"]].append(record)

    results = []

    for claim_id, rows in sorted(grouped.items()):
        gold_labels = {row["gold_label"] for row in rows}
        claims = {row["claim"] for row in rows}

        if len(gold_labels) != 1 or len(claims) != 1:
            raise ValueError(f"Inconsistent claim records: {claim_id}")

        predictions = [row["phase4_prediction"] for row in rows]

        results.append({
            "claim_id": claim_id,
            "claim": next(iter(claims)),
            "gold_label": next(iter(gold_labels)),
            "alternative_set_count": len(rows),
            "phase4_prediction": strict_majority(predictions),
            "alternative_predictions": dict(Counter(predictions)),
        })

    return results


def calculate_metrics(records: list[dict]) -> dict:
    y_true = [row["gold_label"] for row in records]
    y_pred = [row["phase4_prediction"] for row in records]

    return {
        "claim_count": len(records),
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
            y_true, y_pred,
            labels=CLASSES,
            target_names=CLASSES,
            output_dict=True,
            zero_division=0,
        ),
        "prediction_distribution": dict(Counter(y_pred)),
    }


def build_contexts(record: dict) -> list[dict]:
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


def load_control_metrics() -> dict:
    records = []

    with CONTROL_FILE.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            row = json.loads(line)

            records.append({
                "gold_label": row["gold_label"],
                "phase4_prediction": row["phase4_prediction"],
            })

    return calculate_metrics(records)


def main() -> None:
    required = [
        PRIMARY_FILE, NEI_FILE, CONFIG_FILE, CONTROL_FILE
    ]

    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_ROOT}. "
            "Preserve existing results; choose a new output directory "
            "before rerunning."
        )

    primary = read_jsonl(PRIMARY_FILE, "primary_verifier")
    nei = read_jsonl(NEI_FILE, "nei_verifier_only")

    if len(primary) != 12254 or len(nei) != 3333:
        raise ValueError(
            f"Unexpected inputs: primary={len(primary)}, NEI={len(nei)}"
        )

    if len({r["claim_id"] for r in primary}) != 6591:
        raise ValueError("Unexpected primary claim count.")

    if len({r["claim_id"] for r in nei}) != 3333:
        raise ValueError("Unexpected NEI claim count.")

    if {r["claim_id"] for r in primary}.intersection(
        {r["claim_id"] for r in nei}
    ):
        raise ValueError("Primary and NEI claim IDs overlap.")

    with CONFIG_FILE.open(encoding="utf-8") as file:
        config = json.load(file)

    print("Loading embedding model...")
    embedding_model = EmbeddingRetriever.load_model(
        config["embedding_model_name"],
        config["device"],
        config.get("model_cache_directory"),
    )

    print("Loading NLI model...")
    nli = NLIVerifier(
        model_name=config["nli_model_name"],
        device=config["device"],
        maximum_evidence_length=config["maximum_evidence_length"],
        confidence_thresholds=config["nli_confidence_thresholds"],
        aggregation_strategy=config["evidence_aggregation_strategy"],
        model_cache_directory=config.get("model_cache_directory"),
    )

    print("Models loaded. Starting threshold experiments.")

    OUTPUT_ROOT.mkdir(parents=True)

    control_metrics = load_control_metrics()
    comparison = {
        "0.35_control_existing_phase_6_4_7": control_metrics
    }

    for threshold in THRESHOLDS:
        print("\n" + "=" * 75)
        print(f"Evaluating semantic threshold: {threshold:.2f}")
        print("=" * 75)

        phase4 = Phase4Verifier(
            SemanticVerifier(embedding_model, threshold),
            nli,
        )

        alternative_results = []

        for index, record in enumerate(primary, start=1):
            claim = str(record["claim"]).strip()
            contexts = build_contexts(record)

            results = phase4.verify_answer(
                claim,
                contexts,
                claims=[claim],
            )

            if len(results) != 1:
                raise ValueError(
                    f"Unexpected verifier result for {record['claim_id']}"
                )

            result = results[0]
            prediction = result["verdict"]

            if prediction not in CLASSES:
                raise ValueError(f"Invalid prediction: {prediction}")

            alternative_results.append({
                "claim_id": record["claim_id"],
                "source_label": record["source_label"],
                "gold_label": LABEL_MAP[record["source_label"]],
                "split": "paper_dev",
                "input_type": "primary_verifier",
                "evidence_set_index": record.get("evidence_set_index"),
                "claim": claim,
                "evidence_count": len(contexts),
                "phase4_prediction": prediction,
                "phase4_semantic_similarity": result["semantic_similarity"],
                "phase4_max_entailment_score": result["max_entailment_score"],
                "phase4_max_contradiction_score": result["max_contradiction_score"],
                "phase4_max_neutral_score": result["max_neutral_score"],
                "phase4_evidence_conflict": result["evidence_conflict"],
                "phase4_verification_reason": result["verification_reason"],
            })

            if index % 500 == 0 or index == len(primary):
                print(f"Processed primary sets: {index}/{len(primary)}")

        # NEI has no gold evidence. Its prediction remains unverifiable.
        for record in nei:
            alternative_results.append({
                "claim_id": record["claim_id"],
                "source_label": record["source_label"],
                "gold_label": "unverifiable",
                "split": "paper_dev",
                "input_type": "nei_verifier_only",
                "evidence_set_index": None,
                "claim": str(record["claim"]).strip(),
                "evidence_count": 0,
                "phase4_prediction": "unverifiable",
                "phase4_semantic_similarity": None,
                "phase4_max_entailment_score": None,
                "phase4_max_contradiction_score": None,
                "phase4_max_neutral_score": None,
                "phase4_evidence_conflict": False,
                "phase4_verification_reason": "NEI: no gold evidence supplied.",
            })

        claim_results = aggregate_claims(alternative_results)

        if len(alternative_results) != 15587:
            raise ValueError("Unexpected alternative result count.")

        if len(claim_results) != 9924:
            raise ValueError("Unexpected claim result count.")

        metrics = calculate_metrics(claim_results)

        folder = OUTPUT_ROOT / f"threshold_{str(threshold).replace('.', '_')}"
        folder.mkdir()

        write_jsonl(
            folder / "alternative_set_predictions.jsonl",
            alternative_results,
        )
        write_jsonl(
            folder / "claim_level_predictions.jsonl",
            claim_results,
        )

        with (folder / "claim_level_predictions.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=list(claim_results[0].keys())
            )
            writer.writeheader()
            writer.writerows(claim_results)

        summary = {
            "experiment": "Phase 6.4.9 semantic threshold sensitivity",
            "split": "paper_dev",
            "semantic_similarity_threshold": threshold,
            "nli_confidence_thresholds": config["nli_confidence_thresholds"],
            "embedding_model": config["embedding_model_name"],
            "nli_model": config["nli_model_name"],
            "device": config["device"],
            "maximum_evidence_length": config["maximum_evidence_length"],
            "evidence_aggregation_strategy": config["evidence_aggregation_strategy"],
            "input_counts": {
                "primary_alternative_sets": len(primary),
                "primary_unique_claims": 6591,
                "nei_claims": len(nei),
                "total_alternative_records": len(alternative_results),
                "total_unique_claims": len(claim_results),
            },
            "metrics": metrics,
            "protocol": {
                "retrieval_used": False,
                "paper_test_used": False,
                "strict_majority_aggregation": True,
                "no_majority_verdict": "unverifiable",
                "nei_empty_evidence": True,
                "baseline_retrained": False,
                "application_config_modified": False,
            },
            "input_hashes": {
                PRIMARY_FILE.name: sha256_file(PRIMARY_FILE),
                NEI_FILE.name: sha256_file(NEI_FILE),
                CONFIG_FILE.name: sha256_file(CONFIG_FILE),
            },
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }

        write_json(folder / "verifier_evaluation_summary.json", summary)
        comparison[f"{threshold:.2f}"] = metrics

        print(
            f"Threshold {threshold:.2f}: "
            f"Macro F1={metrics['macro_f1']:.4f}, "
            f"Balanced Accuracy={metrics['balanced_accuracy']:.4f}, "
            f"Accuracy={metrics['accuracy']:.4f}"
        )

    write_json(
        OUTPUT_ROOT / "threshold_comparison.json",
        comparison,
    )

    print("\nPHASE 6.4.9 SENSITIVITY EXPERIMENT COMPLETED")
    print("Control threshold: 0.35 (existing saved evaluation)")
    print("Candidate thresholds:", THRESHOLDS)
    print("Paper test used: NO")
    print("Original evaluation results modified: NO")
    print("Application configuration modified: NO")
    print("Results:", OUTPUT_ROOT)


if __name__ == "__main__":
    main()
