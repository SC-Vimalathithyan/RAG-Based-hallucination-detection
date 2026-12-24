
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parents[2]

INPUT_DIAGNOSTICS = (
    ROOT / "results/phase6/4_9_nli_passage_diagnostics/"
    "nli_passage_diagnostics.jsonl"
)
INPUT_SOURCE = (
    ROOT / "results" / "phase6" / "4_4" / "primary_verifier_inputs.jsonl"
)

OUTPUT_DIR = ROOT / "results/phase6/4_10_page_title_context"

MODEL_NAME = "cross-encoder/nli-deberta-v3-small"
DEVICE = "cpu"
MAX_LENGTH = 384
BATCH_SIZE = 16

ENTAILMENT_THRESHOLD = 0.75
CONTRADICTION_THRESHOLD = 0.75

LABELS = ["supported", "contradicted", "unverifiable"]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Required input file not found: {path}")

    records = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}: {exc}"
                ) from exc

    return records


def decode_page_title(value: str) -> str:
    """Decode common FEVER/Wikipedia title encodings."""
    replacements = {
        "-LRB-": "(",
        "-RRB-": ")",
        "-LSB-": "[",
        "-RSB-": "]",
        "-LCB-": "{",
        "-RCB-": "}",
        "_": " ",
    }

    result = value
    for old, new in replacements.items():
        result = result.replace(old, new)

    return re.sub(r"\s+", " ", result).strip()


def build_page_title_map(
    source_records: list[dict[str, Any]],
) -> dict[str, str]:
    """
    Map evidence document IDs to their original FEVER page titles.
    Supports common document-ID field names.
    """
    result: dict[str, str] = {}

    document_keys = (
        "evidence_document_id",
        "source_document_id",
        "document_id",
    )

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            page_id = value.get("page_id")

            if isinstance(page_id, str) and page_id.strip():
                for key in document_keys:
                    document_id = value.get(key)
                    if isinstance(document_id, str) and document_id.strip():
                        result[document_id] = decode_page_title(page_id)

            for child in value.values():
                if isinstance(child, (dict, list)):
                    visit(child)

        elif isinstance(value, list):
            for child in value:
                visit(child)

    for record in source_records:
        visit(record)

    return result


def normalize_gold_label(value: Any) -> str:
    label = str(value).strip().upper()

    mapping = {
        "SUPPORTS": "supported",
        "SUPPORTED": "supported",
        "REFUTES": "contradicted",
        "REFUTED": "contradicted",
        "CONTRADICTED": "contradicted",
        "NOT ENOUGH INFO": "unverifiable",
        "NOT_ENOUGH_INFO": "unverifiable",
        "NEI": "unverifiable",
        "UNVERIFIABLE": "unverifiable",
    }

    if label not in mapping:
        raise ValueError(f"Unrecognized gold label: {value!r}")

    return mapping[label]


def normalize_model_labels(model_config: Any) -> dict[str, int]:
    raw = model_config.id2label
    result: dict[str, int] = {}

    for index, label in raw.items():
        normalized = str(label).lower().replace("-", "_").replace(" ", "_")

        if "contradiction" in normalized:
            result["contradiction"] = int(index)
        elif "entailment" in normalized:
            result["entailment"] = int(index)
        elif "neutral" in normalized:
            result["neutral"] = int(index)

    missing = {"contradiction", "entailment", "neutral"} - set(result)
    if missing:
        raise ValueError(
            f"Could not map model labels. id2label={raw}; missing={sorted(missing)}"
        )

    return result


def get_original_scores(passage: dict[str, Any]) -> dict[str, float]:
    """Read the already-saved Phase 6.4.9 passage scores."""
    aliases = {
        "entailment": ("entailment", "entailment_score"),
        "contradiction": ("contradiction", "contradiction_score"),
        "neutral": ("neutral", "neutral_score"),
    }

    scores = {}
    for target, keys in aliases.items():
        value = next((passage[k] for k in keys if k in passage), None)
        if value is None:
            raise KeyError(
                f"Missing original {target} score in passage: "
                f"{list(passage.keys())}"
            )
        scores[target] = float(value)

    return scores


def aggregate_verdict(
    passages: list[dict[str, Any]],
    score_key: str,
) -> tuple[str, bool]:
    has_support = False
    has_contradiction = False

    for passage in passages:
        scores = passage[score_key]

        has_support |= (
            scores["entailment"] >= ENTAILMENT_THRESHOLD
        )
        has_contradiction |= (
            scores["contradiction"] >= CONTRADICTION_THRESHOLD
        )

    conflict = has_support and has_contradiction

    if conflict:
        return "unverifiable", True
    if has_support:
        return "supported", False
    if has_contradiction:
        return "contradicted", False

    return "unverifiable", False


def run_enriched_inference(
    model: Any,
    tokenizer: Any,
    label_ids: dict[str, int],
    passages: list[dict[str, Any]],
) -> list[dict[str, float]]:
    premises = [
        f"Page: {p['page_title']}. Evidence: {p['text']}"
        for p in passages
    ]
    hypotheses = [p["claim"] for p in passages]

    all_scores = []

    for start in range(0, len(passages), BATCH_SIZE):
        batch_premises = premises[start : start + BATCH_SIZE]
        batch_hypotheses = hypotheses[start : start + BATCH_SIZE]

        encoded = tokenizer(
            batch_premises,
            batch_hypotheses,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        encoded = {key: value.to(DEVICE) for key, value in encoded.items()}

        with torch.inference_mode():
            logits = model(**encoded).logits
            probabilities = torch.softmax(logits, dim=-1).cpu()

        for row in probabilities:
            all_scores.append(
                {
                    "entailment": float(row[label_ids["entailment"]]),
                    "contradiction": float(row[label_ids["contradiction"]]),
                    "neutral": float(row[label_ids["neutral"]]),
                }
            )

    return all_scores


def evaluate(
    gold: list[str],
    predictions: list[str],
) -> dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(gold, predictions)),
        "macro_f1": float(
            f1_score(gold, predictions, labels=LABELS, average="macro", zero_division=0)
        ),
        "balanced_accuracy": float(balanced_accuracy_score(gold, predictions)),
        "classification_report": classification_report(
            gold,
            predictions,
            labels=LABELS,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            gold, predictions, labels=LABELS
        ).tolist(),
        "prediction_distribution": dict(Counter(predictions)),
    }


def main() -> None:
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists; refusing to overwrite it: {OUTPUT_DIR}"
        )

    print("Loading Phase 6.4.9 diagnostic records...")
    diagnostic_records = read_jsonl(INPUT_DIAGNOSTICS)

    print("Loading original FEVER evidence metadata...")
    source_records = read_jsonl(INPUT_SOURCE)
    page_title_map = build_page_title_map(source_records)

    print(f"Diagnostic records: {len(diagnostic_records):,}")
    print(f"Evidence document titles mapped: {len(page_title_map):,}")

    # Flatten passages while retaining their parent claim records.
    flattened = []
    missing_titles = []

    for record_index, record in enumerate(diagnostic_records):
        claim = record.get("claim")
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError(
                f"Record {record_index} has no usable claim. "
                f"Available keys: {list(record.keys())}"
            )

        gold = normalize_gold_label(
            record.get("gold_label", record.get("source_label"))
        )

        passages = record.get("passages")
        if not isinstance(passages, list) or not passages:
            raise ValueError(
                f"Record {record_index} has no non-empty 'passages' list."
            )

        for passage_index, passage in enumerate(passages):
            source_document_id = passage.get("source_document_id")
            text = passage.get("text")

            if not isinstance(source_document_id, str):
                raise ValueError(
                    f"Record {record_index}, passage {passage_index}: "
                    "missing source_document_id."
                )
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Record {record_index}, passage {passage_index}: "
                    "missing passage text."
                )

            page_title = page_title_map.get(source_document_id)
            if not page_title:
                missing_titles.append(source_document_id)
                continue

            flattened.append(
                {
                    "record_index": record_index,
                    "passage_index": passage_index,
                    "claim_id": record.get("claim_id"),
                    "claim": claim,
                    "gold": gold,
                    "source_document_id": source_document_id,
                    "page_title": page_title,
                    "text": text,
                    "original_scores": get_original_scores(passage),
                }
            )

    if missing_titles:
        examples = sorted(set(missing_titles))[:10]
        raise ValueError(
            f"Could not map page titles for {len(set(missing_titles))} "
            f"evidence document IDs. Examples: {examples}. "
            "No experiment output has been created."
        )

    print(f"Passages ready for paired comparison: {len(flattened):,}")

    print(f"Loading NLI model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.to(DEVICE)
    model.eval()

    label_ids = normalize_model_labels(model.config)
    print(f"Model label mapping: {label_ids}")

    enriched_scores = run_enriched_inference(
        model, tokenizer, label_ids, flattened
    )

    if len(enriched_scores) != len(flattened):
        raise RuntimeError("Enriched inference count does not match passage count.")

    # Attach scores to each passage in its original parent record.
    record_passages: dict[int, list[dict[str, Any]]] = {
        index: [] for index in range(len(diagnostic_records))
    }

    passage_rows = []

    for item, enriched in zip(flattened, enriched_scores):
        record_passages[item["record_index"]].append(
            {
                "original": item["original_scores"],
                "enriched": enriched,
            }
        )

        passage_rows.append(
            {
                "claim_id": item["claim_id"],
                "source_document_id": item["source_document_id"],
                "page_title": item["page_title"],
                "gold_label": item["gold"],
                "original_entailment": item["original_scores"]["entailment"],
                "original_contradiction": item["original_scores"]["contradiction"],
                "original_neutral": item["original_scores"]["neutral"],
                "enriched_entailment": enriched["entailment"],
                "enriched_contradiction": enriched["contradiction"],
                "enriched_neutral": enriched["neutral"],
            }
        )

    output_records = []
    gold_labels = []
    original_predictions = []
    enriched_predictions = []

    original_conflicts = 0
    enriched_conflicts = 0
    changed_verdicts = 0

    for index, record in enumerate(diagnostic_records):
        original_passages = []
        enriched_passages = []

        for passage_scores in record_passages[index]:
            original_passages.append({"scores": passage_scores["original"]})
            enriched_passages.append({"scores": passage_scores["enriched"]})

        original_prediction, original_conflict = aggregate_verdict(
            original_passages, "scores"
        )
        enriched_prediction, enriched_conflict = aggregate_verdict(
            enriched_passages, "scores"
        )

        gold = normalize_gold_label(
            record.get("gold_label", record.get("source_label"))
        )

        original_conflicts += int(original_conflict)
        enriched_conflicts += int(enriched_conflict)
        changed_verdicts += int(original_prediction != enriched_prediction)

        gold_labels.append(gold)
        original_predictions.append(original_prediction)
        enriched_predictions.append(enriched_prediction)

        output_records.append(
            {
                "claim_id": record.get("claim_id"),
                "claim": record.get("claim"),
                "gold_label": gold,
                "original_prediction": original_prediction,
                "enriched_prediction": enriched_prediction,
                "verdict_changed": original_prediction != enriched_prediction,
                "original_evidence_conflict": original_conflict,
                "enriched_evidence_conflict": enriched_conflict,
                "passage_count": len(record_passages[index]),
            }
        )

    if len(output_records) != len(diagnostic_records):
        raise RuntimeError("Some diagnostic records were not evaluated.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    summary = {
        "experiment": "Phase 6.4.10 - Page-title context",
        "model": MODEL_NAME,
        "device": DEVICE,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "entailment_threshold": ENTAILMENT_THRESHOLD,
        "contradiction_threshold": CONTRADICTION_THRESHOLD,
        "aggregation": "threshold_conflict",
        "diagnostic_cohort_only": True,
        "cohort_description": (
            "The 2,490 records selected by Phase 6.4.8 for NLI-stage "
            "diagnostics; this is not the full FEVER paper_dev benchmark."
        ),
        "record_count": len(output_records),
        "passage_count": len(flattened),
        "page_title_mapping_count": len(page_title_map),
        "original": evaluate(gold_labels, original_predictions),
        "page_title_context": evaluate(gold_labels, enriched_predictions),
        "verdicts_changed": changed_verdicts,
        "original_conflict_records": original_conflicts,
        "enriched_conflict_records": enriched_conflicts,
        "verdict_change_count_by_transition": dict(
            Counter(
                f"{old} -> {new}"
                for old, new in zip(original_predictions, enriched_predictions)
                if old != new
            )
        ),
    }

    with (OUTPUT_DIR / "record_comparison.jsonl").open(
        "w", encoding="utf-8"
    ) as file:
        for row in output_records:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    with (OUTPUT_DIR / "passage_scores.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(passage_rows[0].keys()))
        writer.writeheader()
        writer.writerows(passage_rows)

    with (OUTPUT_DIR / "experiment_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print("\nExperiment completed.")
    print(f"Records evaluated: {len(output_records):,}")
    print(f"Passages evaluated: {len(flattened):,}")
    print(
        f"Original accuracy: "
        f"{summary['original']['accuracy']:.4f}"
    )
    print(
        f"Page-title accuracy: "
        f"{summary['page_title_context']['accuracy']:.4f}"
    )
    print(
        f"Original macro F1: "
        f"{summary['original']['macro_f1']:.4f}"
    )
    print(
        f"Page-title macro F1: "
        f"{summary['page_title_context']['macro_f1']:.4f}"
    )
    print(f"Verdicts changed: {changed_verdicts:,}")
    print(f"Original conflict records: {original_conflicts:,}")
    print(f"Enriched conflict records: {enriched_conflicts:,}")
    print(f"Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
