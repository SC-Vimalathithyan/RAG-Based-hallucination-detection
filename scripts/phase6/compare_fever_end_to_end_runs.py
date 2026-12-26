"""Compare saved Phase 6.4.13 paper_dev runs without model inference."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

if __package__ in (None, ""):
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
else:
    ROOT = Path(__file__).resolve().parents[2]

from scripts.phase6.run_fever_end_to_end_evaluation import (  # noqa: E402
    CONFIG_FILE,
    RETRIEVAL_CONFIG_PATH,
    _checkpoint_metadata,
    _resolve_gold_mapping_path,
)
from src.rag.fever_rag_evaluation import (  # noqa: E402
    CLASSES,
    checkpoint_path_for_output,
    load_prediction_checkpoint,
    load_runtime_claims,
)
from src.rag.fever_retrieval_runner import load_evaluation_config  # noqa: E402


DEFAULT_RUNS_DIR = ROOT / "results" / "phase6" / "4_13_end_to_end_v1"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "phase6" / "4_13_comparison_v1"
RUN_NAMES = {"tfidf": "tfidf_k5", "embedding": "embedding_k5"}
RETRIEVAL_K_VALUES = (1, 3, 5)
COMMON_METADATA_HASHES = (
    "corpus_sha256",
    "provenance_sha256",
    "gold_mapping_sha256",
    "retrieval_config_sha256",
    "phase4_config_sha256",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Saved per-claim predictions not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                raise ValueError(f"Blank JSONL record at {path}:{line_number}")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(
                    f"Expected a JSON object at {path}:{line_number}"
                )
            rows.append(row)
    return rows


def _load_and_validate_run(
    runs_dir: Path,
    retriever: str,
    expected_claim_ids: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    run_dir = runs_dir / RUN_NAMES[retriever]
    summary_path = run_dir / "evaluation_summary.json"
    predictions_path = run_dir / "per_claim_predictions.jsonl"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Saved evaluation summary not found: {summary_path}")
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid evaluation summary: {summary_path}") from exc
    rows = _load_rows(predictions_path)
    configuration = summary.get("configuration")

    if (
        summary.get("split") != "paper_dev"
        or not isinstance(configuration, dict)
        or configuration.get("split") != "paper_dev"
        or configuration.get("paper_test_used") is not False
        or summary.get("gold_evidence_used_for_retrieval") is not False
        or summary.get("gold_evidence_used_for_verifier") is not False
        or summary.get("gold_used_only_after_prediction_for_scoring") is not True
    ):
        raise ValueError(f"{retriever} run is not confirmed paper_dev-only")
    if (
        configuration.get("retriever") != retriever
        or configuration.get("retrieval_top_k") != 5
        or configuration.get("verifier_top_k") != 5
        or configuration.get("gold_evidence_used_for_retrieval") is True
        or configuration.get("gold_evidence_used_for_verifier") is True
    ):
        raise ValueError(f"{retriever} run has incompatible protocol metadata")

    ids = [row.get("claim_id") for row in rows]
    if ids != expected_claim_ids:
        duplicates = len(ids) != len(set(ids))
        raise ValueError(
            f"{retriever} prediction population/order differs from the "
            f"approved manifest (duplicate IDs: {duplicates})"
        )
    for row in rows:
        if (
            row.get("split") != "paper_dev"
            or row.get("gold_label") not in CLASSES
            or row.get("prediction") not in CLASSES
            or not isinstance(row.get("claim"), str)
        ):
            raise ValueError(
                f"{retriever} has a malformed or non-paper_dev prediction row"
            )
    if summary.get("population", {}).get("total_claims") != len(rows):
        raise ValueError(f"{retriever} summary count does not match JSONL rows")

    hashes = {
        "predictions_file_sha256": _sha256(predictions_path),
        "summary_file_sha256": _sha256(summary_path),
    }
    return summary, rows, hashes


def _validate_embedding_checkpoint(
    run_dir: Path,
    rows: list[dict[str, Any]],
    expected_claim_ids: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    retrieval_config = load_evaluation_config(RETRIEVAL_CONFIG_PATH)
    corpus_dir = ROOT / retrieval_config["corpus_directory"]
    phase4_config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    manifest_dir = ROOT / "results" / "phase6" / "4"
    runtime_claims = load_runtime_claims("paper_dev", manifest_dir)
    metadata = _checkpoint_metadata(
        runtime_claims=runtime_claims,
        corpus_path=corpus_dir / "fever_retrieval_corpus.csv",
        provenance_path=corpus_dir / "fever_retrieval_provenance.jsonl",
        gold_mapping_path=_resolve_gold_mapping_path(corpus_dir),
        retrieval_config=retrieval_config,
        retrieval_config_path=RETRIEVAL_CONFIG_PATH,
        phase4_config=phase4_config,
        phase4_config_path=CONFIG_FILE,
        manifest_dir=manifest_dir,
        verifier_top_k=5,
    )
    checkpoint_predictions, complete = load_prediction_checkpoint(
        checkpoint_path_for_output(run_dir),
        metadata,
        runtime_claims,
    )
    if not complete or [row["claim_id"] for row in checkpoint_predictions] != (
        expected_claim_ids
    ):
        raise ValueError("Embedding checkpoint is not complete for this population")
    rows_by_id = {row["claim_id"]: row for row in rows}
    for checkpoint_row in checkpoint_predictions:
        final_row = rows_by_id[checkpoint_row["claim_id"]]
        if (
            checkpoint_row["claim"] != final_row["claim"]
            or checkpoint_row["prediction"] != final_row["prediction"]
        ):
            raise ValueError(
                "Embedding checkpoint predictions do not match final per-claim "
                f"output for {checkpoint_row['claim_id']}"
            )
    return metadata, checkpoint_predictions


def _classification_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    gold = [row["gold_label"] for row in rows]
    predicted = [row["prediction"] for row in rows]
    precision, recall, f1, support = precision_recall_fscore_support(
        gold,
        predicted,
        labels=list(CLASSES),
        zero_division=0,
    )
    class_metrics = {
        label: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(CLASSES)
    }
    return {
        "claim_count": len(rows),
        "accuracy": float(accuracy_score(gold, predicted)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(balanced_accuracy_score(gold, predicted)),
        "per_class": class_metrics,
        "confusion_matrix": confusion_matrix(
            gold,
            predicted,
            labels=list(CLASSES),
        ).tolist(),
        "confusion_matrix_labels": list(CLASSES),
        "prediction_distribution": dict(Counter(predicted)),
        "unverifiable_rate": float(
            sum(label == "unverifiable" for label in predicted) / len(rows)
        ),
        "verification_coverage": float(
            sum(label != "unverifiable" for label in predicted) / len(rows)
        ),
    }


def _retrieval_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    primary = [row for row in rows if row["retrieval_applicable"]]
    if not primary:
        raise ValueError("No retrieval-applicable primary claims were found")
    output: dict[str, Any] = {
        "primary_claims": len(primary),
        "nei_claims_retrieval_not_applicable": len(rows) - len(primary),
        "retrieval_misses_at_5": sum(
            not row["retrieval_hit_at_verifier_k"] for row in primary
        ),
        "by_k": {},
    }
    for k in RETRIEVAL_K_VALUES:
        any_hit = f"gold_reference_hit@{k}"
        complete_hit = f"evidence_set_coverage@{k}"
        output["by_k"][str(k)] = {
            "any_gold_reference_hit_rate": sum(
                row["retrieval_metrics"][any_hit] for row in primary
            )
            / len(primary),
            "complete_alternative_hit_rate": sum(
                row["retrieval_metrics"][complete_hit] for row in primary
            )
            / len(primary),
        }
    return output


def _representative_examples(
    tfidf_rows: list[dict[str, Any]],
    embedding_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    specifications = (
        ("TF-IDF false-supported", "tfidf", "supported"),
        ("TF-IDF false-contradicted", "tfidf", "contradicted"),
        ("TF-IDF false-unverifiable", "tfidf", "unverifiable"),
        ("Embedding false-supported", "embedding", "supported"),
        ("Embedding false-contradicted", "embedding", "contradicted"),
        ("Embedding false-unverifiable", "embedding", "unverifiable"),
    )
    selected: list[dict[str, Any]] = []
    for title, system, wrong_prediction in specifications:
        candidates = tfidf_rows if system == "tfidf" else embedding_rows
        for index, row in enumerate(candidates):
            if row["prediction"] == wrong_prediction and not row["correct"]:
                selected.append(
                    _example_record(
                        title,
                        tfidf_rows[index],
                        embedding_rows[index],
                    )
                )
                break

    retrieval_cases = (
        (
            "Embedding complete-alternative hit; TF-IDF miss",
            lambda left, right: (
                left["retrieval_applicable"]
                and not left["retrieval_hit_at_verifier_k"]
                and right["retrieval_hit_at_verifier_k"]
            ),
        ),
        (
            "TF-IDF complete-alternative hit; embedding miss",
            lambda left, right: (
                left["retrieval_applicable"]
                and left["retrieval_hit_at_verifier_k"]
                and not right["retrieval_hit_at_verifier_k"]
            ),
        ),
        (
            "Both complete-alternative hits; verifier verdicts differ",
            lambda left, right: (
                left["retrieval_applicable"]
                and left["retrieval_hit_at_verifier_k"]
                and right["retrieval_hit_at_verifier_k"]
                and left["prediction"] != right["prediction"]
            ),
        ),
    )
    for title, condition in retrieval_cases:
        for left, right in zip(tfidf_rows, embedding_rows):
            if condition(left, right):
                selected.append(_example_record(title, left, right))
                break
    return selected


def _example_record(
    category: str,
    tfidf: dict[str, Any],
    embedding: dict[str, Any],
) -> dict[str, Any]:
    def evidence(row: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                "document_id": item.get("document_id"),
                "page_title": item.get("page_title"),
                "text": item.get("text"),
            }
            for item in row.get("retrieved_evidence", [])[:2]
        ]

    return {
        "category": category,
        "claim_id": tfidf["claim_id"],
        "claim": tfidf["claim"],
        "gold_label": tfidf["gold_label"],
        "tfidf": {
            "prediction": tfidf["prediction"],
            "correct": tfidf["correct"],
            "complete_alternative_hit_at_5": tfidf[
                "retrieval_hit_at_verifier_k"
            ],
            "retrieved_evidence_top_2": evidence(tfidf),
            "verification_reason": tfidf["verification_reason"],
        },
        "embedding": {
            "prediction": embedding["prediction"],
            "correct": embedding["correct"],
            "complete_alternative_hit_at_5": embedding[
                "retrieval_hit_at_verifier_k"
            ],
            "retrieved_evidence_top_2": evidence(embedding),
            "verification_reason": embedding["verification_reason"],
        },
    }


def build_comparison(
    tfidf_summary: dict[str, Any],
    tfidf_rows: list[dict[str, Any]],
    embedding_summary: dict[str, Any],
    embedding_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if len(tfidf_rows) != len(embedding_rows):
        raise ValueError("Retriever runs have different claim counts")
    for left, right in zip(tfidf_rows, embedding_rows):
        for key in ("claim_id", "claim", "gold_label", "split"):
            if left.get(key) != right.get(key):
                raise ValueError(
                    f"Retriever runs differ on {key} at {left.get('claim_id')}"
                )
    for field in COMMON_METADATA_HASHES:
        if (
            tfidf_summary["configuration"].get(field)
            != embedding_summary["configuration"].get(field)
        ):
            raise ValueError(
                f"Retriever runs differ in common input {field}"
            )

    tfidf_classification = _classification_metrics(tfidf_rows)
    embedding_classification = _classification_metrics(embedding_rows)
    tfidf_retrieval = _retrieval_metrics(tfidf_rows)
    embedding_retrieval = _retrieval_metrics(embedding_rows)
    prediction_transitions = Counter(
        (left["prediction"], right["prediction"])
        for left, right in zip(tfidf_rows, embedding_rows)
    )
    correctness_transitions = Counter(
        (bool(left["correct"]), bool(right["correct"]))
        for left, right in zip(tfidf_rows, embedding_rows)
    )
    retrieval_transitions = Counter(
        (
            bool(left["retrieval_hit_at_verifier_k"]),
            bool(right["retrieval_hit_at_verifier_k"]),
        )
        for left, right in zip(tfidf_rows, embedding_rows)
        if left["retrieval_applicable"]
    )
    delta_metrics = {
        metric: embedding_classification[metric] - tfidf_classification[metric]
        for metric in (
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "balanced_accuracy",
            "unverifiable_rate",
            "verification_coverage",
        )
    }
    retrieval_delta = {
        str(k): {
            metric: (
                embedding_retrieval["by_k"][str(k)][metric]
                - tfidf_retrieval["by_k"][str(k)][metric]
            )
            for metric in (
                "any_gold_reference_hit_rate",
                "complete_alternative_hit_rate",
            )
        }
        for k in RETRIEVAL_K_VALUES
    }
    paired_claims: list[dict[str, Any]] = []
    for left, right in zip(tfidf_rows, embedding_rows):
        paired_claims.append(
            {
                "claim_id": left["claim_id"],
                "gold_label": left["gold_label"],
                "tfidf_prediction": left["prediction"],
                "embedding_prediction": right["prediction"],
                "tfidf_correct": bool(left["correct"]),
                "embedding_correct": bool(right["correct"]),
                "retrieval_applicable": bool(left["retrieval_applicable"]),
                "tfidf_complete_alternative_hit_at_5": (
                    bool(left["retrieval_hit_at_verifier_k"])
                    if left["retrieval_applicable"]
                    else None
                ),
                "embedding_complete_alternative_hit_at_5": (
                    bool(right["retrieval_hit_at_verifier_k"])
                    if right["retrieval_applicable"]
                    else None
                ),
            }
        )
    summary = {
        "experiment": "Phase 6.4.13 saved-run paired comparison",
        "split": "paper_dev",
        "claim_count": len(tfidf_rows),
        "retrieval": {
            "tfidf": tfidf_retrieval,
            "embedding": embedding_retrieval,
            "embedding_minus_tfidf_rate_delta": retrieval_delta,
            "paired_complete_alternative_hit_transitions_at_5": {
                "both_hit": retrieval_transitions[(True, True)],
                "embedding_only_hit": retrieval_transitions[(False, True)],
                "tfidf_only_hit": retrieval_transitions[(True, False)],
                "both_miss": retrieval_transitions[(False, False)],
            },
        },
        "classification": {
            "tfidf": tfidf_classification,
            "embedding": embedding_classification,
            "embedding_minus_tfidf_delta": delta_metrics,
            "paired_prediction_transitions": {
                f"{left}_to_{right}": count
                for (left, right), count in sorted(
                    prediction_transitions.items()
                )
            },
            "paired_correctness_transitions": {
                "both_correct": correctness_transitions[(True, True)],
                "tfidf_only_correct": correctness_transitions[(True, False)],
                "embedding_only_correct": correctness_transitions[(False, True)],
                "both_incorrect": correctness_transitions[(False, False)],
            },
        },
        "methodology": {
            "classification_population": "All eligible paper_dev claims.",
            "retrieval_population": (
                "Primary evidence-eligible claims only; NEI claims are "
                "verifier-only and retrieval is not applicable."
            ),
            "retrieval_hit_definition": (
                "At least one complete valid alternative evidence set is "
                "fully represented among the top-K retrieved document IDs."
            ),
            "confusion_matrix_order": list(CLASSES),
            "zero_division": 0,
            "retrieval_miss_and_verifier_error_note": (
                "These are separate diagnostic strata and do not form a "
                "complete classification-error decomposition."
            ),
        },
        "representative_examples": _representative_examples(
            tfidf_rows,
            embedding_rows,
        ),
    }
    return summary, paired_claims


def compare_saved_runs(
    runs_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite comparison output directory: {output_dir}"
        )
    manifest_dir = ROOT / "results" / "phase6" / "4"
    runtime_claims = load_runtime_claims("paper_dev", manifest_dir)
    expected_claim_ids = [claim.claim_id for claim in runtime_claims]
    tfidf_summary, tfidf_rows, tfidf_hashes = _load_and_validate_run(
        runs_dir,
        "tfidf",
        expected_claim_ids,
    )
    embedding_summary, embedding_rows, embedding_hashes = _load_and_validate_run(
        runs_dir,
        "embedding",
        expected_claim_ids,
    )
    checkpoint_metadata, checkpoint_predictions = _validate_embedding_checkpoint(
        runs_dir / RUN_NAMES["embedding"],
        embedding_rows,
        expected_claim_ids,
    )
    comparison, paired_claims = build_comparison(
        tfidf_summary,
        tfidf_rows,
        embedding_summary,
        embedding_rows,
    )
    comparison["input_integrity"] = {
        "manifest_claim_count": len(expected_claim_ids),
        "manifest_claim_ids_sha256": hashlib.sha256(
            "\n".join(expected_claim_ids).encode("utf-8")
        ).hexdigest(),
        "tfidf_files": tfidf_hashes,
        "embedding_files": embedding_hashes,
        "embedding_checkpoint_validated": True,
        "embedding_checkpoint_schema_version": (
            checkpoint_metadata["checkpoint_schema_version"]
        ),
        "embedding_checkpoint_prediction_count": len(checkpoint_predictions),
        "embedding_model_identifiers": checkpoint_metadata["model_identifiers"],
        "common_configuration_hashes": {
            field: tfidf_summary["configuration"][field]
            for field in COMMON_METADATA_HASHES
        },
        "tfidf_immutable_model_revisions_recorded": False,
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "comparison_summary.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    with (output_dir / "paired_claim_comparison.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(paired_claims[0]))
        writer.writeheader()
        writer.writerows(paired_claims)
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    result = compare_saved_runs(args.runs_dir, args.output_dir)
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "claim_count": result["claim_count"],
                "classification_delta": result["classification"][
                    "embedding_minus_tfidf_delta"
                ],
                "retrieval_delta_at_5": result["retrieval"][
                    "embedding_minus_tfidf_rate_delta"
                ]["5"],
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
