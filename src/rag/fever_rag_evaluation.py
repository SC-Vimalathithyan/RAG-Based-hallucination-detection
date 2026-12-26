"""Leakage-separated FEVER retrieval-plus-verification evaluation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .fever_retrieval_evaluation import (
    DEFAULT_DATA_DIR,
    EvaluationClaim,
    load_fever_evaluation_dataset,
)
from .fever_retrieval_protocol_metrics import (
    PROTOCOL_TOP_K_VALUES,
    calculate_protocol_claim_metrics,
)
from .phase6_eligibility import (
    DEFAULT_MANIFEST_DIR,
    DEFAULT_VERSIONED_OUTPUT_DIR,
    Phase6Population,
    load_phase6_population,
)


DEFAULT_OUTPUT_DIR = (
    DEFAULT_VERSIONED_OUTPUT_DIR.parent / "4_13_end_to_end_v1"
)
LABEL_MAP = {
    "SUPPORTS": "supported",
    "REFUTES": "contradicted",
    "NOT ENOUGH INFO": "unverifiable",
}
CLASSES = ("supported", "contradicted", "unverifiable")
CHECKPOINT_SCHEMA_VERSION = 2
CHECKPOINT_DIRECTORY_NAME = ".phase6_4_13_checkpoint"
CHECKPOINT_FILE_NAME = "checkpoint.json"
FINAL_OUTPUT_FILENAMES = (
    "per_claim_predictions.jsonl",
    "evaluation_summary.json",
)
_PREDICTION_FIELDS = {
    "claim_id",
    "claim",
    "split",
    "prediction",
    "evidence_conflict",
    "verification_reason",
    "verifier_scores",
    "retrieved_passages",
}
_PASSAGE_FIELDS = {
    "rank",
    "document_id",
    "text",
    "retrieval_score",
    "domain",
}


@dataclass(frozen=True)
class RuntimeClaim:
    """Only non-gold fields allowed into the inference loop."""

    claim_id: str
    claim: str
    split: str


@dataclass(frozen=True)
class GoldEvaluationRecord:
    """Gold label and complete evidence alternatives for scoring only."""

    claim_id: str
    source_record_id: int
    split: str
    source_label: str
    alternatives: tuple[tuple[str, ...], ...]


def checkpoint_path_for_output(output_dir: str | Path) -> Path:
    """Return the private checkpoint location for one experiment output."""
    return (
        Path(output_dir)
        / CHECKPOINT_DIRECTORY_NAME
        / CHECKPOINT_FILE_NAME
    )


def validate_checkpoint_output_directory(output_dir: str | Path) -> None:
    """Reject resume directories with missing checkpoints or unrelated files."""
    directory = Path(output_dir)
    if not directory.is_dir():
        raise FileNotFoundError(
            f"Checkpointed output directory not found: {directory}"
        )
    checkpoint_directory = directory / CHECKPOINT_DIRECTORY_NAME
    checkpoint_path = checkpoint_path_for_output(directory)
    if not checkpoint_directory.is_dir() or not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Resume checkpoint not found: {checkpoint_path}"
        )

    allowed_output_names = {
        CHECKPOINT_DIRECTORY_NAME,
        "per_claim_predictions.jsonl",
        "evaluation_summary.json",
    }
    temporary_prefixes = (
        ".per_claim_predictions.jsonl.",
        ".evaluation_summary.json.",
    )
    unexpected_output = [
        item.name
        for item in directory.iterdir()
        if item.name not in allowed_output_names
        and not (
            item.name.endswith(".tmp")
            and item.name.startswith(temporary_prefixes)
        )
    ]
    if unexpected_output:
        raise ValueError(
            f"Unexpected files in checkpointed output directory: "
            f"{unexpected_output}"
        )

    allowed_checkpoint_names = {CHECKPOINT_FILE_NAME}
    unexpected_checkpoint = [
        item.name
        for item in checkpoint_directory.iterdir()
        if item.name not in allowed_checkpoint_names
        and not (
            item.name.startswith(f".{CHECKPOINT_FILE_NAME}.")
            and item.name.endswith(".tmp")
        )
    ]
    if unexpected_checkpoint:
        raise ValueError(
            f"Unexpected files in checkpoint directory: "
            f"{unexpected_checkpoint}"
        )


def _validate_runtime_claims(runtime_claims: list[RuntimeClaim]) -> None:
    claim_ids: set[str] = set()
    for claim in runtime_claims:
        if claim.split != "paper_dev":
            raise ValueError("Checkpoints are restricted to paper_dev claims")
        if (
            not isinstance(claim.claim_id, str)
            or not claim.claim_id
            or claim.claim_id in claim_ids
        ):
            raise ValueError(
                f"Missing or duplicate runtime claim ID: {claim.claim_id!r}"
            )
        if not isinstance(claim.claim, str) or not claim.claim.strip():
            raise ValueError(f"Empty runtime claim text: {claim.claim_id}")
        claim_ids.add(claim.claim_id)


def _validate_checkpoint_metadata(
    metadata: Any,
    runtime_claims: list[RuntimeClaim],
) -> None:
    if not isinstance(metadata, dict):
        raise ValueError("Checkpoint metadata must be a mapping")
    required_fields = {
        "split",
        "retriever",
        "retrieval_top_k",
        "verifier_top_k",
        "claim_count",
        "ordered_claim_ids",
        "runtime_population_sha256",
        "corpus_sha256",
        "provenance_sha256",
        "gold_mapping_path",
        "gold_mapping_sha256",
        "retrieval_config_path",
        "retrieval_config_sha256",
        "phase4_config_path",
        "phase4_config_sha256",
        "manifest_sha256",
        "model_identifiers",
        "checkpoint_schema_version",
    }
    if not required_fields <= set(metadata):
        raise ValueError(
            "Checkpoint metadata is missing required fields: "
            f"{sorted(required_fields - set(metadata))}"
        )
    if (
        metadata["split"] != "paper_dev"
        or metadata["retriever"] != "embedding"
        or metadata["checkpoint_schema_version"] != CHECKPOINT_SCHEMA_VERSION
        or metadata["claim_count"] != len(runtime_claims)
        or metadata["ordered_claim_ids"]
        != [claim.claim_id for claim in runtime_claims]
    ):
        raise ValueError(
            "Checkpoint metadata does not describe the ordered embedding "
            "paper_dev population"
        )
    for field in (
        "runtime_population_sha256",
        "corpus_sha256",
        "provenance_sha256",
        "gold_mapping_path",
        "gold_mapping_sha256",
        "retrieval_config_path",
        "retrieval_config_sha256",
        "phase4_config_path",
        "phase4_config_sha256",
    ):
        if not isinstance(metadata[field], str) or not metadata[field]:
            raise ValueError(
                f"Checkpoint metadata has invalid {field}"
            )
    if not isinstance(metadata["manifest_sha256"], dict) or not (
        metadata["manifest_sha256"]
    ):
        raise ValueError("Checkpoint metadata has invalid manifest hashes")
    if not isinstance(metadata["model_identifiers"], dict):
        raise ValueError("Checkpoint metadata has invalid model identifiers")
    model_identifiers = metadata["model_identifiers"]
    model_keys = {
        "retrieval_embedding",
        "verifier_embedding",
        "verifier_nli",
        "baseline_model",
        "baseline_model_sha256",
    }
    if set(model_identifiers) != model_keys:
        raise ValueError(
            "Checkpoint metadata has incomplete model identifiers"
        )
    for model_key in (
        "retrieval_embedding",
        "verifier_embedding",
        "verifier_nli",
    ):
        identity = model_identifiers[model_key]
        if (
            not isinstance(identity, dict)
            or set(identity) != {"model_id", "revision"}
            or not isinstance(identity["model_id"], str)
            or not identity["model_id"]
            or not isinstance(identity["revision"], str)
            or not identity["revision"]
        ):
            raise ValueError(
                f"Checkpoint metadata has invalid {model_key} identity"
            )
    if (
        not isinstance(model_identifiers["baseline_model"], str)
        or not model_identifiers["baseline_model"]
        or not isinstance(model_identifiers["baseline_model_sha256"], str)
        or not model_identifiers["baseline_model_sha256"]
    ):
        raise ValueError("Checkpoint metadata has invalid baseline model identity")


def _prediction_content_sha256(predictions: list[dict[str, Any]]) -> str:
    """Hash a deterministic JSON encoding while preserving prediction order."""
    serialized = json.dumps(
        predictions,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _completed_output_hashes(output_dir: str | Path) -> dict[str, str]:
    directory = Path(output_dir)
    hashes: dict[str, str] = {}
    for filename in FINAL_OUTPUT_FILENAMES:
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"Completed evaluation output is missing: {path}"
            )
        hashes[filename] = _sha256_file(path)
    return hashes


def _validate_completed_outputs(
    output_dir: str | Path,
    expected_hashes: Any,
) -> None:
    if (
        not isinstance(expected_hashes, dict)
        or set(expected_hashes) != set(FINAL_OUTPUT_FILENAMES)
        or any(
            not isinstance(value, str) or len(value) != 64
            for value in expected_hashes.values()
        )
    ):
        raise ValueError("Completed checkpoint output hashes are invalid")
    actual_hashes = _completed_output_hashes(output_dir)
    if actual_hashes != expected_hashes:
        raise ValueError(
            "Completed evaluation output hash mismatch; refusing to treat "
            "the checkpoint as complete"
        )


def _validate_prediction_record(
    record: Any,
    claim: RuntimeClaim,
    index: int,
) -> None:
    if not isinstance(record, dict) or set(record) != _PREDICTION_FIELDS:
        raise ValueError(
            f"Checkpoint prediction {index} has an invalid record schema"
        )
    if (
        record["claim_id"] != claim.claim_id
        or record["claim"] != claim.claim
        or record["split"] != claim.split
    ):
        raise ValueError(
            f"Checkpoint prediction {index} does not match the ordered "
            f"runtime claim {claim.claim_id}"
        )
    if record["prediction"] not in CLASSES:
        raise ValueError(
            f"Checkpoint prediction {claim.claim_id} has an invalid verdict"
        )
    if not isinstance(record["evidence_conflict"], bool):
        raise ValueError(
            f"Checkpoint prediction {claim.claim_id} has invalid conflict flag"
        )
    if record["evidence_conflict"] and record["prediction"] != "unverifiable":
        raise ValueError(
            f"Checkpoint prediction {claim.claim_id} violates the conflict policy"
        )
    if not isinstance(record["verification_reason"], str):
        raise ValueError(
            f"Checkpoint prediction {claim.claim_id} has invalid reason"
        )
    if not isinstance(record["verifier_scores"], dict):
        raise ValueError(
            f"Checkpoint prediction {claim.claim_id} has invalid verifier scores"
        )
    passages = record["retrieved_passages"]
    if not isinstance(passages, list):
        raise ValueError(
            f"Checkpoint prediction {claim.claim_id} has invalid passages"
        )
    verifier_scores = record["verifier_scores"]
    required_score_fields = {
        "max_entailment_score",
        "max_contradiction_score",
        "max_neutral_score",
        "nli_evidence_scores",
        "semantic_evidence_scores",
        "baseline_result",
    }
    optional_score_fields = {
        "semantic_similarity",
        "sentence_semantic_similarity",
        "evidence_used",
    }
    if passages and not optional_score_fields <= set(verifier_scores):
        raise ValueError(
            f"Checkpoint prediction {claim.claim_id} is missing verifier "
            "scores for retrieved evidence"
        )
    if not passages and optional_score_fields & set(verifier_scores):
        raise ValueError(
            f"Checkpoint prediction {claim.claim_id} has verifier scores "
            "without retrieved evidence"
        )
    if (
        not required_score_fields <= set(verifier_scores)
        or (
            not set(verifier_scores)
            <= required_score_fields | optional_score_fields
        )
        or (
            "semantic_similarity" in verifier_scores
            and "sentence_semantic_similarity" not in verifier_scores
        )
        or (
            "sentence_semantic_similarity" in verifier_scores
            and "semantic_similarity" not in verifier_scores
        )
    ):
        raise ValueError(
            f"Checkpoint prediction {claim.claim_id} has invalid verifier "
            "score fields"
        )
    for field in (
        "max_entailment_score",
        "max_contradiction_score",
        "max_neutral_score",
        "semantic_similarity",
        "sentence_semantic_similarity",
    ):
        value = verifier_scores.get(field)
        if value is not None and (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
        ):
            raise ValueError(
                f"Checkpoint prediction {claim.claim_id} has invalid "
                f"{field}"
            )
    for field in (
        "nli_evidence_scores",
        "semantic_evidence_scores",
    ):
        if not isinstance(verifier_scores[field], list):
            raise ValueError(
                f"Checkpoint prediction {claim.claim_id} has invalid {field}"
            )
    if "evidence_used" in verifier_scores and not isinstance(
        verifier_scores["evidence_used"], list
    ):
        raise ValueError(
            f"Checkpoint prediction {claim.claim_id} has invalid evidence_used"
        )
    if (
        verifier_scores["baseline_result"] is not None
        and not isinstance(verifier_scores["baseline_result"], dict)
    ):
        raise ValueError(
            f"Checkpoint prediction {claim.claim_id} has invalid baseline result"
        )
    for rank, passage in enumerate(passages, start=1):
        if not isinstance(passage, dict) or set(passage) != _PASSAGE_FIELDS:
            raise ValueError(
                f"Checkpoint prediction {claim.claim_id} has malformed "
                f"passage {rank}"
            )
        score = passage["retrieval_score"]
        if (
            not isinstance(passage["rank"], int)
            or isinstance(passage["rank"], bool)
            or passage["rank"] != rank
            or not isinstance(passage["document_id"], str)
            or not passage["document_id"]
            or not isinstance(passage["text"], str)
            or not passage["text"].strip()
            or not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not math.isfinite(score)
            or (
                passage["domain"] is not None
                and not isinstance(passage["domain"], str)
            )
        ):
            raise ValueError(
                f"Checkpoint prediction {claim.claim_id} has invalid "
                f"passage {rank}"
            )
    try:
        json.dumps(record, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Checkpoint prediction {claim.claim_id} is not valid JSON"
        ) from exc


def _validate_prediction_prefix(
    predictions: Any,
    runtime_claims: list[RuntimeClaim],
    completed_count: Any,
) -> list[dict[str, Any]]:
    if (
        not isinstance(predictions, list)
        or not isinstance(completed_count, int)
        or isinstance(completed_count, bool)
        or completed_count != len(predictions)
        or completed_count > len(runtime_claims)
    ):
        raise ValueError("Checkpoint completed prediction count is invalid")

    validated: list[dict[str, Any]] = []
    seen: set[str] = set()
    expected_ids = {claim.claim_id for claim in runtime_claims}
    for index, record in enumerate(predictions):
        claim = runtime_claims[index]
        if isinstance(record, dict):
            claim_id = record.get("claim_id")
            if claim_id in seen:
                raise ValueError(
                    f"Duplicate checkpoint claim record: {claim_id}"
                )
            if claim_id not in expected_ids:
                raise ValueError(
                    f"Unexpected checkpoint claim record: {claim_id!r}"
                )
            seen.add(claim_id)
        _validate_prediction_record(record, claim, index + 1)
        validated.append(record)
    return validated


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            json.dump(
                payload,
                file,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def write_prediction_checkpoint(
    checkpoint_path: str | Path,
    metadata: dict[str, Any],
    runtime_claims: list[RuntimeClaim],
    predictions: list[dict[str, Any]],
    *,
    complete: bool = False,
    completed_output_hashes: dict[str, str] | None = None,
) -> None:
    """Atomically persist one validated ordered prefix of runtime predictions."""
    _validate_runtime_claims(runtime_claims)
    _validate_checkpoint_metadata(metadata, runtime_claims)
    if not isinstance(complete, bool):
        raise ValueError("Checkpoint completion marker must be boolean")
    try:
        json.dumps(metadata, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Checkpoint metadata is not valid JSON") from exc
    validated = _validate_prediction_prefix(
        predictions,
        runtime_claims,
        len(predictions),
    )
    if complete and len(validated) != len(runtime_claims):
        raise ValueError(
            "A checkpoint cannot be complete before all claims finish"
        )
    if complete:
        _validate_completed_output_hashes_argument(completed_output_hashes)
    elif completed_output_hashes is not None:
        raise ValueError(
            "Incomplete checkpoints cannot contain final output hashes"
        )

    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "metadata": metadata,
        "completed_count": len(validated),
        "complete": complete,
        "predictions": validated,
        "predictions_sha256": _prediction_content_sha256(validated),
        "completed_output_hashes": completed_output_hashes,
    }
    _atomic_write_json(Path(checkpoint_path), payload)


def _validate_completed_output_hashes_argument(
    hashes: Any,
) -> None:
    if (
        not isinstance(hashes, dict)
        or set(hashes) != set(FINAL_OUTPUT_FILENAMES)
        or any(
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in hashes.values()
        )
    ):
        raise ValueError(
            "A completed checkpoint requires SHA-256 hashes for both "
            "final output files"
        )


def load_prediction_checkpoint(
    checkpoint_path: str | Path,
    expected_metadata: dict[str, Any],
    runtime_claims: list[RuntimeClaim],
) -> tuple[list[dict[str, Any]], bool]:
    """Load a checkpoint only if metadata and its completed claim prefix match."""
    _validate_runtime_claims(runtime_claims)
    _validate_checkpoint_metadata(expected_metadata, runtime_claims)
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid or unreadable checkpoint: {path}") from exc
    if (
        not isinstance(payload, dict)
        or set(payload)
        != {
            "schema_version",
            "metadata",
            "completed_count",
            "complete",
            "predictions",
            "predictions_sha256",
            "completed_output_hashes",
        }
        or payload.get("schema_version") != CHECKPOINT_SCHEMA_VERSION
    ):
        raise ValueError(f"Unsupported or malformed checkpoint: {path}")
    if payload.get("metadata") != expected_metadata:
        raise ValueError(
            "Checkpoint metadata does not match this run's split, population, "
            "corpus, mapping, configuration, or model identifiers"
        )
    if not isinstance(payload.get("complete"), bool):
        raise ValueError("Checkpoint completion marker is invalid")
    predictions = _validate_prediction_prefix(
        payload.get("predictions"),
        runtime_claims,
        payload.get("completed_count"),
    )
    expected_prediction_hash = _prediction_content_sha256(predictions)
    if payload.get("predictions_sha256") != expected_prediction_hash:
        raise ValueError(
            "Checkpoint prediction-content SHA-256 mismatch; predictions "
            "may have been altered or corrupted"
        )
    if payload["complete"] and len(predictions) != len(runtime_claims):
        raise ValueError(
            "Checkpoint is marked complete but does not contain every claim"
        )
    if payload["complete"]:
        checkpoint_output_dir = path.parent.parent
        _validate_completed_outputs(
            checkpoint_output_dir,
            payload["completed_output_hashes"],
        )
    elif payload["completed_output_hashes"] is not None:
        raise ValueError(
            "Incomplete checkpoint unexpectedly contains final output hashes"
        )
    return predictions, payload["complete"]


def run_checkpointed_predictions(
    runtime_claims: list[RuntimeClaim],
    predict: Callable[[RuntimeClaim], dict[str, Any]],
    *,
    checkpoint_path: str | Path,
    metadata: dict[str, Any],
    checkpoint_interval: int = 100,
    resume: bool = False,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """Run only the remaining claims, checkpointing ordered predictions."""
    _validate_runtime_claims(runtime_claims)
    if (
        not isinstance(checkpoint_interval, int)
        or isinstance(checkpoint_interval, bool)
        or checkpoint_interval < 1
    ):
        raise ValueError("checkpoint_interval must be a positive integer")
    path = Path(checkpoint_path)
    if resume:
        predictions, complete = load_prediction_checkpoint(
            path,
            metadata,
            runtime_claims,
        )
        if complete:
            raise FileExistsError(
                "Checkpoint is already complete; refusing duplicate processing"
            )
    else:
        if path.exists():
            raise FileExistsError(
                f"Checkpoint already exists; use --resume: {path}"
            )
        predictions = []
        write_prediction_checkpoint(
            path,
            metadata,
            runtime_claims,
            predictions,
        )

    for claim in runtime_claims[len(predictions):]:
        inference_result = predict(claim)
        if not isinstance(inference_result, dict):
            raise ValueError(
                f"Prediction for {claim.claim_id} must be a mapping"
            )
        if {"claim_id", "claim", "split"} & set(inference_result):
            raise ValueError(
                f"Prediction for {claim.claim_id} contains reserved "
                "identity fields"
            )
        record = {
            "claim_id": claim.claim_id,
            "claim": claim.claim,
            "split": claim.split,
            **inference_result,
        }
        _validate_prediction_record(record, claim, len(predictions) + 1)
        predictions.append(record)
        completed_count = len(predictions)
        if (
            completed_count % checkpoint_interval == 0
            or completed_count == len(runtime_claims)
        ):
            write_prediction_checkpoint(
                path,
                metadata,
                runtime_claims,
                predictions,
            )
        if on_progress is not None and (
            completed_count % checkpoint_interval == 0
            or completed_count == len(runtime_claims)
        ):
            on_progress(completed_count, len(runtime_claims))
    return predictions


def mark_prediction_checkpoint_complete(
    checkpoint_path: str | Path,
    metadata: dict[str, Any],
    runtime_claims: list[RuntimeClaim],
    predictions: list[dict[str, Any]],
    *,
    output_dir: str | Path,
) -> None:
    """Mark the validated final prediction checkpoint as fully scored/written."""
    path = Path(checkpoint_path).resolve()
    directory = Path(output_dir).resolve()
    if path != checkpoint_path_for_output(directory).resolve():
        raise ValueError(
            "Checkpoint path does not belong to the completed output directory"
        )
    existing, complete = load_prediction_checkpoint(
        path,
        metadata,
        runtime_claims,
    )
    if complete:
        raise FileExistsError("Checkpoint was already marked complete")
    existing_json = json.dumps(
        existing,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
    )
    predictions_json = json.dumps(
        predictions,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
    )
    if existing_json != predictions_json or len(existing) != len(runtime_claims):
        raise ValueError(
            "Cannot mark checkpoint complete: saved predictions differ from "
            "the final runtime population"
        )
    write_prediction_checkpoint(
        checkpoint_path,
        metadata,
        runtime_claims,
        predictions,
        complete=True,
        completed_output_hashes=_completed_output_hashes(directory),
    )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def load_runtime_claims(
    split: str = "paper_dev",
    manifest_dir: str | Path = DEFAULT_MANIFEST_DIR,
) -> list[RuntimeClaim]:
    """Project approved manifest records to claim-only runtime inputs."""
    if split != "paper_dev":
        raise ValueError(
            "End-to-end evaluation is restricted to paper_dev; "
            "paper_test is not available in this implementation."
        )
    directory = Path(manifest_dir)

    def read_manifest_rows(filename: str) -> list[dict[str, Any]]:
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError(f"Required Phase 6 manifest not found: {path}")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in Phase 6 manifest: {path}") from exc
        if not isinstance(payload, dict) or payload.get("schema_version") != 1:
            raise ValueError(
                f"Unsupported Phase 6 manifest schema in {path}; "
                "expected schema_version=1"
            )
        rows = payload.get("records")
        if not isinstance(rows, list) or any(
            not isinstance(row, dict) for row in rows
        ):
            raise ValueError(f"Invalid manifest records in {path}")
        return rows

    def read_runtime_manifest(filename: str) -> list[RuntimeClaim]:
        projected: list[RuntimeClaim] = []
        for row in read_manifest_rows(filename):
            example_id = row.get("example_id")
            row_split = row.get("split")
            claim = row.get("claim")
            if (
                not isinstance(example_id, str)
                or not example_id
                or row_split not in {"train", "paper_dev", "paper_test"}
                or not isinstance(claim, str)
                or not claim.strip()
            ):
                raise ValueError(
                    f"Invalid runtime claim fields in {filename}: "
                    f"{example_id!r}"
                )
            projected.append(
                RuntimeClaim(
                    claim_id=example_id,
                    claim=claim,
                    split=row_split,
                )
            )
        return projected

    records: list[RuntimeClaim] = []
    seen: set[str] = set()
    for filename in (
        "primary_verifier_eligible.json",
        "nei_verifier_only_eligible.json",
    ):
        for runtime_claim in read_runtime_manifest(filename):
            if runtime_claim.claim_id in seen:
                raise ValueError(
                    "Duplicate runtime manifest identity: "
                    f"{runtime_claim.claim_id}"
                )
            seen.add(runtime_claim.claim_id)
            if runtime_claim.split == split:
                records.append(runtime_claim)

    duplicate_ids: set[str] = set()
    for row in read_manifest_rows("duplicate_claim_exclusions.json"):
        example_id = row.get("excluded_example_id")
        excluded_split = row.get("original_split")
        if (
            not isinstance(example_id, str)
            or not example_id
            or excluded_split not in {"train", "paper_dev", "paper_test"}
            or example_id in duplicate_ids
        ):
            raise ValueError(
                "Invalid duplicate exclusion identity in Phase 6 manifest"
            )
        duplicate_ids.add(example_id)

    return [
        record
        for record in sorted(records, key=lambda row: row.claim_id)
        if record.claim_id not in duplicate_ids
    ]


def load_corpus_provenance(
    corpus_dir: str | Path = DEFAULT_DATA_DIR,
) -> dict[str, dict[str, Any]]:
    """Load document provenance separately from inference inputs."""
    path = Path(corpus_dir) / "fever_retrieval_provenance.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Corpus provenance file not found: {path}")

    provenance: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                raise ValueError(
                    f"Blank provenance JSONL line at {path}:{line_number}"
                )
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid provenance JSON at {path}:{line_number}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(
                    f"Expected provenance object at {path}:{line_number}"
                )
            document_id = row.get("document_id")
            page_id = row.get("page_id")
            sentence_id = row.get("sentence_id")
            if (
                not isinstance(document_id, str)
                or not document_id
                or not isinstance(page_id, str)
                or not page_id
                or not isinstance(sentence_id, int)
                or isinstance(sentence_id, bool)
                or sentence_id < 0
            ):
                raise ValueError(
                    f"Invalid provenance identity at {path}:{line_number}"
                )
            if document_id in provenance:
                raise ValueError(
                    f"Duplicate provenance document ID: {document_id}"
                )
            provenance[document_id] = row
    if not provenance:
        raise ValueError(f"Corpus provenance file is empty: {path}")
    return provenance


def retrieve_and_verify(
    claim: str,
    retriever: Any,
    verifier: Any,
    *,
    retrieval_top_k: int = 5,
    verifier_top_k: int = 5,
) -> dict[str, Any]:
    """Run inference using only claim text and retrieved passage text/IDs."""
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("claim must be a non-empty string")
    if (
        not isinstance(retrieval_top_k, int)
        or isinstance(retrieval_top_k, bool)
        or retrieval_top_k not in PROTOCOL_TOP_K_VALUES
    ):
        raise ValueError(
            f"retrieval_top_k must be one of {PROTOCOL_TOP_K_VALUES}"
        )
    if (
        not isinstance(verifier_top_k, int)
        or isinstance(verifier_top_k, bool)
        or verifier_top_k not in PROTOCOL_TOP_K_VALUES
        or verifier_top_k > retrieval_top_k
    ):
        raise ValueError(
            "verifier_top_k must be an approved protocol K no greater "
            "than retrieval_top_k"
        )
    retrieve = getattr(retriever, "retrieve", None)
    verify_answer = getattr(verifier, "verify_answer", None)
    if not callable(retrieve):
        raise TypeError("retriever must provide retrieve(query, top_k=...)")
    if not callable(verify_answer):
        raise TypeError("verifier must provide verify_answer(...)")

    retrieved = retrieve(claim.strip(), top_k=retrieval_top_k)
    if not isinstance(retrieved, list):
        raise ValueError("Retriever must return a list of passages")

    passages: list[dict[str, Any]] = []
    for rank, item in enumerate(retrieved[:retrieval_top_k], start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Retrieved passage {rank} must be a mapping")
        document_id = item.get("document_id")
        text = item.get("text")
        score = item.get("retrieval_score")
        if not isinstance(document_id, str) or not document_id:
            raise ValueError(f"Retrieved passage {rank} has no document_id")
        if not isinstance(text, str):
            raise ValueError(f"Retrieved passage {rank} has invalid text")
        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not math.isfinite(score)
        ):
            raise ValueError(
                f"Retrieved passage {rank} has invalid retrieval_score"
            )
        if not text.strip():
            continue
        passages.append(
            {
                "rank": len(passages) + 1,
                "document_id": document_id,
                "text": text,
                "retrieval_score": float(score),
                "domain": item.get("domain"),
            }
        )

    if not passages:
        return {
            "prediction": "unverifiable",
            "evidence_conflict": False,
            "verification_reason": (
                "No usable passage was returned by the retriever."
            ),
            "verifier_scores": {
                "max_entailment_score": 0.0,
                "max_contradiction_score": 0.0,
                "max_neutral_score": 1.0,
                "nli_evidence_scores": [],
                "semantic_evidence_scores": [],
                "baseline_result": None,
            },
            "retrieved_passages": [],
        }

    # Whitelist the verifier's inputs. Rank, scores, provenance, and gold
    # evaluation fields remain outside the verifier context.
    verifier_contexts = [
        {"document_id": passage["document_id"], "text": passage["text"]}
        for passage in passages[:verifier_top_k]
    ]
    results = verify_answer(
        claim.strip(),
        verifier_contexts,
        claims=[claim.strip()],
    )
    if not isinstance(results, list) or len(results) != 1:
        raise ValueError("Verifier must return exactly one claim result")

    result = results[0]
    if not isinstance(result, dict):
        raise ValueError("Verifier result must be a mapping")
    phase4_result = result.get("phase4_result", result)
    if not isinstance(phase4_result, dict):
        raise ValueError("Verifier Phase 4 result must be a mapping")
    prediction = result.get("final_verdict", phase4_result.get("verdict"))
    if prediction not in CLASSES:
        raise ValueError(f"Verifier returned an invalid verdict: {prediction!r}")
    evidence_conflict = phase4_result.get("evidence_conflict", False)
    if not isinstance(evidence_conflict, bool):
        raise ValueError("Verifier evidence_conflict must be boolean")
    if evidence_conflict and prediction != "unverifiable":
        raise ValueError(
            "Verifier conflict policy violation: conflict must yield unverifiable"
        )

    return {
        "prediction": prediction,
        "evidence_conflict": evidence_conflict,
        "verification_reason": phase4_result.get(
            "verification_reason", result.get("verification_reason", "")
        ),
        "verifier_scores": {
            "semantic_similarity": phase4_result.get("semantic_similarity"),
            "sentence_semantic_similarity": phase4_result.get(
                "sentence_semantic_similarity"
            ),
            "max_entailment_score": phase4_result.get(
                "max_entailment_score"
            ),
            "max_contradiction_score": phase4_result.get(
                "max_contradiction_score"
            ),
            "max_neutral_score": phase4_result.get("max_neutral_score"),
            "nli_evidence_scores": phase4_result.get(
                "nli_evidence_scores",
                phase4_result.get("all_evidence_scores", []),
            ),
            "semantic_evidence_scores": phase4_result.get(
                "sentence_semantic_evidence_scores",
                phase4_result.get("semantic_evidence_scores", []),
            ),
            "evidence_used": phase4_result.get("evidence_used", []),
            "baseline_result": result.get("baseline_result"),
        },
        "retrieved_passages": passages,
    }


def load_gold_evaluation_records(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    manifest_dir: str | Path = DEFAULT_MANIFEST_DIR,
    split: str = "paper_dev",
) -> list[GoldEvaluationRecord]:
    """Load labels and gold alternatives for post-prediction scoring only."""
    if split != "paper_dev":
        raise ValueError(
            "End-to-end scoring is restricted to paper_dev; "
            "paper_test is not available in this implementation."
        )
    dataset = load_fever_evaluation_dataset(data_dir, manifest_dir)
    records: list[GoldEvaluationRecord] = []
    for claim in dataset.claims:
        if claim.split != split:
            continue
        if claim.source_record_id is None:
            raise ValueError(
                f"Missing source_record_id in gold mapping: {claim.claim_id}"
            )
        records.append(
            GoldEvaluationRecord(
                claim_id=claim.claim_id,
                source_record_id=claim.source_record_id,
                split=claim.split,
                source_label=claim.label,
                alternatives=tuple(
                    alternative.document_ids
                    for alternative in claim.alternatives
                ),
            )
        )
    population = dataset.population
    records.extend(
        GoldEvaluationRecord(
            claim_id=record["example_id"],
            source_record_id=record["source_record_id"],
            split=record["split"],
            source_label=record["source_label"],
            alternatives=(),
        )
        for record in population.nei_records(split)
    )
    return sorted(records, key=lambda item: item.claim_id)


def score_predictions(
    runtime_predictions: list[dict[str, Any]],
    gold_records: list[GoldEvaluationRecord],
    provenance_by_document: dict[str, dict[str, Any]],
    *,
    verifier_top_k: int,
    population: Phase6Population | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Join predictions to gold data only after inference has completed."""
    predictions_by_id: dict[str, dict[str, Any]] = {}
    for row in runtime_predictions:
        claim_id = row.get("claim_id")
        if not isinstance(claim_id, str) or claim_id in predictions_by_id:
            raise ValueError(f"Missing or duplicate prediction claim_id: {claim_id!r}")
        if row.get("prediction") not in CLASSES:
            raise ValueError(f"Invalid prediction for {claim_id}")
        predictions_by_id[claim_id] = row

    gold_by_id = {record.claim_id: record for record in gold_records}
    if len(gold_by_id) != len(gold_records):
        raise ValueError("Duplicate gold scoring claim IDs")
    if any(record.split != "paper_dev" for record in gold_records):
        raise ValueError("Only paper_dev gold records may be scored")
    if set(predictions_by_id) != set(gold_by_id):
        raise ValueError(
            "Prediction and gold scoring populations differ. "
            f"Missing predictions: {sorted(set(gold_by_id) - set(predictions_by_id))[:10]}; "
            f"unexpected predictions: {sorted(set(predictions_by_id) - set(gold_by_id))[:10]}"
        )
    if verifier_top_k not in PROTOCOL_TOP_K_VALUES:
        raise ValueError(
            f"verifier_top_k must be one of {PROTOCOL_TOP_K_VALUES}"
        )

    rows: list[dict[str, Any]] = []
    retrieval_records: list[dict[str, Any]] = []
    y_true: list[str] = []
    y_pred: list[str] = []
    retrieval_miss_count = 0
    classification_error_count = 0
    hit_verifier_error_count = 0
    miss_verifier_error_count = 0
    unverifiable_count = 0
    for claim_id in sorted(gold_by_id):
        gold = gold_by_id[claim_id]
        prediction = predictions_by_id[claim_id]
        if prediction.get("split") != gold.split:
            raise ValueError(f"Prediction split mismatch for {claim_id}")
        if (
            not isinstance(gold.source_record_id, int)
            or isinstance(gold.source_record_id, bool)
            or claim_id != f"FEVER:{gold.source_record_id}"
        ):
            raise ValueError(f"Invalid source identity in gold scoring row {claim_id}")
        retrieved = prediction.get("retrieved_passages")
        if not isinstance(retrieved, list):
            raise ValueError(f"Invalid retrieved passages for {claim_id}")
        retrieved_ids = [
            item.get("document_id")
            for item in retrieved
            if isinstance(item, dict)
        ]
        if len(retrieved_ids) != len(retrieved):
            raise ValueError(f"Malformed retrieved passage for {claim_id}")

        retrieval_metrics: dict[str, Any]
        retrieval_hit: bool | None
        if gold.source_label == "NOT ENOUGH INFO":
            retrieval_metrics = {
                "retrieval_applicable": False,
                "gold_reference_hit@1": None,
                "gold_reference_hit@3": None,
                "gold_reference_hit@5": None,
                "evidence_set_coverage@1": None,
                "evidence_set_coverage@3": None,
                "evidence_set_coverage@5": None,
                "gold_reference_count": 0,
                "alternative_count": 0,
            }
            retrieval_hit = None
        else:
            retrieval_metrics = calculate_protocol_claim_metrics(
                retrieved_document_ids=retrieved_ids,
                alternatives=gold.alternatives,
                top_k_values=PROTOCOL_TOP_K_VALUES,
                label=gold.source_label,
            )
            retrieval_hit = bool(
                retrieval_metrics[
                    f"evidence_set_coverage@{verifier_top_k}"
                ]
            )
            retrieval_records.append(
                {
                    "claim_id": claim_id,
                    "retrieval_hit": retrieval_hit,
                    "metrics": retrieval_metrics,
                }
            )
            if not retrieval_hit:
                retrieval_miss_count += 1

        expected = LABEL_MAP[gold.source_label]
        actual = prediction["prediction"]
        correct = actual == expected
        if actual == "unverifiable":
            unverifiable_count += 1
        if not correct:
            classification_error_count += 1
            if retrieval_hit is True:
                hit_verifier_error_count += 1
            elif retrieval_hit is False:
                miss_verifier_error_count += 1

        provenance_passages = []
        for item in retrieved:
            document_id = item["document_id"]
            provenance = provenance_by_document.get(document_id)
            if provenance is None:
                raise ValueError(
                    f"Missing frozen corpus provenance for {document_id}"
                )
            provenance_passages.append(
                {
                    "rank": item["rank"],
                    "document_id": document_id,
                    "page_id": provenance["page_id"],
                    "page_title": provenance.get("page_title"),
                    "sentence_id": provenance["sentence_id"],
                    "source_archive_member": provenance.get(
                        "source_archive_member"
                    ),
                    "retrieval_score": item["retrieval_score"],
                    "text": item["text"],
                }
            )

        output = {
            "claim_id": claim_id,
            "source_record_id": gold.source_record_id,
            "split": gold.split,
            "claim": prediction["claim"],
            "gold_label": expected,
            "prediction": actual,
            "correct": correct,
            "retrieval_applicable": retrieval_hit is not None,
            "retrieval_hit_at_verifier_k": retrieval_hit,
            "retrieval_metrics": retrieval_metrics,
            "retrieved_evidence": provenance_passages,
            "evidence_conflict": prediction["evidence_conflict"],
            "verification_reason": prediction["verification_reason"],
            "verifier_scores": prediction["verifier_scores"],
        }
        rows.append(output)
        y_true.append(expected)
        y_pred.append(actual)

    if not rows:
        raise ValueError("Cannot score an empty end-to-end evaluation")
    retrieval_denominator = len(retrieval_records)
    retrieval_hit_count = sum(
        row["retrieval_hit"] for row in retrieval_records
    )
    per_class_report = classification_report(
        y_true,
        y_pred,
        labels=CLASSES,
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )
    supported_gold_classes = [
        per_class_report[label]["recall"]
        for label in CLASSES
        if per_class_report[label]["support"] > 0
    ]
    metric_payload = {
        "claim_count": len(rows),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true, y_pred, labels=CLASSES, average="macro", zero_division=0
        ),
        "macro_precision": precision_score(
            y_true, y_pred, labels=CLASSES, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y_true, y_pred, labels=CLASSES, average="macro", zero_division=0
        ),
        "balanced_accuracy": (
            sum(supported_gold_classes) / len(supported_gold_classes)
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=CLASSES
        ).tolist(),
        "confusion_matrix_labels": list(CLASSES),
        "classification_report": per_class_report,
        "prediction_distribution": {
            label: y_pred.count(label) for label in CLASSES
        },
    }
    retrieval_summary = {
        "retrieval_evaluable_claims": retrieval_denominator,
        "retrieval_hit_count": retrieval_hit_count,
        "retrieval_hit_rate_at_verifier_k": (
            retrieval_hit_count / retrieval_denominator
            if retrieval_denominator
            else 0.0
        ),
        "retrieval_miss_count_at_verifier_k": retrieval_miss_count,
        "verifier_top_k": verifier_top_k,
        "by_protocol_k": {},
    }
    for k in PROTOCOL_TOP_K_VALUES:
        retrieval_summary["by_protocol_k"][str(k)] = {
            "any_gold_reference_hit_rate": (
                sum(
                    row["metrics"][f"gold_reference_hit@{k}"]
                    for row in retrieval_records
                )
                / retrieval_denominator
                if retrieval_denominator
                else 0.0
            ),
            "complete_alternative_hit_rate": (
                sum(
                    row["metrics"][f"evidence_set_coverage@{k}"]
                    for row in retrieval_records
                )
                / retrieval_denominator
                if retrieval_denominator
                else 0.0
            ),
        }

    total = len(rows)
    verifiable_count = total - unverifiable_count
    population_summary: dict[str, Any] = {
        "total_claims": total,
        "primary_retrieval_claims": retrieval_denominator,
        "nei_verifier_claims": sum(
            record.source_label == "NOT ENOUGH INFO"
            for record in gold_records
        ),
    }
    if population is not None:
        population_summary.update(
            population.counts_for_split("paper_dev")
        )
    summary = {
        "experiment": "Phase 6.4.13 end-to-end FEVER retrieval + verification",
        "split": "paper_dev",
        "verifier_top_k": verifier_top_k,
        "population": population_summary,
        "retrieval": retrieval_summary,
        "verification": {
            "classification": metric_payload,
            "unverifiable_count": unverifiable_count,
            "unverifiable_rate": unverifiable_count / total,
            "verifiable_count": verifiable_count,
            "verification_coverage": verifiable_count / total,
            "classification_error_count": classification_error_count,
            "verifier_errors_after_retrieval_hit": hit_verifier_error_count,
            "incorrect_predictions_after_retrieval_miss": (
                miss_verifier_error_count
            ),
        },
        "joint": {
            "retrieval_misses": retrieval_miss_count,
            "verifier_errors_after_retrieval_hit": hit_verifier_error_count,
            "incorrect_predictions_after_retrieval_miss": (
                miss_verifier_error_count
            ),
            "classification_errors_total": classification_error_count,
        },
        "gold_evidence_used_for_retrieval": False,
        "gold_evidence_used_for_verifier": False,
        "gold_used_only_after_prediction_for_scoring": True,
    }
    return rows, summary


def write_evaluation_outputs(
    output_dir: str | Path,
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    *,
    checkpointed_run: bool = False,
) -> None:
    """Write new machine-readable outputs without replacing existing runs."""
    directory = Path(output_dir)
    if directory.exists():
        if not checkpointed_run:
            raise FileExistsError(
                "Refusing to overwrite end-to-end evaluation outputs: "
                f"{directory}"
            )
        checkpoint_directory = directory / CHECKPOINT_DIRECTORY_NAME
        if not checkpoint_directory.is_dir():
            raise FileExistsError(
                "Existing output directory is not a checkpointed run: "
                f"{directory}"
            )
        allowed_names = {
            CHECKPOINT_DIRECTORY_NAME,
            "per_claim_predictions.jsonl",
            "evaluation_summary.json",
        }
        temporary_prefixes = (
            ".per_claim_predictions.jsonl.",
            ".evaluation_summary.json.",
        )
        unexpected = [
            item.name
            for item in directory.iterdir()
            if item.name not in allowed_names
            and not (
                item.name.endswith(".tmp")
                and item.name.startswith(temporary_prefixes)
            )
        ]
        if unexpected:
            raise FileExistsError(
                "Refusing to write checkpointed outputs over unexpected "
                f"files: {unexpected}"
            )
    else:
        directory.mkdir(parents=True, exist_ok=False)

    predictions_text = "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
        for row in rows
    )
    summary_text = (
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    )
    _atomic_write_text(
        directory / "per_claim_predictions.jsonl",
        predictions_text,
    )
    _atomic_write_text(
        directory / "evaluation_summary.json",
        summary_text,
    )
