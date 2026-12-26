"""Run paper_dev FEVER retrieval followed by the existing CombinedVerifier."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.phase6.run_fever_verifier_evaluation import (  # noqa: E402
    BASELINE_MODEL,
    CONFIG_FILE,
    create_verifiers,
)
from src.rag.combined_verifier import CombinedVerifier  # noqa: E402
from src.rag.fever_rag_evaluation import (  # noqa: E402
    CHECKPOINT_SCHEMA_VERSION,
    DEFAULT_OUTPUT_DIR,
    GoldEvaluationRecord,
    RuntimeClaim,
    checkpoint_path_for_output,
    load_corpus_provenance,
    load_gold_evaluation_records,
    load_runtime_claims,
    mark_prediction_checkpoint_complete,
    retrieve_and_verify,
    run_checkpointed_predictions,
    score_predictions,
    validate_checkpoint_output_directory,
    write_evaluation_outputs,
)
from src.rag.fever_retrieval_runner import (  # noqa: E402
    DEFAULT_CONFIG_PATH as RETRIEVAL_CONFIG_PATH,
    _create_retriever,
    load_evaluation_config,
)
from src.rag.phase6_eligibility import (  # noqa: E402
    DEFAULT_MANIFEST_DIR,
    load_phase6_population,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_gold_mapping_path(corpus_dir: str | Path) -> Path:
    """Resolve the scoring mapping from the selected frozen corpus directory."""
    path = Path(corpus_dir).resolve() / "fever_gold_evidence_mapping.jsonl"
    if not path.is_file():
        raise FileNotFoundError(
            f"Gold evidence mapping required for scoring was not found: {path}"
        )
    return path


def _load_gold_records_and_hash(
    mapping_path: str | Path,
    manifest_dir: str | Path,
    split: str,
) -> tuple[list[GoldEvaluationRecord], str]:
    """Load scoring data and hash the exact mapping file selected for it."""
    resolved_mapping = Path(mapping_path).resolve()
    expected_mapping = _resolve_gold_mapping_path(resolved_mapping.parent)
    if resolved_mapping != expected_mapping:
        raise ValueError(
            "Gold mapping must be "
            f"{expected_mapping.name} in the selected frozen corpus directory"
        )

    gold_records = load_gold_evaluation_records(
        data_dir=resolved_mapping.parent,
        manifest_dir=manifest_dir,
        split=split,
    )
    return gold_records, _sha256(resolved_mapping)


def _resolve_cached_model_identity(
    model_id: str,
    cache_directory: Path | None,
) -> dict[str, str]:
    """Resolve a model's immutable revision from cache without network access."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError as exc:
        raise ImportError(
            "Checkpointed embedding runs require huggingface_hub to resolve "
            "cached model revisions without downloading models."
        ) from exc

    cached_config = try_to_load_from_cache(
        model_id,
        "config.json",
        cache_dir=str(cache_directory) if cache_directory is not None else None,
    )
    if not isinstance(cached_config, str) or not Path(cached_config).is_file():
        raise FileNotFoundError(
            f"No cached Hugging Face config found for {model_id!r}; "
            "model identity cannot be pinned without downloading."
        )
    snapshot_directory = Path(cached_config).parent
    if snapshot_directory.parent.name != "snapshots":
        raise ValueError(
            f"Cached model config for {model_id!r} is not in an immutable "
            "Hugging Face snapshot"
        )
    revision = snapshot_directory.name
    if not revision:
        raise ValueError(f"Cached model revision is empty for {model_id!r}")
    return {"model_id": model_id, "revision": revision}


def _configured_cache_directory(
    configured_path: str | None,
    *,
    project_relative: bool,
) -> Path | None:
    if not configured_path:
        return None
    path = Path(configured_path)
    if not path.is_absolute():
        base = PROJECT_ROOT if project_relative else Path.cwd()
        path = base / path
    return path.resolve()


def _checkpoint_metadata(
    *,
    runtime_claims: list[RuntimeClaim],
    corpus_path: Path,
    provenance_path: Path,
    gold_mapping_path: Path,
    retrieval_config: dict[str, Any],
    retrieval_config_path: str | Path,
    phase4_config: dict[str, Any],
    phase4_config_path: str | Path,
    manifest_dir: str | Path,
    verifier_top_k: int,
) -> dict[str, Any]:
    runtime_population = [
        {
            "claim_id": claim.claim_id,
            "claim": claim.claim,
            "split": claim.split,
        }
        for claim in runtime_claims
    ]
    population_bytes = json.dumps(
        runtime_population,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    manifest_hashes = {
        filename: _sha256(Path(manifest_dir) / filename)
        for filename in (
            "primary_verifier_eligible.json",
            "nei_verifier_only_eligible.json",
            "incomplete_evidence_exclusions.json",
            "duplicate_claim_exclusions.json",
        )
    }
    retrieval_model_id = retrieval_config["embedding"]["model_name"]
    phase4_embedding_id = phase4_config.get(
        "embedding_model_name",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    phase4_nli_id = phase4_config.get(
        "nli_model_name",
        "cross-encoder/nli-deberta-v3-small",
    )
    retrieval_cache = _configured_cache_directory(
        retrieval_config["embedding"].get("model_cache_directory"),
        project_relative=True,
    )
    verifier_cache = _configured_cache_directory(
        phase4_config.get("model_cache_directory"),
        project_relative=False,
    )
    return {
        "split": "paper_dev",
        "retriever": "embedding",
        "retrieval_top_k": 5,
        "verifier_top_k": verifier_top_k,
        "claim_count": len(runtime_claims),
        "ordered_claim_ids": [
            claim.claim_id for claim in runtime_claims
        ],
        "runtime_population_sha256": hashlib.sha256(
            population_bytes
        ).hexdigest(),
        "corpus_sha256": _sha256(corpus_path),
        "provenance_sha256": _sha256(provenance_path),
        "gold_mapping_path": str(gold_mapping_path),
        "gold_mapping_sha256": _sha256(gold_mapping_path),
        "retrieval_config_path": str(retrieval_config_path),
        "retrieval_config_sha256": _sha256(Path(retrieval_config_path)),
        "phase4_config_path": str(phase4_config_path),
        "phase4_config_sha256": _sha256(Path(phase4_config_path)),
        "manifest_directory": str(manifest_dir),
        "manifest_sha256": manifest_hashes,
        "model_identifiers": {
            "retrieval_embedding": _resolve_cached_model_identity(
                retrieval_model_id,
                retrieval_cache,
            ),
            "verifier_embedding": _resolve_cached_model_identity(
                phase4_embedding_id,
                verifier_cache,
            ),
            "verifier_nli": _resolve_cached_model_identity(
                phase4_nli_id,
                verifier_cache,
            ),
            "baseline_model": str(BASELINE_MODEL),
            "baseline_model_sha256": _sha256(BASELINE_MODEL),
        },
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
    }


def run_evaluation(
    *,
    retriever_name: str,
    verifier_top_k: int,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    data_dir: str | Path | None = None,
    manifest_dir: str | Path = DEFAULT_MANIFEST_DIR,
    retrieval_config_path: str | Path = RETRIEVAL_CONFIG_PATH,
    phase4_config_path: str | Path = CONFIG_FILE,
    resume: bool = False,
    checkpoint_interval: int = 100,
) -> dict[str, Any]:
    """Run paper_dev only; scoring records are loaded after all predictions."""
    destination = Path(output_dir)
    allowed_output_root = DEFAULT_OUTPUT_DIR.resolve()
    resolved_destination = destination.resolve()
    if (
        resolved_destination != allowed_output_root
        and allowed_output_root not in resolved_destination.parents
    ):
        raise ValueError(
            "End-to-end outputs must be written under "
            f"{allowed_output_root}"
        )
    if retriever_name not in {"tfidf", "embedding"}:
        raise ValueError(f"Unsupported retriever: {retriever_name}")
    if verifier_top_k not in {1, 3, 5}:
        raise ValueError("verifier_top_k must be one of 1, 3, or 5")
    if (
        not isinstance(checkpoint_interval, int)
        or isinstance(checkpoint_interval, bool)
        or checkpoint_interval < 1
    ):
        raise ValueError("checkpoint_interval must be a positive integer")
    checkpointed_run = retriever_name == "embedding"
    if resume and not checkpointed_run:
        raise ValueError("--resume is supported only for embedding runs")
    if resume:
        validate_checkpoint_output_directory(destination)
    elif destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite end-to-end evaluation outputs: {destination}"
        )

    retrieval_config = load_evaluation_config(retrieval_config_path)
    corpus_dir = (
        Path(data_dir)
        if data_dir is not None
        else PROJECT_ROOT / retrieval_config["corpus_directory"]
    )
    corpus_path = corpus_dir / "fever_retrieval_corpus.csv"
    provenance_path = corpus_dir / "fever_retrieval_provenance.jsonl"
    gold_mapping_path = _resolve_gold_mapping_path(corpus_dir)
    runtime_claims = load_runtime_claims("paper_dev", manifest_dir)
    provenance = load_corpus_provenance(corpus_dir)
    phase4_config = json.loads(
        Path(phase4_config_path).read_text(encoding="utf-8")
    )
    checkpoint_metadata: dict[str, Any] | None = None
    if checkpointed_run:
        checkpoint_metadata = _checkpoint_metadata(
            runtime_claims=runtime_claims,
            corpus_path=corpus_path,
            provenance_path=provenance_path,
            gold_mapping_path=gold_mapping_path,
            retrieval_config=retrieval_config,
            retrieval_config_path=retrieval_config_path,
            phase4_config=phase4_config,
            phase4_config_path=phase4_config_path,
            manifest_dir=manifest_dir,
            verifier_top_k=verifier_top_k,
        )

    retriever = None
    verifier = None

    def predict_claim(runtime_claim: RuntimeClaim) -> dict[str, Any]:
        nonlocal retriever, verifier
        if retriever is None:
            retriever = _create_retriever(
                retriever_name,
                corpus_path,
                retrieval_config,
            )
        if verifier is None:
            baseline, phase4 = create_verifiers(phase4_config)
            verifier = CombinedVerifier(baseline, phase4)
        return retrieve_and_verify(
            runtime_claim.claim,
            retriever,
            verifier,
            retrieval_top_k=5,
            verifier_top_k=verifier_top_k,
        )

    if checkpointed_run:
        if checkpoint_metadata is None:
            raise RuntimeError("Embedding checkpoint metadata was not prepared")
        checkpoint_path = checkpoint_path_for_output(destination)

        def report_progress(completed: int, total: int) -> None:
            print(f"Processed {completed}/{total}")

        predictions = run_checkpointed_predictions(
            runtime_claims,
            predict_claim,
            checkpoint_path=checkpoint_path,
            metadata=checkpoint_metadata,
            checkpoint_interval=checkpoint_interval,
            resume=resume,
            on_progress=report_progress,
        )
    else:
        retriever = _create_retriever(
            retriever_name,
            corpus_path,
            retrieval_config,
        )
        baseline, phase4 = create_verifiers(phase4_config)
        verifier = CombinedVerifier(baseline, phase4)
        predictions = []
        for index, runtime_claim in enumerate(runtime_claims, start=1):
            prediction = predict_claim(runtime_claim)
            predictions.append(
                {
                    "claim_id": runtime_claim.claim_id,
                    "claim": runtime_claim.claim,
                    "split": runtime_claim.split,
                    **prediction,
                }
            )
            if index % 100 == 0 or index == len(runtime_claims):
                print(f"Processed {index}/{len(runtime_claims)}")

    # Gold labels and alternatives are first opened after inference is complete.
    gold_records, gold_mapping_sha256 = _load_gold_records_and_hash(
        gold_mapping_path,
        manifest_dir,
        "paper_dev",
    )
    if (
        checkpoint_metadata is not None
        and gold_mapping_sha256 != checkpoint_metadata["gold_mapping_sha256"]
    ):
        raise ValueError(
            "Gold mapping changed after checkpoint validation/inference"
        )
    population = load_phase6_population(manifest_dir)
    rows, summary = score_predictions(
        predictions,
        gold_records,
        provenance,
        verifier_top_k=verifier_top_k,
        population=population,
    )
    summary["configuration"] = {
        "retriever": retriever_name,
        "retrieval_top_k": 5,
        "verifier_top_k": verifier_top_k,
        "retrieval_config_path": str(retrieval_config_path),
        "retrieval_config_sha256": _sha256(Path(retrieval_config_path)),
        "retrieval_configuration": retrieval_config,
        "phase4_config_path": str(phase4_config_path),
        "phase4_config_sha256": _sha256(Path(phase4_config_path)),
        "phase4_configuration": phase4_config,
        "dataset_directory": str(corpus_dir),
        "corpus_sha256": _sha256(corpus_path),
        "provenance_sha256": _sha256(
            corpus_dir / "fever_retrieval_provenance.jsonl"
        ),
        "gold_mapping_path": str(gold_mapping_path),
        "gold_mapping_sha256": gold_mapping_sha256,
        "manifest_directory": str(manifest_dir),
        "manifest_sha256": {
            filename: _sha256(Path(manifest_dir) / filename)
            for filename in (
                "primary_verifier_eligible.json",
                "nei_verifier_only_eligible.json",
                "incomplete_evidence_exclusions.json",
                "duplicate_claim_exclusions.json",
            )
        },
        "split": "paper_dev",
        "paper_test_used": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_evaluation_outputs(
        destination,
        rows,
        summary,
        checkpointed_run=checkpointed_run,
    )
    if checkpoint_metadata is not None:
        mark_prediction_checkpoint_complete(
            checkpoint_path,
            checkpoint_metadata,
            runtime_claims,
            predictions,
            output_dir=destination,
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--retriever",
        choices=("tfidf", "embedding"),
        default="tfidf",
    )
    parser.add_argument(
        "--verifier-top-k",
        choices=(1, 3, 5),
        type=int,
        default=5,
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a validated incomplete embedding checkpoint",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=100,
        help="Checkpoint embedding predictions after this many claims",
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=DEFAULT_MANIFEST_DIR,
    )
    args = parser.parse_args()
    summary = run_evaluation(
        retriever_name=args.retriever,
        verifier_top_k=args.verifier_top_k,
        output_dir=args.output_dir,
        data_dir=args.data_dir,
        manifest_dir=args.manifest_dir,
        resume=args.resume,
        checkpoint_interval=args.checkpoint_interval,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
