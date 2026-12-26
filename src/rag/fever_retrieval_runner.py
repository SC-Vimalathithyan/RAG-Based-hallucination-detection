
"""Run reproducible FEVER evidence retrieval experiments."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

from .embedding_retriever import EmbeddingRetriever
from .fever_retrieval_evaluation import (
    DEFAULT_DATA_DIR,
    FeverEvaluationDataset,
    load_fever_evaluation_dataset,
)
from .fever_retrieval_metrics import (
    aggregate_by_label,
    aggregate_claim_metrics,
    calculate_claim_metrics,
    calculate_mean_latency,
)
from .phase6_eligibility import (
    DEFAULT_MANIFEST_DIR,
    DEFAULT_VERSIONED_OUTPUT_DIR,
)
from .retriever import TfidfRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "phase6_retrieval_config.json"
DEFAULT_OUTPUT_DIR = DEFAULT_VERSIONED_OUTPUT_DIR / "retrieval_evaluation"


def load_evaluation_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """Load and validate the Phase 6 retrieval configuration."""
    path = Path(config_path)

    if not path.is_file():
        raise FileNotFoundError(f"Configuration not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    required = {
        "corpus_directory",
        "output_directory",
        "evaluation_splits",
        "retrievers",
        "top_k_values",
        "embedding",
    }

    missing = required - set(config)
    if missing:
        raise ValueError(
            "Configuration is missing fields: " + ", ".join(sorted(missing))
        )

    allowed_retrievers = {"tfidf", "embedding"}
    if not config["retrievers"] or not set(config["retrievers"]) <= allowed_retrievers:
        raise ValueError("Invalid retriever configuration")

    allowed_splits = {"paper_dev", "paper_test"}
    if (
        not config["evaluation_splits"]
        or not set(config["evaluation_splits"]) <= allowed_splits
    ):
        raise ValueError("Invalid evaluation split configuration")

    top_k_values = config["top_k_values"]
    if (
        not top_k_values
        or any(
            not isinstance(k, int) or isinstance(k, bool) or k < 1
            for k in top_k_values
        )
    ):
        raise ValueError("top_k_values must contain positive integers")

    return config


def _create_retriever(
    retriever_name: str,
    corpus_path: Path,
    config: dict[str, Any],
):
    """Initialize one configured retriever."""
    maximum_k = max(config["top_k_values"])

    if retriever_name == "tfidf":
        return TfidfRetriever(
            knowledge_base_path=corpus_path,
            top_k=maximum_k,
        )

    if retriever_name == "embedding":
        embedding_config = config["embedding"]

        model_cache_directory = embedding_config.get("model_cache_directory")
        if model_cache_directory:
            model_cache_directory = PROJECT_ROOT / model_cache_directory

        embedding_cache_directory = (
            embedding_config.get("embedding_cache_directory")
        )
        if embedding_cache_directory:
            embedding_cache_directory = (
                PROJECT_ROOT / embedding_cache_directory
            )

        return EmbeddingRetriever(
            knowledge_base_path=corpus_path,
            top_k=maximum_k,
            model_name=embedding_config["model_name"],
            device=embedding_config["device"],
            model_cache_directory=model_cache_directory,
            minimum_relevance=embedding_config["minimum_relevance"],
            embedding_cache_directory=embedding_cache_directory,
            batch_size=embedding_config.get("batch_size", 32),
        )

    raise ValueError(f"Unsupported retriever: {retriever_name}")


def _evaluate_claims(
    retriever: Any,
    claims: list,
    top_k_values: list[int],
) -> tuple[list[dict[str, Any]], list[float]]:
    """Evaluate claims using the maximum requested retrieval depth."""
    maximum_k = max(top_k_values)
    claim_results: list[dict[str, Any]] = []
    latencies: list[float] = []

    for claim in claims:
        started = time.perf_counter()
        retrieved = retriever.retrieve(claim.claim, top_k=maximum_k)
        elapsed = time.perf_counter() - started

        latencies.append(elapsed)

        retrieved_ids = [
            item["document_id"] for item in retrieved
        ]

        alternatives = [
            alternative.document_ids
            for alternative in claim.alternatives
        ]

        metrics = calculate_claim_metrics(
            retrieved_document_ids=retrieved_ids,
            alternatives=alternatives,
            top_k_values=top_k_values,
        )

        claim_results.append(
            {
                "claim_id": claim.claim_id,
                "split": claim.split,
                "label": claim.label,
                "metrics": metrics,
                "retrieved_document_ids": retrieved_ids,
                "retrieval_latency_seconds": elapsed,
            }
        )

    return claim_results, latencies


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def _write_claim_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        raise ValueError("Cannot write an empty claim result")

    metric_names = list(rows[0]["metrics"])
    fieldnames = [
        "claim_id",
        "split",
        "label",
        *metric_names,
        "retrieval_latency_seconds",
        "retrieved_document_ids",
    ]

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            output = {
                "claim_id": row["claim_id"],
                "split": row["split"],
                "label": row["label"],
                **row["metrics"],
                "retrieval_latency_seconds": row["retrieval_latency_seconds"],
                "retrieved_document_ids": json.dumps(
                    row["retrieved_document_ids"]
                ),
            }
            writer.writerow(output)


def _summarize_results(
    rows: list[dict[str, Any]],
    latencies: list[float],
) -> dict[str, Any]:
    """Build overall and label-specific macro metrics."""
    metrics = [row["metrics"] for row in rows]

    return {
        "claim_count": len(rows),
        "overall": aggregate_claim_metrics(metrics),
        "by_label": aggregate_by_label(rows),
        "mean_retrieval_latency_seconds": calculate_mean_latency(latencies),
        "total_query_time_seconds": sum(latencies),
    }


def run_retrieval_evaluation(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    retriever_names: list[str] | None = None,
    splits: list[str] | None = None,
    allow_test_split: bool = False,
    manifest_dir: str | Path = DEFAULT_MANIFEST_DIR,
) -> dict[str, Any]:
    """Run configured retrieval experiments and save results."""
    config = load_evaluation_config(config_path)

    source_dir = Path(data_dir) if data_dir is not None else (
        PROJECT_ROOT / config["corpus_directory"]
    )
    destination = Path(output_dir) if output_dir is not None else (
        DEFAULT_OUTPUT_DIR
    )

    selected_retrievers = retriever_names or config["retrievers"]
    selected_splits = splits or config["evaluation_splits"]

    if not selected_retrievers or not set(selected_retrievers) <= {
        "tfidf",
        "embedding",
    }:
        raise ValueError("Invalid retriever selection")

    if not selected_splits or not set(selected_splits) <= {
        "paper_dev",
        "paper_test",
    }:
        raise ValueError("Invalid split selection")
    
    if "paper_test" in selected_splits and not allow_test_split:
        raise ValueError(
            "paper_test is reserved for final evaluation. "
            "Set allow_test_split=True only after the evaluation protocol "
            "has been finalized."
        )

    if destination.exists():
        raise FileExistsError(
            "Refusing to overwrite retrieval evaluation outputs: "
            f"{destination}"
        )

    dataset: FeverEvaluationDataset = load_fever_evaluation_dataset(
        source_dir,
        manifest_dir,
    )

    corpus_path = source_dir / "fever_retrieval_corpus.csv"
    top_k_values = config["top_k_values"]

    experiment_summary: dict[str, Any] = {
        "protocol": {
            "corpus_directory": str(source_dir),
            "output_directory": str(destination),
            "evaluation_splits": selected_splits,
            "top_k_values": top_k_values,
            "eligibility_manifest_directory": str(manifest_dir),
            "gold_evidence_used_for_retrieval": False,
            "corpus_modified": False,
        },
        "population": {
            split: {
                **dataset.population.counts_for_split(split),
                "mapping_application": (
                    dataset.mapping_population_report[split]
                ),
            }
            for split in selected_splits
        },
        "experiments": {},
    }

    for retriever_name in selected_retrievers:
        initialization_started = time.perf_counter()

        retriever = _create_retriever(
            retriever_name,
            corpus_path,
            config,
        )

        initialization_time = time.perf_counter() - initialization_started

        retriever_summary: dict[str, Any] = {
            "initialization_time_seconds": initialization_time,
            "splits": {},
        }

        for split in selected_splits:
            split_claims = [
                claim
                for claim in dataset.claims
                if claim.split == split
            ]

            if not split_claims:
                raise ValueError(f"No claims found for split {split}")

            claim_results, latencies = _evaluate_claims(
                retriever,
                split_claims,
                top_k_values,
            )

            summary = _summarize_results(
                claim_results,
                latencies,
            )
            summary["population"] = {
                **dataset.population.counts_for_split(split),
                "mapping_application": (
                    dataset.mapping_population_report[split]
                ),
            }
            summary["evaluation_population"] = (
                "primary evidence-eligible claims after approved duplicate "
                "exclusions; NEI and incomplete-evidence records are not in "
                "the retrieval denominator"
            )

            split_dir = destination / retriever_name / split

            _write_claim_csv(
                split_dir / "claim_results.csv",
                claim_results,
            )

            _write_json(
                split_dir / "summary.json",
                summary,
            )

            retriever_summary["splits"][split] = summary

        experiment_summary["experiments"][retriever_name] = (
            retriever_summary
        )

    _write_json(
        destination / "experiment_summary.json",
        experiment_summary,
    )

    return experiment_summary
