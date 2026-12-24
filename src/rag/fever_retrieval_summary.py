
"""Rebuild a combined FEVER retrieval experiment summary from saved outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .fever_retrieval_runner import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    load_evaluation_config,
)


def rebuild_experiment_summary(
    results_directory: str | Path,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """Validate and combine existing retriever results without rerunning models."""
    results_dir = Path(results_directory)
    config = load_evaluation_config(config_path)

    retrievers = ("tfidf", "embedding")
    splits = config["evaluation_splits"]
    previous_path = results_dir / "experiment_summary.json"

    previous = {}
    if previous_path.is_file():
        previous = json.loads(previous_path.read_text(encoding="utf-8"))

    experiments: dict[str, Any] = {}
    reference_claims: pd.DataFrame | None = None

    for retriever in retrievers:
        retriever_summary: dict[str, Any] = {
            "initialization_time_seconds": None,
            "splits": {},
        }

        previous_retriever = previous.get("experiments", {}).get(retriever)
        if previous_retriever:
            retriever_summary["initialization_time_seconds"] = (
                previous_retriever.get("initialization_time_seconds")
            )

        for split in splits:
            split_dir = results_dir / retriever / split
            csv_path = split_dir / "claim_results.csv"
            summary_path = split_dir / "summary.json"

            if not csv_path.is_file() or not summary_path.is_file():
                raise FileNotFoundError(
                    f"Missing saved results for {retriever}/{split}"
                )

            frame = pd.read_csv(csv_path)
            summary = json.loads(
                summary_path.read_text(encoding="utf-8")
            )

            required = {"claim_id", "split", "label", "mrr",
                        "retrieval_latency_seconds"}
            if not required.issubset(frame.columns):
                raise ValueError(
                    f"Unexpected CSV schema for {retriever}/{split}"
                )

            if frame.empty or frame["claim_id"].duplicated().any():
                raise ValueError(
                    f"Empty or duplicate claim results for {retriever}/{split}"
                )

            if set(frame["split"]) != {split}:
                raise ValueError(
                    f"Unexpected split values for {retriever}/{split}"
                )

            if summary.get("claim_count") != len(frame):
                raise ValueError(
                    f"Claim count mismatch for {retriever}/{split}"
                )

            if abs(
                summary["overall"]["macro_mrr"] - frame["mrr"].mean()
            ) > 1e-10:
                raise ValueError(
                    f"MRR mismatch for {retriever}/{split}"
                )

            if abs(
                summary["mean_retrieval_latency_seconds"]
                - frame["retrieval_latency_seconds"].mean()
            ) > 1e-8:
                raise ValueError(
                    f"Latency mismatch for {retriever}/{split}"
                )

            if reference_claims is None:
                reference_claims = frame[["claim_id", "label"]].copy()
            else:
                current = frame[["claim_id", "label"]].reset_index(drop=True)
                reference = reference_claims.reset_index(drop=True)

                if not current.equals(reference):
                    raise ValueError(
                        f"Claim IDs or labels differ for {retriever}/{split}"
                    )

            retriever_summary["splits"][split] = summary

        experiments[retriever] = retriever_summary

    corpus_dir = Path(config["corpus_directory"])
    if not corpus_dir.is_absolute():
        corpus_dir = PROJECT_ROOT / corpus_dir

    result = {
        "protocol": {
            "corpus_directory": str(corpus_dir),
            "evaluation_splits": splits,
            "top_k_values": config["top_k_values"],
            "gold_evidence_used_for_retrieval": False,
            "corpus_modified": False,
        },
        "experiments": experiments,
        "summary_reconstruction": {
            "source": "validated saved claim CSVs and per-retriever summaries",
            "initialization_time_note": (
                "Unavailable initialization times are null because "
                "the original measurements were overwritten."
            ),
        },
    }

    previous_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return result
