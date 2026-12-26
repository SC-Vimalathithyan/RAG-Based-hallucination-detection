
"""Generate protocol-compliant FEVER retrieval metrics from saved rankings."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from .fever_retrieval_evaluation import load_fever_evaluation_dataset
from .fever_retrieval_protocol_metrics import (
    PROTOCOL_TOP_K_VALUES,
    calculate_protocol_claim_metrics,
)
from .phase6_eligibility import (
    DEFAULT_MANIFEST_DIR,
    DEFAULT_VERSIONED_OUTPUT_DIR,
    Phase6Population,
    filter_saved_claim_rows,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_RESULTS_DIR = (
    PROJECT_ROOT / "results" / "phase6" / "4_6_clean_sentence_text"
)
DEFAULT_CORPUS_DIR = (
    PROJECT_ROOT / "results" / "phase6" / "4_5_clean_sentence_text"
)

DEFAULT_OUTPUT_DIR = DEFAULT_VERSIONED_OUTPUT_DIR / "saved_ranking_protocol"

RETRIEVERS = ("tfidf", "embedding")
EXPECTED_SPLIT = "paper_dev"


def _read_claim_results(path: Path) -> dict[str, dict[str, Any]]:
    """Read saved claim rankings and reject malformed or duplicate rows."""
    if not path.is_file():
        raise FileNotFoundError(f"Claim results not found: {path}")

    results: dict[str, dict[str, Any]] = {}

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)

        required = {
            "claim_id",
            "split",
            "label",
            "retrieved_document_ids",
        }

        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Missing CSV columns in {path}: {sorted(missing)}"
            )

        for row in reader:
            claim_id = row["claim_id"]

            if not claim_id or claim_id in results:
                raise ValueError(
                    f"Missing or duplicate claim ID in {path}: {claim_id!r}"
                )

            try:
                retrieved_ids = json.loads(
                    row["retrieved_document_ids"]
                )
            except (TypeError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"Invalid retrieved_document_ids for {claim_id}"
                ) from exc

            if (
                not isinstance(retrieved_ids, list)
                or any(not isinstance(item, str) for item in retrieved_ids)
            ):
                raise ValueError(
                    f"Retrieved document IDs must be a list of strings: "
                    f"{claim_id}"
                )

            row["retrieved_document_ids"] = retrieved_ids
            results[claim_id] = row

    return results


def _macro_summary(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Calculate macro-averaged protocol metrics."""
    if not rows:
        raise ValueError("Cannot summarize an empty result collection")

    summary: dict[str, Any] = {
        "claim_count": len(rows),
    }

    for k in PROTOCOL_TOP_K_VALUES:
        recall_values = [
            row[f"recall@{k}"] for row in rows
        ]
        coverage_values = [
            row[f"evidence_set_coverage@{k}"] for row in rows
        ]

        summary[f"macro_recall@{k}"] = mean(recall_values)
        summary[f"macro_evidence_set_coverage@{k}"] = mean(
            coverage_values
        )

    summary["mean_gold_reference_count"] = mean(
        row["gold_reference_count"] for row in rows
    )

    summary["mean_alternative_count"] = mean(
        row["alternative_count"] for row in rows
    )

    return summary


def _write_claim_results(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    """Write protocol claim metrics without changing original results."""
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "claim_id",
        "split",
        "label",
        "gold_reference_count",
        "alternative_count",
        "retrieved_gold_reference_count",
        "retrieved_unique_documents",
        *[
            f"recall@{k}"
            for k in PROTOCOL_TOP_K_VALUES
        ],
        *[
            f"evidence_set_coverage@{k}"
            for k in PROTOCOL_TOP_K_VALUES
        ],
        "retrieved_document_ids",
    ]

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            output = dict(row)
            output["retrieved_document_ids"] = json.dumps(
                output["retrieved_document_ids"],
                ensure_ascii=False,
            )
            writer.writerow(output)


def _process_retriever(
    retriever_name: str,
    dataset_claims: dict[str, Any],
    population: Phase6Population,
    mapping_population_report: dict[str, int],
    results_directory: Path,
    output_directory: Path,
) -> dict[str, Any]:
    """Recalculate protocol metrics from one saved retriever ranking."""
    input_path = (
        results_directory
        / retriever_name
        / EXPECTED_SPLIT
        / "claim_results.csv"
    )

    expected_ids = set(dataset_claims)
    saved_results, ranking_population = filter_saved_claim_rows(
        _read_claim_results(input_path),
        expected_ids,
        population,
        EXPECTED_SPLIT,
    )

    protocol_rows: list[dict[str, Any]] = []

    for claim_id, claim in dataset_claims.items():
        saved = saved_results[claim_id]

        if saved["split"] != EXPECTED_SPLIT:
            raise ValueError(
                f"Unexpected split for claim {claim_id}: {saved['split']}"
            )

        if saved["label"] != claim.label:
            raise ValueError(
                f"Label mismatch for claim {claim_id}: "
                f"CSV={saved['label']}, dataset={claim.label}"
            )

        alternatives = [
            alternative.document_ids
            for alternative in claim.alternatives
        ]

        metrics = calculate_protocol_claim_metrics(
            retrieved_document_ids=saved["retrieved_document_ids"],
            alternatives=alternatives,
            top_k_values=PROTOCOL_TOP_K_VALUES,
            label=claim.label,
        )

        row: dict[str, Any] = {
            "claim_id": claim_id,
            "split": claim.split,
            "label": claim.label,
            "gold_reference_count": metrics["gold_reference_count"],
            "alternative_count": metrics["alternative_count"],
            "retrieved_gold_reference_count": (
                metrics["retrieved_gold_reference_count"]
            ),
            "retrieved_unique_documents": (
                metrics["retrieved_unique_documents"]
            ),
        }

        for k in PROTOCOL_TOP_K_VALUES:
            row[f"recall@{k}"] = metrics[f"gold_reference_hit@{k}"]
            row[f"evidence_set_coverage@{k}"] = (
                metrics[f"evidence_set_coverage@{k}"]
            )

        row["retrieved_document_ids"] = saved["retrieved_document_ids"]
        protocol_rows.append(row)

    output_directory.mkdir(parents=True, exist_ok=True)

    _write_claim_results(
        output_directory / f"{retriever_name}_claim_results.csv",
        protocol_rows,
    )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in protocol_rows:
        grouped[row["label"]].append(row)

    summary = {
        "retriever": retriever_name,
        "split": EXPECTED_SPLIT,
        "claim_count": len(protocol_rows),
        "population": population.counts_for_split(EXPECTED_SPLIT),
        "mapping_application": mapping_population_report,
        "saved_ranking_population": ranking_population,
        "top_k_values": list(PROTOCOL_TOP_K_VALUES),
        "metric_definitions": {
            "recall": (
                "Claim-level success when at least one gold reference "
                "from any valid alternative evidence set is retrieved."
            ),
            "evidence_set_coverage": (
                "Claim-level success when all references from at least "
                "one complete alternative evidence set are retrieved."
            ),
        },
        "overall": _macro_summary(protocol_rows),
        "by_label": {
            label: _macro_summary(label_rows)
            for label, label_rows in sorted(grouped.items())
        },
        "source_claim_results": str(input_path),
        "gold_evidence_source": (
            "Frozen FEVER evidence mapping loaded through the dataset loader."
        ),
        "retriever_rerun": False,
    }

    summary_path = output_directory / f"{retriever_name}_summary.json"

    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    return summary


def run_protocol_retrieval_analysis(
    results_directory: str | Path = DEFAULT_RESULTS_DIR,
    output_directory: str | Path = DEFAULT_OUTPUT_DIR,
    retriever_names: tuple[str, ...] = RETRIEVERS,
    corpus_directory: str | Path = DEFAULT_CORPUS_DIR,
    manifest_directory: str | Path = DEFAULT_MANIFEST_DIR,
) -> dict[str, Any]:
    """Generate separate protocol metrics from saved retrieval rankings."""
    results_path = Path(results_directory)
    output_path = Path(output_directory)

    if not retriever_names or not set(retriever_names) <= set(RETRIEVERS):
        raise ValueError("Invalid retriever selection")

    if output_path.exists():
        raise FileExistsError(
            "Refusing to overwrite saved-ranking protocol outputs: "
            f"{output_path}"
        )

    dataset = load_fever_evaluation_dataset(
        corpus_directory,
        manifest_directory,
    )

    dev_claims = {
        claim.claim_id: claim
        for claim in dataset.claims
        if claim.split == EXPECTED_SPLIT
    }

    if not dev_claims:
        raise ValueError("No paper_dev claims found in the frozen dataset")

    if len(dev_claims) != sum(
        claim.split == EXPECTED_SPLIT for claim in dataset.claims
    ):
        raise ValueError("Duplicate paper_dev claim IDs in the dataset")

    experiment_summary: dict[str, Any] = {
        "protocol": {
            "split": EXPECTED_SPLIT,
            "top_k_values": list(PROTOCOL_TOP_K_VALUES),
            "claim_count": len(dev_claims),
            "population": dataset.population.counts_for_split(
                EXPECTED_SPLIT
            ),
            "mapping_application": dataset.mapping_population_report[
                EXPECTED_SPLIT
            ],
            "source_results_directory": str(results_path),
            "output_directory": str(output_path),
            "eligibility_manifest_directory": str(manifest_directory),
            "original_results_modified": False,
            "corpus_modified": False,
            "retrievers_rerun": False,
        },
        "experiments": {},
    }

    for retriever_name in retriever_names:
        experiment_summary["experiments"][retriever_name] = (
            _process_retriever(
                retriever_name,
                dev_claims,
                dataset.population,
                dataset.mapping_population_report[EXPECTED_SPLIT],
                results_path,
                output_path,
            )
        )

    output_path.mkdir(parents=True, exist_ok=True)

    with (
        output_path / "protocol_experiment_summary.json"
    ).open("w", encoding="utf-8") as handle:
        json.dump(
            experiment_summary,
            handle,
            indent=2,
            ensure_ascii=False,
        )

    return experiment_summary


if __name__ == "__main__":
    result = run_protocol_retrieval_analysis()

    print(
        json.dumps(
            result["protocol"],
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"Protocol results saved to: {DEFAULT_OUTPUT_DIR}")
