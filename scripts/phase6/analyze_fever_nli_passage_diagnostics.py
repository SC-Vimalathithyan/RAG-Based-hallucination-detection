
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.embedding_retriever import EmbeddingRetriever
from src.rag.nli_verifier import NLIVerifier
from src.rag.phase4_verifier import Phase4Verifier
from src.rag.semantic_verifier import SemanticVerifier


RESULT_DIR = (
    PROJECT_ROOT / "results" / "phase6"
)

PREDICTIONS_FILE = (
    RESULT_DIR / "4_7_sentence_splitter_fixed"
    / "alternative_set_predictions.jsonl"
)

INPUT_FILE = (
    RESULT_DIR / "4_4_clean_sentence_text"
    / "primary_verifier_inputs.jsonl"
)

CONFIG_FILE = PROJECT_ROOT / "configs" / "phase4_config.json"

OUTPUT_DIR = RESULT_DIR / "4_9_nli_passage_diagnostics"

EXPECTED_SELECTED = 2490
SEMANTIC_THRESHOLD = 0.35
TOLERANCE = 1e-5


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, data: Any):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def write_jsonl(path: Path, records):
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    for path in (PREDICTIONS_FILE, INPUT_FILE, CONFIG_FILE):
        if not path.is_file():
            raise FileNotFoundError(path)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite: {OUTPUT_DIR}"
        )

    print("Loading saved Phase 6.4.7 predictions...")

    selected = {}

    for row in read_jsonl(PREDICTIONS_FILE):
        if (
            row.get("input_type") == "primary_verifier"
            and row.get("phase4_prediction") == "unverifiable"
            and float(row.get("phase4_semantic_similarity", 0))
            >= SEMANTIC_THRESHOLD
        ):
            key = (
                row["claim_id"],
                int(row["evidence_set_index"]),
            )

            if key in selected:
                raise ValueError(f"Duplicate prediction key: {key}")

            selected[key] = row

    print("Selected cases:", len(selected))

    if len(selected) != EXPECTED_SELECTED:
        raise ValueError(
            f"Expected {EXPECTED_SELECTED}, got {len(selected)}"
        )

    print("Loading original evidence inputs...")

    matched = {}

    for record in read_jsonl(INPUT_FILE):
        if record.get("split") != "paper_dev":
            continue

        key = (
            record["claim_id"],
            int(record["evidence_set_index"]),
        )

        if key in selected:
            if key in matched:
                raise ValueError(f"Duplicate input key: {key}")
            matched[key] = record

    missing = set(selected) - set(matched)

    if missing:
        raise ValueError(
            f"Missing original inputs: {list(missing)[:10]}"
        )

    print("Matched original evidence inputs:", len(matched))

    with CONFIG_FILE.open(encoding="utf-8") as f:
        config = json.load(f)

    print("\nLoading embedding model...")
    embedding_model = EmbeddingRetriever.load_model(
        config["embedding_model_name"],
        config["device"],
        config.get("model_cache_directory"),
    )

    semantic = SemanticVerifier(
        embedding_model,
        similarity_threshold=config["semantic_similarity_threshold"],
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

    phase4 = Phase4Verifier(semantic, nli)

    print("\nModels loaded. Starting selected-case diagnostics...")

    diagnostics = []
    mismatches = []

    for index, (key, expected) in enumerate(
        sorted(selected.items()), start=1
    ):
        source = matched[key]

        contexts = [
            {
                "document_id": item["evidence_document_id"],
                "text": item["text"],
            }
            for item in source["evidence"]
        ]

        results = phase4.verify_answer(
            source["claim"],
            contexts,
            claims=[source["claim"]],
        )

        if len(results) != 1:
            raise ValueError(f"Unexpected result count: {key}")

        result = results[0]
        passages = result["nli_evidence_scores"]

        recomputed = {
            "verdict": result["verdict"],
            "semantic_similarity": result["semantic_similarity"],
            "max_entailment": result["max_entailment_score"],
            "max_contradiction": result["max_contradiction_score"],
            "max_neutral": result["max_neutral_score"],
        }

        original = {
            "verdict": expected["phase4_prediction"],
            "semantic_similarity": expected["phase4_semantic_similarity"],
            "max_entailment": expected["phase4_max_entailment_score"],
            "max_contradiction": expected["phase4_max_contradiction_score"],
            "max_neutral": expected["phase4_max_neutral_score"],
        }

        consistent = (
            recomputed["verdict"] == original["verdict"]
            and all(
                abs(
                    float(recomputed[field])
                    - float(original[field])
                ) <= TOLERANCE
                for field in (
                    "semantic_similarity",
                    "max_entailment",
                    "max_contradiction",
                    "max_neutral",
                )
            )
        )

        if not consistent:
            mismatches.append({
                "key": list(key),
                "original": original,
                "recomputed": recomputed,
            })

        diagnostics.append({
            "claim_id": source["claim_id"],
            "evidence_set_index": source["evidence_set_index"],
            "gold_label": expected["gold_label"],
            "claim": source["claim"],
            "semantic_similarity_original": original["semantic_similarity"],
            "semantic_similarity_recomputed": recomputed["semantic_similarity"],
            "original_verdict": original["verdict"],
            "recomputed_verdict": recomputed["verdict"],
            "original_evidence_conflict": expected[
                "phase4_evidence_conflict"
            ],
            "recomputed_evidence_conflict": result["evidence_conflict"],
            "verification_reason": result["verification_reason"],
            "evidence_sentence_count": len(passages),
            "passages": passages,
            "recomputation_consistent": consistent,
        })

        if index % 100 == 0 or index == len(selected):
            print(f"Processed {index}/{len(selected)}")

    OUTPUT_DIR.mkdir(parents=True)

    write_jsonl(
        OUTPUT_DIR / "nli_passage_diagnostics.jsonl",
        diagnostics,
    )

    flattened = [
        {
            "claim_id": row["claim_id"],
            "evidence_set_index": row["evidence_set_index"],
            "gold_label": row["gold_label"],
            "claim": row["claim"],
            "document_id": passage["document_id"],
            "source_document_id": passage.get("source_document_id"),
            "sentence_index": passage.get("sentence_index"),
            "evidence_text": passage["text"],
            "entailment": passage["entailment_score"],
            "contradiction": passage["contradiction_score"],
            "neutral": passage["neutral_score"],
        }
        for row in diagnostics
        for passage in row["passages"]
    ]

    write_jsonl(
        OUTPUT_DIR / "individual_passage_scores.jsonl",
        flattened,
    )

    gold_counts = Counter(row["gold_label"] for row in diagnostics)
    reason_counts = Counter(
        row["verification_reason"] for row in diagnostics
    )

    passage_summary = defaultdict(list)

    for passage in flattened:
        passage_summary[passage["gold_label"]].append(passage)

    label_statistics = {}

    for label, rows in passage_summary.items():
        label_statistics[label] = {
            "passage_count": len(rows),
            "mean_entailment": sum(
                x["entailment"] for x in rows
            ) / len(rows),
            "mean_contradiction": sum(
                x["contradiction"] for x in rows
            ) / len(rows),
            "mean_neutral": sum(
                x["neutral"] for x in rows
            ) / len(rows),
            "entailment_threshold_crossings": sum(
                x["entailment"] >= config["nli_confidence_thresholds"]["entailment"]
                for x in rows
            ),
            "contradiction_threshold_crossings": sum(
                x["contradiction"] >= config["nli_confidence_thresholds"]["contradiction"]
                for x in rows
            ),
        }

    summary = {
        "experiment": "Phase 6.4.9 NLI passage-level diagnostics",
        "split": "paper_dev",
        "selected_records": len(diagnostics),
        "gold_label_counts": dict(gold_counts),
        "reason_counts": dict(reason_counts),
        "total_evaluated_passages": len(flattened),
        "passage_statistics_by_gold_label": label_statistics,
        "recomputation_consistency": {
            "consistent_records": len(diagnostics) - len(mismatches),
            "mismatched_records": len(mismatches),
            "tolerance": TOLERANCE,
        },
        "input_hashes": {
            PREDICTIONS_FILE.name: sha256_file(PREDICTIONS_FILE),
            INPUT_FILE.name: sha256_file(INPUT_FILE),
            CONFIG_FILE.name: sha256_file(CONFIG_FILE),
        },
        "model_configuration": {
            "embedding_model": config["embedding_model_name"],
            "nli_model": config["nli_model_name"],
            "device": config["device"],
            "semantic_threshold": config["semantic_similarity_threshold"],
            "nli_thresholds": config["nli_confidence_thresholds"],
            "maximum_evidence_length": config["maximum_evidence_length"],
            "aggregation": config["evidence_aggregation_strategy"],
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    write_json(
        OUTPUT_DIR / "nli_passage_diagnostics_summary.json",
        summary,
    )

    write_json(
        OUTPUT_DIR / "recomputation_mismatches.json",
        mismatches,
    )

    print("\nPHASE 6.4.9 DIAGNOSTICS COMPLETED")
    print("Selected records:", len(diagnostics))
    print("Individual passages:", len(flattened))
    print("Consistent:", len(diagnostics) - len(mismatches))
    print("Mismatched:", len(mismatches))
    print("Output:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
