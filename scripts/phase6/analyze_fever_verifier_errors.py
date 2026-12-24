
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "results" / "phase6" / "4_7_sentence_splitter_fixed"
OUTPUT_DIR = ROOT / "results" / "phase6" / "4_8_sentence_splitter_fixed"

ALTERNATIVE_FILE = INPUT_DIR / "alternative_set_predictions.jsonl"
CLAIM_FILE = INPUT_DIR / "claim_level_predictions.jsonl"

SEMANTIC_THRESHOLD = 0.35
LABELS = ["supported", "contradicted", "unverifiable"]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON at {path}:{line_number}"
                    ) from exc
    return records


def safe_mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0}

    ordered = sorted(values)

    def percentile(p: float) -> float:
        index = (len(ordered) - 1) * p
        lower = int(index)
        upper = min(lower + 1, len(ordered))
        fraction = index - lower
        return ordered[lower] * (1 - fraction) + ordered[upper] * fraction

    return {
        "count": len(values),
        "mean": safe_mean(values),
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values),
        "p25": percentile(0.25),
        "p75": percentile(0.75),
        "p90": percentile(0.90),
        "p95": percentile(0.95),
    }


def rate(count: int, total: int) -> float:
    return count / total if total else 0.0


def group_by(
    records: list[dict[str, Any]],
    key: str,
) -> dict[str, list[dict[str, Any]]]:
    grouped = defaultdict(list)
    for record in records:
        grouped[str(record.get(key, "missing"))].append(record)
    return dict(grouped)


def summarize_group(records: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(records)

    rejected = [
        r for r in records
        if r["phase4_semantic_similarity"] < SEMANTIC_THRESHOLD
    ]

    phase4_unverifiable = [
        r for r in records
        if r["phase4_prediction"] == "unverifiable"
    ]

    disagreement = [
        r for r in records
        if r["baseline_phase4_disagreement"]
    ]

    return {
        "alternative_set_count": count,
        "phase4_prediction_distribution": dict(
            Counter(r["phase4_prediction"] for r in records)
        ),
        "semantic_similarity": distribution([
            r["phase4_semantic_similarity"] for r in records
        ]),
        "below_semantic_threshold": len(rejected),
        "below_semantic_threshold_rate": rate(len(rejected), count),
        "phase4_unverifiable_count": len(phase4_unverifiable),
        "phase4_unverifiable_rate": rate(
            len(phase4_unverifiable), count
        ),
        "baseline_phase4_disagreement_count": len(disagreement),
        "baseline_phase4_disagreement_rate": rate(
            len(disagreement), count
        ),
    }


def build_error_categories(
    records: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    categories = {
        "supported_or_refuted_rejected_as_unverifiable": [],
        "semantic_filter_rejections": [],
        "nli_inconclusive_cases": [],
        "baseline_phase4_disagreements": [],
        "baseline_correct_phase4_wrong": [],
        "phase4_correct_baseline_wrong": [],
        "both_verifiers_wrong": [],
    }

    for record in records:
        gold = record["gold_label"]
        baseline = record["baseline_prediction"]
        phase4 = record["phase4_prediction"]
        reason = record.get("phase4_verification_reason", "").lower()

        if gold in {"supported", "contradicted"} and phase4 == "unverifiable":
            categories[
                "supported_or_refuted_rejected_as_unverifiable"
            ].append(record)

        if (
            record["phase4_semantic_similarity"] < SEMANTIC_THRESHOLD
            or "no evidence sentence met" in reason
        ):
            categories["semantic_filter_rejections"].append(record)

        if (
            phase4 == "unverifiable"
            and record["phase4_semantic_similarity"] >= SEMANTIC_THRESHOLD
        ):
            categories["nli_inconclusive_cases"].append(record)

        if baseline != phase4:
            categories["baseline_phase4_disagreements"].append(record)

        baseline_correct = baseline == gold
        phase4_correct = phase4 == gold

        if baseline_correct and not phase4_correct:
            categories["baseline_correct_phase4_wrong"].append(record)
        elif phase4_correct and not baseline_correct:
            categories["phase4_correct_baseline_wrong"].append(record)
        elif not baseline_correct and not phase4_correct:
            categories["both_verifiers_wrong"].append(record)

    return categories


def compact_example(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "claim_id": record["claim_id"],
        "evidence_set_index": record.get("evidence_set_index"),
        "gold_label": record["gold_label"],
        "claim": record["claim"],
        "evidence_count": record["evidence_count"],
        "baseline_prediction": record["baseline_prediction"],
        "baseline_confidence": record["baseline_confidence"],
        "phase4_prediction": record["phase4_prediction"],
        "semantic_similarity": record["phase4_semantic_similarity"],
        "semantic_threshold": SEMANTIC_THRESHOLD,
        "max_entailment_score": record[
            "phase4_max_entailment_score"
        ],
        "max_contradiction_score": record[
            "phase4_max_contradiction_score"
        ],
        "max_neutral_score": record["phase4_max_neutral_score"],
        "evidence_conflict": record["phase4_evidence_conflict"],
        "verification_reason": record["phase4_verification_reason"],
    }


def main() -> None:
    if not ALTERNATIVE_FILE.is_file():
        raise FileNotFoundError(ALTERNATIVE_FILE)

    if not CLAIM_FILE.is_file():
        raise FileNotFoundError(CLAIM_FILE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    alternative_records = read_jsonl(ALTERNATIVE_FILE)
    claim_records = read_jsonl(CLAIM_FILE)

    print(f"Alternative-set records: {len(alternative_records)}")
    print(f"Claim-level records: {len(claim_records)}")

    if len(alternative_records) != 15587:
        raise ValueError("Unexpected alternative-set record count.")

    if len(claim_records) != 9924:
        raise ValueError("Unexpected claim-level record count.")

    # Separate primary evidence sets and NEI records.
    primary = [
        r for r in alternative_records
        if r["input_type"] == "primary_verifier"
    ]
    nei = [
        r for r in alternative_records
        if r["input_type"] == "nei_verifier_only"
    ]

    # Primary records only: NEI has no evidence and is not applicable
    # to semantic relevance filtering.
    primary_by_gold = group_by(primary, "gold_label")

    label_analysis = {
        label: summarize_group(rows)
        for label, rows in sorted(primary_by_gold.items())
    }

    categories = build_error_categories(primary)

    # Analyze incorrect unverifiable decisions separately.
    rejected_supported_refuted = categories[
        "supported_or_refuted_rejected_as_unverifiable"
    ]

    semantic_rejected_errors = [
        r for r in rejected_supported_refuted
        if r["phase4_semantic_similarity"] < SEMANTIC_THRESHOLD
    ]

    above_threshold_unverifiable = [
        r for r in rejected_supported_refuted
        if r["phase4_semantic_similarity"] >= SEMANTIC_THRESHOLD
    ]

    # NLI scores are informative only where evidence passed semantic
    # filtering and the NLI stage was actually reached.
    nli_reached = [
        r for r in primary
        if r["phase4_semantic_similarity"] >= SEMANTIC_THRESHOLD
    ]

    nli_score_analysis = {
        "nli_reached_count": len(nli_reached),
        "nli_not_reached_count": len(primary) - len(nli_reached),
        "entailment_score": distribution([
            r["phase4_max_entailment_score"] for r in nli_reached
        ]),
        "contradiction_score": distribution([
            r["phase4_max_contradiction_score"] for r in nli_reached
        ]),
        "neutral_score": distribution([
            r["phase4_max_neutral_score"] for r in nli_reached
        ]),
    }

    category_summary = {
        name: {
            "count": len(rows),
            "examples": [
                compact_example(r) for r in rows[:20]
            ],
        }
        for name, rows in categories.items()
    }

    summary = {
        "experiment": "Phase 6.4.8 FEVER verifier error analysis",
        "source_experiment": "Phase 6.4.7",
        "split": "paper_dev",
        "models_loaded": False,
        "evaluation_rerun": False,
        "corpus_modified": False,
        "paper_test_used": False,
        "input_counts": {
            "alternative_set_records": len(alternative_records),
            "primary_alternative_sets": len(primary),
            "nei_records": len(nei),
            "claim_level_records": len(claim_records),
        },
        "semantic_filter": {
            "threshold": SEMANTIC_THRESHOLD,
            "analysis": {
                "all_primary": summarize_group(primary),
                "by_gold_label": label_analysis,
            },
            "supported_or_refuted_claims_rejected_as_unverifiable": {
                "count": len(rejected_supported_refuted),
                "by_gold_label": dict(Counter(
                    r["gold_label"] for r in rejected_supported_refuted
                )),
                "below_threshold_count": len(semantic_rejected_errors),
                "below_threshold_rate": rate(
                    len(semantic_rejected_errors),
                    len(rejected_supported_refuted),
                ),
                "at_or_above_threshold_count": len(
                    above_threshold_unverifiable
                ),
            },
        },
        "nli_analysis": nli_score_analysis,
        "baseline_phase4_disagreement": {
            "alternative_set_count": len(
                categories["baseline_phase4_disagreements"]
            ),
            "alternative_set_rate": rate(
                len(categories["baseline_phase4_disagreements"]),
                len(alternative_records),
            ),
            "baseline_correct_phase4_wrong": len(
                categories["baseline_correct_phase4_wrong"]
            ),
            "phase4_correct_baseline_wrong": len(
                categories["phase4_correct_baseline_wrong"]
            ),
            "both_wrong": len(categories["both_verifiers_wrong"]),
        },
        "error_categories": category_summary,
        "nei_prediction_distribution": {
            "baseline": dict(Counter(
                r["baseline_prediction"] for r in nei
            )),
            "phase4": dict(Counter(
                r["phase4_prediction"] for r in nei
            )),
        },
    }

    summary_path = OUTPUT_DIR / "verifier_error_analysis_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Export all primary records where Phase 4 incorrectly returns
    # unverifiable despite a supported/refuted gold label.
    error_path = OUTPUT_DIR / "phase4_false_unverifiable_examples.csv"
    examples = [
        compact_example(r) for r in rejected_supported_refuted
    ]

    if examples:
        with error_path.open(
            "w", encoding="utf-8-sig", newline=""
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=list(examples[0].keys())
            )
            writer.writeheader()
            writer.writerows(examples)

    # Export verifier disagreement examples.
    disagreement_path = OUTPUT_DIR / "verifier_disagreement_examples.csv"
    disagreements = [
        compact_example(r)
        for r in categories["baseline_phase4_disagreements"]
    ]

    if disagreements:
        with disagreement_path.open(
            "w", encoding="utf-8-sig", newline=""
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=list(disagreements[0].keys())
            )
            writer.writeheader()
            writer.writerows(disagreements)

    print("\nPHASE 6.4.8 COMPLETED")
    print(f"Primary evidence sets: {len(primary)}")
    print(f"NEI records: {len(nei)}")

    print("\nPHASE 4 FALSE UNVERIFIABLE")
    print(f"Count: {len(rejected_supported_refuted)}")
    print(f"Semantic filtering rejections: {len(semantic_rejected_errors)}")
    print(f"At/above threshold: {len(above_threshold_unverifiable)}")

    print("\nBASELINE VS PHASE 4")
    print(
        "Disagreements:",
        len(categories["baseline_phase4_disagreements"]),
    )
    print(
        "Baseline correct / Phase 4 wrong:",
        len(categories["baseline_correct_phase4_wrong"]),
    )
    print(
        "Phase 4 correct / baseline wrong:",
        len(categories["phase4_correct_baseline_wrong"]),
    )

    print(f"\nSaved summary: {summary_path}")
    print(f"Saved errors: {error_path}")
    print(f"Saved disagreements: {disagreement_path}")


if __name__ == "__main__":
    main()
