
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

BASE = ROOT / "results/phase6/4_10_page_title_context"
COMPARISON = BASE / "record_comparison.jsonl"
DIAGNOSTICS = (
    ROOT / "results/phase6/4_9_nli_passage_diagnostics/"
    "nli_passage_diagnostics.jsonl"
)
SCORES = BASE / "passage_scores.csv"

OUTPUT = ROOT / "results/phase6/4_10_false_support_diagnostics"


def read_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize_label(value):
    value = str(value).strip().upper()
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
    if value not in mapping:
        raise ValueError(f"Unknown label: {value}")
    return mapping[value]


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {OUTPUT}"
        )

    comparisons = read_jsonl(COMPARISON)
    diagnostics = read_jsonl(DIAGNOSTICS)

    # Use a multiset of complete record identities, not claim_id alone.
    selected = Counter(
        (
            str(row.get("claim_id")),
            str(row.get("claim")),
            normalize_label(row["gold_label"]),
        )
        for row in comparisons
        if normalize_label(row["gold_label"]) == "contradicted"
        and row["enriched_prediction"] == "supported"
    )

    expected_count = sum(selected.values())
    print(f"False-support records selected: {expected_count}")

    with SCORES.open(encoding="utf-8-sig", newline="") as f:
        score_rows = list(csv.DictReader(f))

    # Scores were written in the same record/passage order as diagnostics.
    total_diagnostic_passages = sum(
        len(record.get("passages", [])) for record in diagnostics
    )

    if len(score_rows) != total_diagnostic_passages:
        raise RuntimeError(
            f"Passage alignment check failed: {len(score_rows)} score rows "
            f"versus {total_diagnostic_passages} diagnostic passages."
        )

    score_index = 0
    results = []
    passage_rows = []

    for record in diagnostics:
        claim_id = str(record.get("claim_id"))
        claim = str(record.get("claim"))
        gold = normalize_label(
            record.get("gold_label", record.get("source_label"))
        )

        identity = (claim_id, claim, gold)
        is_selected = selected[identity] > 0

        if is_selected:
            selected[identity] -= 1

        passages_output = []

        for passage_index, passage in enumerate(record.get("passages", [])):
            score = score_rows[score_index]
            score_index += 1

            if str(score["claim_id"]) != claim_id:
                raise RuntimeError(
                    f"Claim alignment mismatch at score row {score_index}."
                )

            if not is_selected:
                continue

            if str(score["source_document_id"]) != str(
                passage.get("source_document_id")
            ):
                raise RuntimeError(
                    f"Document alignment mismatch for {claim_id}, "
                    f"passage {passage_index}."
                )

            item = {
                "passage_index": passage_index,
                "source_document_id": passage.get("source_document_id"),
                "page_title": score["page_title"],
                "evidence_text": passage.get("text"),
                "original_scores": {
                    "entailment": float(score["original_entailment"]),
                    "contradiction": float(score["original_contradiction"]),
                    "neutral": float(score["original_neutral"]),
                },
                "page_title_context_scores": {
                    "entailment": float(score["enriched_entailment"]),
                    "contradiction": float(score["enriched_contradiction"]),
                    "neutral": float(score["enriched_neutral"]),
                },
            }

            passages_output.append(item)

            passage_rows.append({
                "claim_id": claim_id,
                "claim": claim,
                "gold_label": gold,
                "passage_index": passage_index,
                "page_title": score["page_title"],
                "source_document_id": score["source_document_id"],
                "evidence_text": passage.get("text"),
                "original_entailment": score["original_entailment"],
                "original_contradiction": score["original_contradiction"],
                "original_neutral": score["original_neutral"],
                "enriched_entailment": score["enriched_entailment"],
                "enriched_contradiction": score["enriched_contradiction"],
                "enriched_neutral": score["enriched_neutral"],
            })

        if is_selected:
            results.append({
                "claim_id": claim_id,
                "claim": claim,
                "gold_label": gold,
                "original_prediction": "unverifiable",
                "enriched_prediction": "supported",
                "passage_count": len(passages_output),
                "passages": passages_output,
            })

    remaining = sum(selected.values())
    if remaining:
        raise RuntimeError(
            f"{remaining} selected records were not matched. "
            "No output was written."
        )

    if len(results) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} records, got {len(results)}."
        )

    OUTPUT.mkdir(parents=True, exist_ok=False)

    with (OUTPUT / "false_support_cases.jsonl").open(
        "w", encoding="utf-8"
    ) as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if passage_rows:
        with (OUTPUT / "false_support_passages.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(passage_rows[0]))
            writer.writeheader()
            writer.writerows(passage_rows)

    summary = {
        "diagnostic": "Page-title false-support analysis",
        "selected_false_support_records": expected_count,
        "matched_records": len(results),
        "matched_passages": len(passage_rows),
        "total_diagnostic_passages": total_diagnostic_passages,
        "model_rerun": False,
        "matching_method": (
            "Original record order, complete record identity, "
            "and sequential passage alignment"
        ),
    }

    with (OUTPUT / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nDiagnostic report created successfully.")
    print(f"Selected records: {expected_count}")
    print(f"Matched records: {len(results)}")
    print(f"Matched passages: {len(passage_rows)}")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
