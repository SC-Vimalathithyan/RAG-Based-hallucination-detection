"""Build a versioned FEVER corpus excluding test-exclusive evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
RECONSTRUCTION_DIR = ROOT / "data" / "processed" / "fever_clean_reconstruction"
FROZEN_DIR = ROOT / "results" / "phase6" / "4_5_clean_sentence_text"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "phase6" / "4_5_paper_test_isolated_v1"
NON_TEST_SPLITS = {"train", "paper_dev"}
ALL_SPLITS = NON_TEST_SPLITS | {"paper_test"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            rows.append(row)
    return rows


def build_isolated_data(
    corpus_rows: list[dict[str, Any]],
    provenance_rows: list[dict[str, Any]],
    mapping_rows: list[dict[str, Any]],
    evidence_links: list[dict[str, Any]],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """Keep corpus identities with recovered train/dev provenance."""
    provenance_by_id: dict[str, dict[str, Any]] = {}
    identity_to_id: dict[tuple[str, int], str] = {}
    for row in provenance_rows:
        document_id = row.get("document_id")
        identity = (row.get("page_id"), row.get("sentence_id"))
        if not isinstance(document_id, str) or not document_id:
            raise ValueError("Frozen provenance has an invalid document_id")
        if document_id in provenance_by_id or identity in identity_to_id:
            raise ValueError(f"Duplicate frozen provenance identity: {identity!r}")
        if not isinstance(identity[0], str) or not isinstance(identity[1], int):
            raise ValueError(f"Invalid frozen provenance identity: {identity!r}")
        provenance_by_id[document_id] = row
        identity_to_id[identity] = document_id

    corpus_by_id: dict[str, dict[str, Any]] = {}
    for row in corpus_rows:
        document_id = row.get("document_id")
        if not isinstance(document_id, str) or not document_id:
            raise ValueError("Frozen corpus has an invalid document_id")
        if document_id in corpus_by_id:
            raise ValueError(f"Duplicate frozen corpus document_id: {document_id}")
        if document_id not in provenance_by_id:
            raise ValueError(f"Corpus row lacks provenance: {document_id}")
        corpus_by_id[document_id] = row
    if set(corpus_by_id) != set(provenance_by_id):
        raise ValueError("Frozen corpus and provenance identities differ")

    memberships: dict[str, set[str]] = defaultdict(set)
    link_counts: Counter[str] = Counter()
    unrecovered_counts: Counter[str] = Counter()
    link_text_by_id: dict[str, str] = {}
    for row in evidence_links:
        split = row.get("split")
        if split not in ALL_SPLITS:
            raise ValueError(f"Unexpected evidence-link split: {split!r}")
        status = row.get("recovery_status")
        if status != "recovered":
            unrecovered_counts[f"{split}:{status}"] += 1
            continue

        page_id = row.get("page_id")
        sentence_id = row.get("sentence_id")
        document_id = identity_to_id.get((page_id, sentence_id))
        if document_id is None:
            raise ValueError(
                f"Recovered evidence link lacks frozen provenance: "
                f"{(page_id, sentence_id)!r}"
            )
        text = row.get("recovered_sentence_text")
        if not isinstance(text, str) or text != corpus_by_id[document_id].get("text"):
            raise ValueError(f"Recovered link text differs from corpus: {document_id}")
        if (
            row.get("source_archive_member")
            != provenance_by_id[document_id].get("source_archive_member")
        ):
            raise ValueError(f"Recovered link provenance differs: {document_id}")
        previous_text = link_text_by_id.setdefault(document_id, text)
        if previous_text != text:
            raise ValueError(f"Conflicting recovered text for {document_id}")

        memberships[document_id].add(split)
        link_counts[split] += 1

    corpus_ids = set(corpus_by_id)
    if corpus_ids != set(memberships):
        raise ValueError(
            "Frozen corpus identities do not equal recovered evidence-link "
            "identities"
        )

    kept_ids = {
        document_id
        for document_id, splits in memberships.items()
        if splits & NON_TEST_SPLITS
    }
    excluded_ids = corpus_ids - kept_ids
    invalid_exclusions = [
        document_id
        for document_id in excluded_ids
        if memberships[document_id] != {"paper_test"}
    ]
    if invalid_exclusions:
        raise ValueError(
            "Excluded corpus rows are not exclusively paper_test-linked: "
            f"{invalid_exclusions[:5]}"
        )

    filtered_corpus = [
        row for row in corpus_rows if row["document_id"] in kept_ids
    ]
    filtered_provenance = [
        row for row in provenance_rows if row["document_id"] in kept_ids
    ]
    split_membership_rows = [
        {
            "document_id": row["document_id"],
            "source_splits": sorted(memberships[row["document_id"]]),
            "retained_by_non_test_provenance": True,
            "also_paper_test_linked": "paper_test" in memberships[row["document_id"]],
        }
        for row in filtered_provenance
    ]

    for row in mapping_rows:
        if row.get("split") not in ALL_SPLITS:
            raise ValueError(f"Unexpected gold mapping split: {row.get('split')!r}")
    filtered_mapping = [
        row for row in mapping_rows if row.get("split") in NON_TEST_SPLITS
    ]
    for row in filtered_mapping:
        evidence = row.get("evidence")
        if not isinstance(evidence, list):
            raise ValueError(
                f"Gold mapping record has invalid evidence: {row.get('claim_id')}"
            )
        for item in evidence:
            if not isinstance(item, dict):
                raise ValueError(
                    f"Gold mapping evidence item is invalid: {row.get('claim_id')}"
                )
            document_id = item.get("document_id")
            if document_id not in kept_ids:
                raise ValueError(
                    "Non-test gold mapping references excluded evidence: "
                    f"{document_id}"
                )
    if any(row.get("split") == "paper_test" for row in filtered_mapping):
        raise ValueError("paper_test gold mapping unexpectedly retained")

    unique_by_split = {
        split: sum(split in splits for splits in memberships.values())
        for split in ("train", "paper_dev", "paper_test")
    }
    shared_test_ids = {
        document_id
        for document_id, splits in memberships.items()
        if "paper_test" in splits and splits & NON_TEST_SPLITS
    }
    summary = {
        "isolation_policy": (
            "Include a sentence only when a recovered evidence link identifies "
            "train or paper_dev provenance. Exclude paper_test-only sentences. "
            "Retain sentences shared with paper_test only when they also have "
            "an independent train or paper_dev evidence link, and mark that "
            "shared status in the membership sidecar."
        ),
        "strictly_paper_test_unlinked": False,
        "corpus_rows_before": len(corpus_rows),
        "corpus_rows_after": len(filtered_corpus),
        "excluded_paper_test_only_rows": len(excluded_ids),
        "retained_rows_also_linked_to_paper_test": len(shared_test_ids),
        "recovered_unique_ids_by_split": unique_by_split,
        "recovered_link_rows_by_split": {
            split: link_counts[split]
            for split in ("train", "paper_dev", "paper_test")
        },
        "unrecovered_link_rows_by_split_and_status": dict(
            sorted(unrecovered_counts.items())
        ),
        "gold_mapping_records_by_split": {
            split: sum(row.get("split") == split for row in filtered_mapping)
            for split in ("train", "paper_dev")
        },
        "gold_mapping_records_total": len(filtered_mapping),
        "validation": {
            "all_output_corpus_rows_have_train_or_paper_dev_provenance": all(
                memberships[row["document_id"]] & NON_TEST_SPLITS
                for row in filtered_corpus
            ),
            "no_paper_test_only_ids_in_output": not (
                set(row["document_id"] for row in filtered_corpus) & excluded_ids
            ),
            "all_non_test_mapping_references_resolve": True,
            "shared_paper_test_provenance_is_explicit": all(
                row["also_paper_test_linked"]
                == ("paper_test" in memberships[row["document_id"]])
                for row in split_membership_rows
            ),
        },
    }
    return (
        filtered_corpus,
        filtered_provenance,
        split_membership_rows,
        filtered_mapping,
        summary,
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )


def run(output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, Any]:
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing corpus output: {output_dir}"
        )

    corpus_path = FROZEN_DIR / "fever_retrieval_corpus.csv"
    provenance_path = FROZEN_DIR / "fever_retrieval_provenance.jsonl"
    mapping_path = FROZEN_DIR / "fever_gold_evidence_mapping.jsonl"
    links_path = RECONSTRUCTION_DIR / "evidence_links.jsonl"
    freeze_manifest_path = FROZEN_DIR / "freeze_manifest.json"
    for path in (
        corpus_path,
        provenance_path,
        mapping_path,
        links_path,
        freeze_manifest_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Required isolation input is missing: {path}")

    with corpus_path.open("r", encoding="utf-8", newline="") as handle:
        corpus_rows = list(csv.DictReader(handle))
    provenance_rows = read_jsonl(provenance_path)
    mapping_rows = read_jsonl(mapping_path)
    evidence_links = read_jsonl(links_path)
    freeze_manifest = json.loads(freeze_manifest_path.read_text(encoding="utf-8"))
    expected_output_hashes = freeze_manifest.get("files", {})
    for key, path in (
        ("corpus", corpus_path),
        ("provenance", provenance_path),
        ("gold_mapping", mapping_path),
    ):
        expected = expected_output_hashes.get(key, {}).get("sha256")
        if not isinstance(expected, str) or sha256_file(path) != expected:
            raise ValueError(
                f"Frozen {key} hash does not match freeze_manifest.json"
            )
    expected_link_hash = (
        freeze_manifest.get("inputs", {})
        .get("evidence_links.jsonl", {})
        .get("sha256")
    )
    if not isinstance(expected_link_hash, str) or sha256_file(links_path) != expected_link_hash:
        raise ValueError(
            "Reconstruction evidence_links.jsonl does not match freeze_manifest.json"
        )

    frozen, provenance, memberships, mapping, summary = build_isolated_data(
        corpus_rows, provenance_rows, mapping_rows, evidence_links
    )
    expected_mapping_counts = {
        split: freeze_manifest["split_summary"][split]["mapping_records"]
        for split in ("train", "paper_dev", "paper_test")
    }
    actual_mapping_counts = {
        split: sum(row.get("split") == split for row in mapping_rows)
        for split in ("train", "paper_dev", "paper_test")
    }
    if actual_mapping_counts != expected_mapping_counts:
        raise ValueError(
            "Frozen gold mapping split counts do not match freeze_manifest.json"
        )
    summary["validation"]["frozen_inputs_match_freeze_manifest"] = True
    summary["validation"]["mapping_split_counts_match_freeze_manifest"] = True

    output_dir.mkdir(parents=True, exist_ok=False)
    output_corpus = output_dir / "fever_retrieval_corpus.csv"
    with output_corpus.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["document_id", "domain", "text"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(frozen)
    output_provenance = output_dir / "fever_retrieval_provenance.jsonl"
    output_memberships = output_dir / "evidence_split_membership.jsonl"
    output_mapping = output_dir / "fever_gold_evidence_mapping.jsonl"
    _write_jsonl(output_provenance, provenance)
    _write_jsonl(output_memberships, memberships)
    _write_jsonl(output_mapping, mapping)

    validation_report = {
        "schema_version": 1,
        "checks": summary["validation"],
        "all_checks_passed": all(summary["validation"].values()),
        "counts": {
            "input_corpus_rows": summary["corpus_rows_before"],
            "output_corpus_rows": summary["corpus_rows_after"],
            "excluded_paper_test_only_rows": summary[
                "excluded_paper_test_only_rows"
            ],
            "retained_rows_also_linked_to_paper_test": summary[
                "retained_rows_also_linked_to_paper_test"
            ],
            "gold_mapping_records_total": summary[
                "gold_mapping_records_total"
            ],
        },
        "policy": summary["isolation_policy"],
    }
    validation_path = output_dir / "validation_report.json"
    validation_path.write_text(
        json.dumps(validation_report, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )

    input_hashes = {
        name: sha256_file(path)
        for name, path in (
            ("frozen_corpus", corpus_path),
            ("frozen_provenance", provenance_path),
            ("frozen_gold_mapping", mapping_path),
            ("evidence_links", links_path),
            ("freeze_manifest", freeze_manifest_path),
        )
    }
    output_hashes = {
        path.name: sha256_file(path)
        for path in (
            output_corpus,
            output_provenance,
            output_memberships,
            output_mapping,
            validation_path,
        )
    }
    metadata = {
        "schema_version": 1,
        "corpus_version": "paper_test_isolated_v1",
        "description": (
            "Separate FEVER retrieval corpus excluding evidence linked "
            "exclusively to paper_test."
        ),
        "builder_sha256": sha256_file(Path(__file__)),
        "input_sha256": input_hashes,
        "output_sha256": output_hashes,
        "validation_report": validation_path.name,
        "validation_passed": validation_report["all_checks_passed"],
        **summary,
    }
    (output_dir / "isolation_manifest.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    print(json.dumps(run(args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
