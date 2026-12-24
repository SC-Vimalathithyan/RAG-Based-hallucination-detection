
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "fever"
ADAPTER = ROOT / "results" / "phase6" / "4_4"
OUT = ROOT / "results" / "phase6" / "4_5"

SPLIT_ORDER = {"train": 0, "paper_dev": 1, "paper_test": 2}
ALLOWED_LABELS = {"SUPPORTS", "REFUTES"}
CORPUS_FIELDS = [
    "document_id",
    "domain",
    "text",
]

PROVENANCE_FIELDS = [
    "document_id",
    "page_id",
    "page_title",
    "sentence_id",
    "source_archive_member",
]


def fail(message: str) -> None:
    raise ValueError(message)


def is_nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def is_int(value: Any, minimum: int = 0) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def doc_id(page_id: str, sentence_id: int) -> str:
    if not is_nonempty_string(page_id):
        fail("page_id must be a non-empty string")
    if not is_int(sentence_id):
        fail(f"sentence_id must be a non-negative integer: {sentence_id!r}")
    encoded = base64.urlsafe_b64encode(page_id.encode("utf-8")).decode("ascii").rstrip("=")
    return f"FEVER-WIKI:{encoded}:{sentence_id}"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        fail(f"Required input file does not exist: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                fail(f"Blank JSONL line in {path} at line {line_number}")
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                fail(f"Invalid JSON in {path} at line {line_number}: {exc}")
            if not isinstance(value, dict):
                fail(f"Expected a JSON object in {path} at line {line_number}")
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
            count += 1
    return count


def validate_pages(pages: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    page_map: dict[str, dict[str, Any]] = {}
    for index, page in enumerate(pages):
        for field in ("page_id", "page_title", "source_archive_member"):
            if not is_nonempty_string(page.get(field)):
                fail(f"Page record {index} has invalid or missing {field}")
        page_id_value = page["page_id"]
        if page_id_value in page_map:
            fail(f"Duplicate page_id in evidence_pages.jsonl: {page_id_value!r}")
        page_map[page_id_value] = page
    return page_map


def validate_sentences(
    sentences: list[dict[str, Any]],
    page_map: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    seen: set[tuple[str, int]] = set()
    validated: list[dict[str, Any]] = []

    for index, sentence in enumerate(sentences):
        for field in (
            "page_id",
            "page_title",
            "sentence_text",
            "source_archive_member",
        ):
            if not is_nonempty_string(sentence.get(field)):
                fail(f"Sentence record {index} has invalid or missing {field}")

        sentence_id = sentence.get("sentence_id")
        if not is_int(sentence_id):
            fail(
                f"Sentence record {index} has invalid sentence_id: "
                f"{sentence_id!r}"
            )

        page_id_value = sentence["page_id"]
        if page_id_value not in page_map:
            fail(
                f"Sentence record {index} references unknown page_id "
                f"{page_id_value!r}"
            )

        page = page_map[page_id_value]
        if sentence["page_title"] != page["page_title"]:
            fail(f"Sentence/page page_title mismatch for {page_id_value!r}")
        if sentence["source_archive_member"] != page["source_archive_member"]:
            fail(f"Sentence/page archive-member mismatch for {page_id_value!r}")

        identity = (page_id_value, sentence_id)
        if identity in seen:
            fail(f"Duplicate sentence identity: {identity!r}")
        seen.add(identity)
        validated.append(sentence)

    return sorted(validated, key=lambda row: (row["page_id"], row["sentence_id"]))


def validate_primary_inputs(
    primary_inputs: list[dict[str, Any]],
    sentence_map: dict[tuple[str, int], dict[str, Any]],
) -> list[dict[str, Any]]:
    seen_keys: set[tuple[str, str, int]] = set()
    validated: list[dict[str, Any]] = []

    for record_index, record in enumerate(primary_inputs):
        for field in ("claim_id", "claim", "split", "source_label"):
            if not is_nonempty_string(record.get(field)):
                fail(f"Primary input {record_index} has invalid or missing {field}")

        split = record["split"]
        if split not in SPLIT_ORDER:
            fail(f"Primary input {record_index} has unsupported split: {split!r}")

        label = record["source_label"]
        if label not in ALLOWED_LABELS:
            fail(f"Primary input {record_index} has unsupported source_label: {label!r}")

        if "input_type" in record and record["input_type"] != "primary_verifier":
            fail(
                f"Primary input {record_index} has unexpected input_type: "
                f"{record['input_type']!r}"
            )

        source_record_id = record.get("source_record_id")
        if not is_int(source_record_id):
            fail(
                f"Primary input {record_index} has invalid source_record_id: "
                f"{source_record_id!r}"
            )

        evidence_set_index = record.get("evidence_set_index")
        if not is_int(evidence_set_index):
            fail(
                f"Primary input {record_index} has invalid evidence_set_index: "
                f"{evidence_set_index!r}"
            )

        key = (split, record["claim_id"], evidence_set_index)
        if key in seen_keys:
            fail(f"Duplicate primary mapping key: {key!r}")
        seen_keys.add(key)

        evidence = record.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            fail(f"Primary input {record_index} must contain a non-empty evidence list")

        for item_index, item in enumerate(evidence):
            if not isinstance(item, dict):
                fail(
                    f"Primary input {record_index}, evidence item {item_index} "
                    "must be an object"
                )

            for field in ("page_id", "text", "source_archive_member"):
                if not is_nonempty_string(item.get(field)):
                    fail(
                        f"Primary input {record_index}, evidence item {item_index} "
                        f"has invalid or missing {field}"
                    )

            sentence_id = item.get("sentence_id")
            if not is_int(sentence_id):
                fail(
                    f"Primary input {record_index}, evidence item {item_index} "
                    f"has invalid sentence_id: {sentence_id!r}"
                )

            if item.get("evidence_item_index") != item_index:
                fail(
                    f"Evidence item order/index mismatch for {key!r}: "
                    f"expected {item_index}, got {item.get('evidence_item_index')!r}"
                )

            identity = (item["page_id"], sentence_id)
            frozen_sentence = sentence_map.get(identity)
            if frozen_sentence is None:
                fail(f"Gold evidence references missing frozen sentence: {identity!r}")

            if item["text"] != frozen_sentence["sentence_text"]:
                fail(f"Gold evidence text mismatch for {identity!r}")

            if item["source_archive_member"] != frozen_sentence["source_archive_member"]:
                fail(f"Gold evidence archive-member mismatch for {identity!r}")

            expected_id = doc_id(*identity)
            legacy_id = f"FEVER-WIKI:{item['page_id']}:{sentence_id}"

            received_id = item.get("evidence_document_id")

            if received_id not in {expected_id, legacy_id}:
                fail(
                    f"Gold evidence document ID mismatch for {identity!r}: "
                    f"received {received_id!r}; "
                    f"expected canonical {expected_id!r} "
                    f"or legacy {legacy_id!r}"
                )

            if item.get("source_record_id") != source_record_id:
                fail(f"Gold evidence source_record_id mismatch for {key!r}")
            if item.get("evidence_set_index") != evidence_set_index:
                fail(f"Gold evidence evidence_set_index mismatch for {key!r}")
            source_reference = item.get("source_reference")

            if (
                not isinstance(source_reference, list)
                or len(source_reference) != 4
                or not is_int(source_reference[0])
                or not is_int(source_reference[1])
                or source_reference[2] != item["page_id"]
                or not is_int(source_reference[3])
                or source_reference[3] != sentence_id
            ):
                fail(
        f"Invalid source_reference for evidence item "
        f"{item_index} in {key!r}"
    )

        validated.append(record)

    return sorted(
    validated,
    key=lambda row: (
        SPLIT_ORDER[row["split"]],
        row["claim_id"],
        row["evidence_set_index"],
    ),
)


def build(
    sentences: list[dict[str, Any]],
    pages: list[dict[str, Any]],
    primary_inputs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    page_map = validate_pages(pages)
    sorted_sentences = validate_sentences(sentences, page_map)

    sentence_map = {
        (row["page_id"], row["sentence_id"]): row for row in sorted_sentences
    }

    corpus: list[dict[str, Any]] = []
    provenance: list[dict[str, Any]] = []

    for sentence in sorted_sentences:
        identity = (sentence["page_id"], sentence["sentence_id"])
        identifier = doc_id(*identity)
        corpus.append(
    {
        "document_id": identifier,
        "domain": "general",
        "text": sentence["sentence_text"],
    }
)

        provenance.append(
    {
        "document_id": identifier,
        "page_id": sentence["page_id"],
        "page_title": sentence["page_title"],
        "sentence_id": sentence["sentence_id"],
        "source_archive_member": sentence["source_archive_member"],
    }
)

    sorted_inputs = validate_primary_inputs(primary_inputs, sentence_map)
    gold: list[dict[str, Any]] = []

    
    for record in sorted_inputs:
        evidence_refs = []

        for item in record["evidence"]:
            identity = (item["page_id"], item["sentence_id"])
            evidence_refs.append(
                {
                    "evidence_item_index": item["evidence_item_index"],
                    "document_id": doc_id(*identity),
                    "page_id": item["page_id"],
                    "sentence_id": item["sentence_id"],
                    "source_reference": item["source_reference"],
                    "source_archive_member": item["source_archive_member"],
                }
            )

        gold.append(
            {
                "claim_id": record["claim_id"],
                "source_record_id": record["source_record_id"],
                "split": record["split"],
                "source_label": record["source_label"],
                "claim": record["claim"],
                "evidence_set_index": record["evidence_set_index"],
                "evidence": evidence_refs,
            }
        )


    return corpus, provenance, gold


def write_corpus_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CORPUS_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify_acquisition_report(data_dir: Path) -> dict[str, Any]:
    report_path = data_dir / "acquisition_report.json"

    if not report_path.is_file():
        fail(f"Missing acquisition report: {report_path}")

    with report_path.open("r", encoding="utf-8") as handle:
        report = json.load(handle)

    if not isinstance(report, dict):
        fail("acquisition_report.json must contain a JSON object")

    files = report.get("files")

    if not isinstance(files, dict):
        fail("acquisition_report.json must contain a 'files' object")

    expected_keys = {"train", "paper_dev", "paper_test", "wiki_pages"}

    if set(files) != expected_keys:
        fail(
            "Acquisition report entries do not match the expected schema. "
            f"Missing: {sorted(expected_keys - set(files))}; "
            f"unexpected: {sorted(set(files) - expected_keys)}"
        )

    # The acquisition report is stored with processed data.
    # Its original downloaded files are stored in the sibling raw/fever folder.
    source_dir = data_dir.parent.parent / "raw" / "fever"

    if not source_dir.is_dir():
        fail(f"Missing original FEVER source directory: {source_dir}")

    for key in sorted(expected_keys):
        entry = files[key]

        if not isinstance(entry, dict):
            fail(f"Acquisition report entry '{key}' must be an object")

        filename = entry.get("filename")
        expected_hash = entry.get("sha256")
        expected_size = entry.get("size_bytes")
        url = entry.get("url")

        if not is_nonempty_string(filename):
            fail(f"Acquisition report entry '{key}' requires a filename")

        if Path(filename).name != filename:
            fail(f"Acquisition report entry '{key}' has an unsafe filename")

        if not is_nonempty_string(expected_hash):
            fail(f"Acquisition report entry '{key}' requires a sha256")

        if (
            len(expected_hash) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in expected_hash)
        ):
            fail(f"Acquisition report entry '{key}' has an invalid SHA-256")

        if (
            not isinstance(expected_size, int)
            or isinstance(expected_size, bool)
            or expected_size < 0
        ):
            fail(f"Acquisition report entry '{key}' has invalid size_bytes")

        if not is_nonempty_string(url):
            fail(f"Acquisition report entry '{key}' requires a URL")

        source_path = source_dir / filename

        if not source_path.is_file():
            fail(f"Acquisition report input is missing: {source_path}")

        actual_size = source_path.stat().st_size

        if actual_size != expected_size:
            fail(
                f"Acquisition report size mismatch for {filename}: "
                f"expected {expected_size}, got {actual_size}"
            )

        actual_hash = sha(source_path)

        if actual_hash != expected_hash:
            fail(f"Acquisition report checksum mismatch for {filename}")

    return report


def run(
    data_dir: Path = DATA,
    adapter_dir: Path = ADAPTER,
    out_dir: Path = OUT,
) -> dict[str, Any]:
    data_dir = Path(data_dir)
    adapter_dir = Path(adapter_dir)
    out_dir = Path(out_dir)

    # Resolve and verify the acquisition report relative to the supplied data_dir.
    acquisition_report = verify_acquisition_report(data_dir)

    pages_path = data_dir / "evidence_pages.jsonl"
    sentences_path = data_dir / "evidence_sentences.jsonl"
    links_path = data_dir / "evidence_links.jsonl"
    primary_path = adapter_dir / "primary_verifier_inputs.jsonl"

    pages = read_jsonl(pages_path)
    sentences = read_jsonl(sentences_path)
    # The links file is an audited input to this freeze and is included in its manifest.
    links = read_jsonl(links_path)
    primary_inputs = read_jsonl(primary_path)

    corpus, provenance, gold = build(sentences, pages, primary_inputs)

    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = out_dir / "fever_retrieval_corpus.csv"
    provenance_path = out_dir / "fever_retrieval_provenance.jsonl"
    gold_path = out_dir / "fever_gold_evidence_mapping.jsonl"
    summary_path = out_dir / "corpus_summary.json"
    manifest_path = out_dir / "freeze_manifest.json"

    write_corpus_csv(corpus_path, corpus)
    provenance_count = write_jsonl(provenance_path, provenance)
    gold_count = write_jsonl(gold_path, gold)

    split_summary: dict[str, dict[str, int]] = {}
    label_counts = Counter()
    total_gold_references = 0

    for row in gold:
        label_counts[row["source_label"]] += 1
        total_gold_references += len(row["evidence"])

    for split in SPLIT_ORDER:
        rows = [row for row in gold if row["split"] == split]
        split_summary[split] = {
            "mapping_records": len(rows),
            "unique_claims": len({row["claim_id"] for row in rows}),
            "gold_evidence_references": sum(
                len(row["evidence"]) for row in rows
            ),
        }

    summary = {
        # Original summary schema (backward compatibility).
        "counts": {
            "corpus_rows": len(corpus),
            "provenance_rows": provenance_count,
            "primary_claim_alternative_mappings": gold_count,
            "gold_evidence_references": total_gold_references,
        },
        "by_split": {
            split: {
                "alternative_mappings": split_summary[split]["mapping_records"],
                "claims": split_summary[split]["unique_claims"],
                "gold_references": split_summary[split]["gold_evidence_references"],
            }
            for split in SPLIT_ORDER
        },
        "files": {
            "corpus": corpus_path.name,
            "gold_mapping": gold_path.name,
            "provenance": provenance_path.name,
        },

        # Additional hardening metadata.
        "corpus_rows": len(corpus),
        "provenance_rows": provenance_count,
        "primary_claim_alternative_mappings": gold_count,
        "gold_evidence_references": total_gold_references,
        "split_summary": split_summary,
        "label_distribution": dict(sorted(label_counts.items())),
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    input_paths = [
        pages_path,
        sentences_path,
        links_path,
        primary_path,
        data_dir / "acquisition_report.json",
    ]
    output_paths = [corpus_path, provenance_path, gold_path, summary_path]

    input_hashes = {
        path.name: sha(path)
        for path in input_paths
    }

    source_dir = data_dir.parent.parent / "raw" / "fever"

    source_dataset_hashes = {
        path.name: sha(path)
        for path in [
            source_dir / "paper_dev.jsonl",
            source_dir / "paper_test.jsonl",
            source_dir / "train.jsonl",
            source_dir / "wiki-pages.zip",
        ]
    }

    manifest = {
        # Original manifest schema (backward compatibility).
        "schema_version": 1,
        "configuration": {
            "alternative_policy": "separate mapping record per alternative; no pooling",
            "corpus_granularity": "one row per recovered sentence",
            "domain": "general",
        },
        "document_id_scheme": (
            "FEVER-WIKI:<base64url-no-padding(UTF8 page_id)>:<sentence_id>"
        ),
        "files": {
            "corpus": {
                "filename": corpus_path.name,
                "sha256": sha(corpus_path),
            },
            "gold_mapping": {
                "filename": gold_path.name,
                "sha256": sha(gold_path),
            },
            "provenance": {
                "filename": provenance_path.name,
                "sha256": sha(provenance_path),
            },
        },
        "source_dataset_sha256": source_dataset_hashes,

        # Additional hardening metadata.
        "format_version": 1,
        "description": "Frozen FEVER sentence retrieval corpus and gold evidence mapping",
        "counts": {
            "pages": len(pages),
            "sentences": len(sentences),
            "evidence_links": len(links),
            "primary_verifier_inputs": len(primary_inputs),
            "corpus_rows": len(corpus),
            "provenance_rows": provenance_count,
            "gold_mapping_records": len(gold),
            "gold_evidence_references": summary["gold_evidence_references"],
        },
        "inputs": {
            str(path.relative_to(data_dir))
            if path != primary_path
            else primary_path.name: {
                "sha256": sha(path),
                "bytes": path.stat().st_size,
            }
            for path in input_paths
        },
        "outputs": {
            path.name: {
                "sha256": sha(path),
                "bytes": path.stat().st_size,
            }
            for path in output_paths
        },
        "acquisition_report_verified": True,
        "split_summary": split_summary,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # Read-back checks: verify counts and hashes after all output writes.
    if len(read_jsonl(provenance_path)) != len(corpus):
        fail("Read-back provenance count does not match corpus count")
    if len(read_jsonl(gold_path)) != len(gold):
        fail("Read-back gold mapping count does not match generated count")
    for path in output_paths:
        if sha(path) != manifest["outputs"][path.name]["sha256"]:
            fail(f"Output checksum changed during read-back verification: {path.name}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze the FEVER sentence retrieval corpus and gold mapping."
    )
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--adapter-dir", type=Path, default=ADAPTER)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()

    summary = run(
        data_dir=args.data_dir,
        adapter_dir=args.adapter_dir,
        out_dir=args.output_dir,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
