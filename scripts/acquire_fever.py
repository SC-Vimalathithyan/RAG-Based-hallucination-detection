"""Acquire, inspect, and normalize the official FEVER JSONL files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "fever"
PROCESSED_DIR = ROOT / "data" / "processed" / "fever"
OFFICIAL = "https://fever.ai/download/fever"
SOURCES = {
    "train": f"{OFFICIAL}/train.jsonl",
    "paper_dev": f"{OFFICIAL}/paper_dev.jsonl",
    "paper_test": f"{OFFICIAL}/paper_test.jsonl",
}
WIKI_URL = f"{OFFICIAL}/wiki-pages.zip"
LABELS = {
    "SUPPORTS": "supported",
    "REFUTES": "contradicted",
    "NOT ENOUGH INFO": "unverifiable",
}
RETRIES = 4
CHUNK_SIZE = 1024 * 1024


def iter_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                raise ValueError(f"Blank JSONL line {line_number} in {path}")
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSON at {path}:{line_number}: {exc}"
                ) from exc
            if not isinstance(value, dict):
                raise ValueError(f"JSONL record at {path}:{line_number} is not an object")
            yield line_number, value


def validate_existing(path: Path, kind: str) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        if kind == "jsonl":
            sum(1 for _ in iter_jsonl(path))
        else:
            with zipfile.ZipFile(path) as archive:
                if archive.testzip() is not None:
                    return False
        return True
    except (OSError, ValueError, zipfile.BadZipFile, RuntimeError):
        return False


def download(url: str, destination: Path, kind: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if validate_existing(destination, kind):
            print(f"Keeping existing nonempty valid file: {destination}")
            return
        raise RuntimeError(
            f"Existing file is invalid and will not be overwritten: {destination}. "
            "Move or remove it explicitly, then retry."
        )

    if kind == "zip":
        download_zip_ranges(url, destination)
        return

    temporary = destination.with_name(destination.name + ".partial")
    for attempt in range(1, RETRIES + 1):
        digest = hashlib.sha256()
        offset = temporary.stat().st_size if temporary.exists() else 0
        received = offset
        expected_total: int | None = None
        try:
            headers = {"User-Agent": "RAG-Hallucination-Detection/Phase6.2"}
            if offset:
                with temporary.open("rb") as existing:
                    for chunk in iter(lambda: existing.read(CHUNK_SIZE), b""):
                        digest.update(chunk)
                headers["Range"] = f"bytes={offset}-"
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=60) as response:
                if offset and response.status != 206:
                    raise IOError(
                        f"Server did not honor range resume at byte {offset}"
                    )
                header = response.headers.get("Content-Length")
                if header:
                    expected_total = offset + int(header)
                content_range = response.headers.get("Content-Range", "")
                if "/" in content_range:
                    expected_total = int(content_range.rsplit("/", 1)[1])
                with temporary.open("ab" if offset else "wb") as target:
                    while True:
                        chunk = response.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        target.write(chunk)
                        digest.update(chunk)
                        received += len(chunk)
            if received == 0 or (
                expected_total is not None and received != expected_total
            ):
                raise IOError(
                    f"Incomplete download: received {received} bytes; "
                    f"expected {expected_total}"
                )
            if kind == "jsonl":
                # Parse the whole file before it is moved into the raw-data path.
                sum(1 for _ in iter_jsonl(temporary))
            else:
                with zipfile.ZipFile(temporary) as archive:
                    bad_member = archive.testzip()
                    if bad_member is not None:
                        raise zipfile.BadZipFile(
                            f"Archive member failed CRC validation: {bad_member}"
                        )
            os.replace(temporary, destination)
            print(
                f"Downloaded {destination.name}: {received} bytes; "
                f"sha256={digest.hexdigest()}"
            )
            return
        except Exception as exc:
            if "Malformed JSON" in str(exc) or "CRC" in str(exc):
                temporary.unlink(missing_ok=True)
            if attempt == RETRIES:
                raise RuntimeError(
                    f"Failed to acquire {url} after {RETRIES} attempts: {exc}"
                ) from exc
            time.sleep(min(2**attempt, 15))


def download_zip_ranges(url: str, destination: Path) -> None:
    """Resume an archive prefix and fetch the remainder with checked ranges."""
    temporary = destination.with_name(destination.name + ".partial")
    parts_dir = destination.with_name(destination.name + ".parts")
    head = urllib.request.Request(
        url,
        method="HEAD",
        headers={"User-Agent": "RAG-Hallucination-Detection/Phase6.2"},
    )
    with urllib.request.urlopen(head, timeout=60) as response:
        total_size = int(response.headers["Content-Length"])
        ranges_supported = "bytes" in response.headers.get("Accept-Ranges", "")
    if not ranges_supported:
        raise RuntimeError("FEVER archive server does not advertise range support")
    prefix_size = temporary.stat().st_size if temporary.exists() else 0
    if prefix_size > total_size:
        raise RuntimeError("Existing partial archive exceeds the official file size")
    if prefix_size == total_size:
        with zipfile.ZipFile(temporary) as archive:
            bad_member = archive.testzip()
            if bad_member is not None:
                raise zipfile.BadZipFile(f"Archive member failed CRC: {bad_member}")
        os.replace(temporary, destination)
        return

    parts_dir.mkdir(parents=True, exist_ok=True)
    piece_size = 32 * 1024 * 1024
    ranges = [
        (start, min(start + piece_size, total_size) - 1)
        for start in range(prefix_size, total_size, piece_size)
    ]

    def fetch_range(index: int, start: int, end: int) -> Path:
        part = parts_dir / f"{index:05d}.part"
        for attempt in range(1, RETRIES + 1):
            part.unlink(missing_ok=True)
            try:
                request = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": "RAG-Hallucination-Detection/Phase6.2",
                        "Range": f"bytes={start}-{end}",
                    },
                )
                with urllib.request.urlopen(request, timeout=90) as response:
                    if response.status != 206:
                        raise IOError(f"Expected HTTP 206, got {response.status}")
                    expected_range = f"bytes {start}-{end}/"
                    if not response.headers.get("Content-Range", "").startswith(
                        expected_range
                    ):
                        raise IOError("Server returned an unexpected Content-Range")
                    with part.open("wb") as output:
                        while True:
                            chunk = response.read(CHUNK_SIZE)
                            if not chunk:
                                break
                            output.write(chunk)
                if part.stat().st_size != end - start + 1:
                    raise IOError("Range response was incomplete")
                return part
            except Exception:
                part.unlink(missing_ok=True)
                if attempt == RETRIES:
                    raise
                time.sleep(min(2**attempt, 15))
        raise AssertionError("unreachable")

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {
                pool.submit(fetch_range, index, start, end): index
                for index, (start, end) in enumerate(ranges)
            }
            for future in as_completed(futures):
                print(
                    f"Received archive range {futures[future] + 1}/{len(ranges)}"
                )
                future.result()

        digest = hashlib.sha256()
        if temporary.exists():
            with temporary.open("rb") as source:
                for chunk in iter(lambda: source.read(CHUNK_SIZE), b""):
                    digest.update(chunk)
        mode = "ab" if temporary.exists() else "wb"
        with temporary.open(mode) as output:
            for index in range(len(ranges)):
                part = parts_dir / f"{index:05d}.part"
                with part.open("rb") as source:
                    for chunk in iter(lambda: source.read(CHUNK_SIZE), b""):
                        output.write(chunk)
                        digest.update(chunk)
        if temporary.stat().st_size != total_size:
            raise IOError(
                f"Archive length mismatch: {temporary.stat().st_size} != {total_size}"
            )
        with zipfile.ZipFile(temporary) as archive:
            bad_member = archive.testzip()
            if bad_member is not None:
                raise zipfile.BadZipFile(f"Archive member failed CRC: {bad_member}")
        os.replace(temporary, destination)
        print(
            f"Downloaded {destination.name}: {total_size} bytes; "
            f"sha256={digest.hexdigest()}"
        )
    finally:
        shutil.rmtree(parts_dir, ignore_errors=True)


def file_metadata(path: Path, url: str) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return {
        "filename": path.name,
        "url": url,
        "size_bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def inspect_split(path: Path) -> dict[str, Any]:
    ids: list[str] = []
    label_counts: Counter[str] = Counter()
    invalid_labels = 0
    missing_claims = 0
    evidence_references = 0
    records = 0
    for _, record in iter_jsonl(path):
        records += 1
        if "id" in record and record["id"] is not None:
            ids.append(str(record["id"]))
        if not isinstance(record.get("claim"), str) or not record["claim"].strip():
            missing_claims += 1
        label = record.get("label")
        if label is None:
            invalid_labels += 1
        elif label in LABELS:
            label_counts[label] += 1
        else:
            invalid_labels += 1
        evidence = record.get("evidence")
        if isinstance(evidence, list):
            if any(
                isinstance(item, list)
                and len(item) >= 4
                and isinstance(item[2], str)
                and isinstance(item[3], int)
                for evidence_set in evidence
                if isinstance(evidence_set, list)
                for item in evidence_set
            ):
                evidence_references += 1
    counts = Counter(ids)
    return {
        "records": records,
        "unique_id_count": len(counts),
        "duplicate_id_count": sum(count - 1 for count in counts.values() if count > 1),
        "missing_claims": missing_claims,
        "missing_or_invalid_labels": invalid_labels,
        "label_distribution": {
            LABELS[key]: label_counts[key] for key in LABELS
        },
        "records_with_concrete_evidence_references": evidence_references,
        "malformed_json_lines": 0,
        "ids": set(ids),
    }


def normalize_split(source_path: Path, split: str, output_path: Path) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        # Do not replace existing normalized data without explicit user action.
        count = validate_normalized_pair(source_path, output_path, split)
        return count
    temporary = output_path.with_name(output_path.name + ".partial")
    count = 0
    with temporary.open("w", encoding="utf-8", newline="\n") as target:
        for _, record in iter_jsonl(source_path):
            source_label = record.get("label")
            label = LABELS.get(source_label) if source_label is not None else None
            normalized = {
                "example_id": f"FEVER:{record.get('id')}",
                "source_dataset": "FEVER",
                "source_record_id": record.get("id"),
                "domain": "general",
                "claim": record.get("claim"),
                "evidence_text": None,
                "label": label,
                "evidence_id": None,
                "split": split,
                "source_label": source_label,
                "source_verifiable": record.get("verifiable"),
                "evidence_sets": record.get("evidence"),
                "evidence_text_status": "unavailable_not_reconstructed",
            }
            target.write(json.dumps(normalized, ensure_ascii=False) + "\n")
            count += 1
    os.replace(temporary, output_path)
    validated_count = validate_normalized_pair(source_path, output_path, split)
    if validated_count != count:
        raise RuntimeError(f"Normalized count mismatch for {split}")
    return validated_count


def validate_normalized_pair(
    source_path: Path, normalized_path: Path, split: str
) -> int:
    expected_count = 0
    source_iter = iter_jsonl(source_path)
    normalized_iter = iter_jsonl(normalized_path)
    for source_item, normalized_item in zip(source_iter, normalized_iter):
        source = source_item[1]
        normalized = normalized_item[1]
        expected_label = LABELS.get(source.get("label"))
        if normalized.get("source_dataset") != "FEVER":
            raise ValueError(f"Invalid source_dataset in {normalized_path}")
        if normalized.get("source_record_id") != source.get("id"):
            raise ValueError(f"Source ID mismatch in {normalized_path}")
        if normalized.get("example_id") != f"FEVER:{source.get('id')}":
            raise ValueError(f"example_id mismatch in {normalized_path}")
        if normalized.get("split") != split:
            raise ValueError(f"Split mismatch in {normalized_path}")
        if normalized.get("source_label") != source.get("label"):
            raise ValueError(f"Source label not preserved in {normalized_path}")
        if normalized.get("source_verifiable") != source.get("verifiable"):
            raise ValueError(f"Source verifiable field changed in {normalized_path}")
        if normalized.get("label") != expected_label:
            raise ValueError(f"Normalized label mismatch in {normalized_path}")
        if normalized.get("evidence_sets") != source.get("evidence"):
            raise ValueError(f"Evidence references changed in {normalized_path}")
        if normalized.get("evidence_text") is not None:
            raise ValueError(f"Unreconstructed evidence text found in {normalized_path}")
        expected_count += 1
    if next(source_iter, None) is not None or next(normalized_iter, None) is not None:
        raise ValueError(f"Record count mismatch for {normalized_path}")
    return expected_count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-wiki",
        action="store_true",
        help="Acquire and normalize FEVER JSONL but do not download the Wikipedia ZIP.",
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for split, url in SOURCES.items():
        download(url, RAW_DIR / f"{split}.jsonl", "jsonl")
    wiki_path = RAW_DIR / "wiki-pages.zip"
    if not args.skip_wiki:
        download(WIKI_URL, wiki_path, "zip")

    report: dict[str, Any] = {
        "acquisition_date": datetime.now(timezone.utc).date().isoformat(),
        "source_page": "https://fever.ai/dataset/fever.html",
        "files": {},
        "splits": {},
        "overlapping_ids": {},
    }
    split_ids: dict[str, set[str]] = {}
    for split, url in SOURCES.items():
        path = RAW_DIR / f"{split}.jsonl"
        report["files"][split] = file_metadata(path, url)
        stats = inspect_split(path)
        split_ids[split] = stats.pop("ids")
        report["splits"][split] = stats
        normalized_path = PROCESSED_DIR / f"{split}.jsonl"
        normalized_count = normalize_split(path, split, normalized_path)
        if normalized_count != stats["records"]:
            raise RuntimeError(f"Normalized count mismatch for {split}")
        report["splits"][split]["normalized_records"] = normalized_count
    for left, left_ids in split_ids.items():
        for right, right_ids in split_ids.items():
            if left < right:
                report["overlapping_ids"][f"{left}:{right}"] = len(left_ids & right_ids)
    if wiki_path.exists():
        report["files"]["wiki_pages"] = file_metadata(wiki_path, WIKI_URL)
        with zipfile.ZipFile(wiki_path) as archive:
            report["wikipedia_archive"] = {
                "integrity": "passed",
                "members": len(archive.infolist()),
                "uncompressed_bytes": sum(item.file_size for item in archive.infolist()),
                "extracted": False,
            }
    report_path = PROCESSED_DIR / "acquisition_report.json"
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if report_path.exists():
        existing_report = json.loads(report_path.read_text(encoding="utf-8"))
        if existing_report != report:
            raise RuntimeError(
                f"Existing report differs and will not be overwritten: {report_path}. "
                "Move it explicitly before regenerating acquisition metadata."
            )
        print(f"Keeping matching existing report: {report_path}")
    else:
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved acquisition report: {report_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"FEVER acquisition failed: {error}", file=sys.stderr)
        raise SystemExit(1)
