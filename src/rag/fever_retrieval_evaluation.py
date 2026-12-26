
"""Load and validate the frozen FEVER retrieval evaluation dataset."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .phase6_eligibility import (
    DEFAULT_MANIFEST_DIR,
    Phase6Population,
    filter_retrieval_claims,
    load_phase6_population,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = (
    PROJECT_ROOT / "results" / "phase6" / "4_5_metadata_compatibility_final2"
)

SPLIT_ORDER = ("train", "paper_dev", "paper_test")
ALLOWED_SPLITS = set(SPLIT_ORDER)
ALLOWED_LABELS = {"SUPPORTS", "REFUTES"}
REQUIRED_CORPUS_COLUMNS = {"document_id", "domain", "text"}


@dataclass(frozen=True)
class EvidenceAlternative:
    """One complete acceptable evidence set for a claim."""

    evidence_set_index: int
    document_ids: tuple[str, ...]


@dataclass(frozen=True)
class EvaluationClaim:
    """A claim and all its acceptable evidence alternatives."""

    claim_id: str
    claim: str
    split: str
    label: str
    alternatives: tuple[EvidenceAlternative, ...]
    source_record_id: int | None = None


@dataclass
class FeverEvaluationDataset:
    """Validated corpus and claim-level evaluation records."""

    corpus: list[dict[str, str]]
    claims: list[EvaluationClaim]
    corpus_ids: frozenset[str]
    population: Phase6Population
    mapping_population_report: dict[str, dict[str, int]]


def _fail(message: str) -> None:
    raise ValueError(message)


def _read_corpus(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        _fail(f"Corpus file does not exist: {path}")

    documents: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)

        if reader.fieldnames is None:
            _fail("Corpus CSV is empty or has no header")

        missing = REQUIRED_CORPUS_COLUMNS - set(reader.fieldnames)
        if missing:
            _fail(
                "Corpus CSV is missing columns: "
                + ", ".join(sorted(missing))
            )

        for line_number, row in enumerate(reader, start=2):
            document_id = row.get("document_id")
            domain = row.get("domain")
            text = row.get("text")

            if not isinstance(document_id, str) or not document_id.strip():
                _fail(f"Invalid document_id at corpus line {line_number}")

            if document_id in seen_ids:
                _fail(f"Duplicate corpus document_id: {document_id}")

            if not isinstance(domain, str) or not domain.strip():
                _fail(f"Invalid domain at corpus line {line_number}")

            if not isinstance(text, str) or not text.strip():
                _fail(f"Invalid text at corpus line {line_number}")

            seen_ids.add(document_id)
            documents.append(
                {
                    "document_id": document_id,
                    "domain": domain,
                    "text": text,
                }
            )

    if not documents:
        _fail("Corpus contains no documents")

    return documents


def _read_mapping(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        _fail(f"Gold mapping file does not exist: {path}")

    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                _fail(f"Blank JSONL line at mapping line {line_number}")

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                _fail(
                    f"Invalid JSON at mapping line {line_number}: {exc}"
                )

            if not isinstance(row, dict):
                _fail(
                    f"Expected JSON object at mapping line {line_number}"
                )

            rows.append(row)

    if not rows:
        _fail("Gold mapping contains no records")

    return rows


def _validate_mapping(
    rows: list[dict[str, Any]],
    corpus_ids: frozenset[str],
) -> list[EvaluationClaim]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    claim_metadata: dict[str, tuple[str, str]] = {}

    for line_number, row in enumerate(rows, start=1):
        claim_id = row.get("claim_id")
        claim = row.get("claim")
        split = row.get("split")
        label = row.get("source_label")
        evidence_set_index = row.get("evidence_set_index")
        evidence = row.get("evidence")

        if not isinstance(claim_id, str) or not claim_id.strip():
            _fail(f"Invalid claim_id at mapping line {line_number}")

        if not isinstance(claim, str) or not claim.strip():
            _fail(f"Invalid claim at mapping line {line_number}")

        if split not in ALLOWED_SPLITS:
            _fail(f"Invalid split at mapping line {line_number}: {split!r}")

        if label not in ALLOWED_LABELS:
            _fail(f"Invalid label at mapping line {line_number}: {label!r}")

        if (
            not isinstance(evidence_set_index, int)
            or isinstance(evidence_set_index, bool)
            or evidence_set_index < 0
        ):
            _fail(
                f"Invalid evidence_set_index at mapping line {line_number}"
            )

        if not isinstance(evidence, list) or not evidence:
            _fail(
                f"Evidence must be a non-empty list at mapping line {line_number}"
            )

        metadata = (claim, label)
        previous = claim_metadata.get(claim_id)

        if previous is not None and previous != metadata:
            _fail(f"Inconsistent claim text or label for {claim_id}")

        claim_metadata[claim_id] = metadata

        document_ids: list[str] = []

        for item in evidence:
            if not isinstance(item, dict):
                _fail(
                    f"Invalid evidence item at mapping line {line_number}"
                )

            document_id = item.get("document_id")

            if not isinstance(document_id, str) or not document_id.strip():
                _fail(
                    f"Invalid evidence document_id at mapping line {line_number}"
                )

            if document_id not in corpus_ids:
                _fail(
                    f"Gold evidence document is absent from corpus: {document_id}"
                )

            document_ids.append(document_id)

        grouped[(split, claim_id)].append(
            {
                "claim": claim,
                "label": label,
                "source_record_id": row.get("source_record_id"),
                "evidence_set_index": evidence_set_index,
                "document_ids": tuple(document_ids),
            }
        )

    claims: list[EvaluationClaim] = []

    for (split, claim_id), alternatives in grouped.items():
        alternatives.sort(key=lambda item: item["evidence_set_index"])

        indices = [item["evidence_set_index"] for item in alternatives]
        if len(indices) != len(set(indices)):
            _fail(f"Duplicate evidence_set_index for {claim_id}")

        first = alternatives[0]
        source_record_ids = {
            item["source_record_id"]
            for item in alternatives
            if item["source_record_id"] is not None
        }
        if len(source_record_ids) > 1:
            _fail(f"Inconsistent source record ID for {claim_id}")

        claims.append(
            EvaluationClaim(
                claim_id=claim_id,
                claim=first["claim"],
                split=split,
                label=first["label"],
                alternatives=tuple(
                    EvidenceAlternative(
                        evidence_set_index=item["evidence_set_index"],
                        document_ids=item["document_ids"],
                    )
                    for item in alternatives
                ),
                source_record_id=(
                    next(iter(source_record_ids))
                    if source_record_ids
                    else None
                ),
            )
        )

    split_order = {split: index for index, split in enumerate(SPLIT_ORDER)}
    claims.sort(key=lambda item: (split_order[item.split], item.claim_id))

    return claims


def load_fever_evaluation_dataset(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    manifest_dir: str | Path = DEFAULT_MANIFEST_DIR,
) -> FeverEvaluationDataset:
    """Load the frozen dataset, then enforce Phase 6.4.3 eligibility."""

    directory = Path(data_dir)
    population = load_phase6_population(manifest_dir)

    corpus = _read_corpus(directory / "fever_retrieval_corpus.csv")
    corpus_ids = frozenset(
        document["document_id"] for document in corpus
    )

    mapping = _read_mapping(
        directory / "fever_gold_evidence_mapping.jsonl"
    )

    all_claims = _validate_mapping(mapping, corpus_ids)
    claims = filter_retrieval_claims(all_claims, population)
    mapping_population_report = {}
    for split in SPLIT_ORDER:
        split_claims = [claim for claim in all_claims if claim.split == split]
        split_retained = [claim for claim in claims if claim.split == split]
        mapping_population_report[split] = {
            "frozen_mapping_claims_before_filter": len(split_claims),
            "duplicate_claims_removed": sum(
                claim.claim_id in population.duplicate_by_id
                for claim in split_claims
            ),
            "incomplete_evidence_claims_removed": sum(
                claim.claim_id in population.incomplete_by_id
                for claim in split_claims
            ),
            "claims_after_filter": len(split_retained),
        }

    split_order = {"train": 0, "paper_dev": 1, "paper_test": 2}
    claims.sort(key=lambda item: (split_order[item.split], item.claim_id))

    return FeverEvaluationDataset(
        corpus=corpus,
        claims=claims,
        corpus_ids=corpus_ids,
        population=population,
        mapping_population_report=mapping_population_report,
    )
