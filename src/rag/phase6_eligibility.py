"""Authoritative Phase 6.4.3 population and exclusion manifest handling."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST_DIR = PROJECT_ROOT / "results" / "phase6" / "4"
DEFAULT_VERSIONED_OUTPUT_DIR = (
    PROJECT_ROOT / "results" / "phase6" / "4_12_population_enforced_v1"
)

_MANIFEST_NAMES = {
    "primary": "primary_verifier_eligible.json",
    "nei": "nei_verifier_only_eligible.json",
    "incomplete": "incomplete_evidence_exclusions.json",
    "duplicate": "duplicate_claim_exclusions.json",
}
_SPLITS = {"train", "paper_dev", "paper_test"}
_PRIMARY_LABELS = {"SUPPORTS", "REFUTES"}
_NEI_LABEL = "NOT ENOUGH INFO"


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required Phase 6 manifest not found: {path}")

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in Phase 6 manifest: {path}") from exc

    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError(
            f"Unsupported Phase 6 manifest schema in {path}; expected schema_version=1"
        )
    records = payload.get("records")
    if not isinstance(records, list) or any(
        not isinstance(record, dict) for record in records
    ):
        raise ValueError(f"Manifest records must be a list of objects: {path}")
    return records


def _validate_source_record(
    record: dict[str, Any],
    *,
    manifest_name: str,
) -> tuple[str, int, str, str]:
    example_id = record.get("example_id")
    source_record_id = record.get("source_record_id")
    split = record.get("split")
    source_label = record.get("source_label")

    if not isinstance(example_id, str) or not example_id:
        raise ValueError(f"Invalid example_id in {manifest_name}")
    if (
        not isinstance(source_record_id, int)
        or isinstance(source_record_id, bool)
        or source_record_id < 0
        or example_id != f"FEVER:{source_record_id}"
    ):
        raise ValueError(
            f"Inconsistent source identity in {manifest_name}: {example_id!r}"
        )
    if split not in _SPLITS:
        raise ValueError(f"Invalid split in {manifest_name}: {split!r}")
    if not isinstance(source_label, str):
        raise ValueError(f"Invalid source label in {manifest_name}: {example_id}")
    if not isinstance(record.get("claim"), str) or not record["claim"].strip():
        raise ValueError(f"Invalid claim text in {manifest_name}: {example_id}")
    return example_id, source_record_id, split, source_label


@dataclass(frozen=True)
class Phase6Population:
    """Validated manifests and derived split populations."""

    primary_by_id: dict[str, dict[str, Any]]
    nei_by_id: dict[str, dict[str, Any]]
    incomplete_by_id: dict[str, dict[str, Any]]
    duplicate_by_id: dict[str, dict[str, Any]]

    def primary_records(
        self,
        split: str,
        *,
        include_duplicates: bool = False,
    ) -> list[dict[str, Any]]:
        return [
            record
            for example_id, record in self.primary_by_id.items()
            if record["split"] == split
            and (include_duplicates or example_id not in self.duplicate_by_id)
        ]

    def nei_records(
        self,
        split: str,
        *,
        include_duplicates: bool = False,
    ) -> list[dict[str, Any]]:
        return [
            record
            for example_id, record in self.nei_by_id.items()
            if record["split"] == split
            and (include_duplicates or example_id not in self.duplicate_by_id)
        ]

    def incomplete_records(self, split: str) -> list[dict[str, Any]]:
        return [
            record
            for record in self.incomplete_by_id.values()
            if record["split"] == split
        ]

    def duplicate_records(self, split: str) -> list[dict[str, Any]]:
        return [
            record
            for record in self.duplicate_by_id.values()
            if record["original_split"] == split
        ]

    def counts_for_split(self, split: str) -> dict[str, int]:
        primary_all = self.primary_records(split, include_duplicates=True)
        primary_retained = self.primary_records(split)
        nei_all = self.nei_records(split, include_duplicates=True)
        nei_retained = self.nei_records(split)
        return {
            "primary_manifest_eligible_claims": len(primary_all),
            "primary_duplicate_excluded_claims": len(primary_all)
            - len(primary_retained),
            "primary_evaluation_claims": len(primary_retained),
            "nei_manifest_eligible_claims": len(nei_all),
            "nei_duplicate_excluded_claims": len(nei_all) - len(nei_retained),
            "nei_verifier_only_claims": len(nei_retained),
            "nei_retrieval_not_applicable_claims": len(nei_retained),
            "incomplete_evidence_excluded_claims": len(
                self.incomplete_records(split)
            ),
            "duplicate_exclusions_in_split": len(self.duplicate_records(split)),
        }


def load_phase6_population(
    manifest_dir: str | Path = DEFAULT_MANIFEST_DIR,
) -> Phase6Population:
    """Load, validate, and join the four authoritative schema-v1 manifests."""
    directory = Path(manifest_dir)
    manifests = {
        key: _read_manifest(directory / name)
        for key, name in _MANIFEST_NAMES.items()
    }

    primary_by_id: dict[str, dict[str, Any]] = {}
    nei_by_id: dict[str, dict[str, Any]] = {}
    incomplete_by_id: dict[str, dict[str, Any]] = {}

    for key, target in (
        ("primary", primary_by_id),
        ("nei", nei_by_id),
        ("incomplete", incomplete_by_id),
    ):
        manifest_name = _MANIFEST_NAMES[key]
        for record in manifests[key]:
            example_id, _, _, label = _validate_source_record(
                record, manifest_name=manifest_name
            )
            if example_id in target:
                raise ValueError(
                    f"Duplicate {key} manifest identity: {example_id}"
                )
            if key == "primary":
                evidence_sets = record.get("evidence_sets")
                classifications = record.get("set_classifications")
                if (
                    label not in _PRIMARY_LABELS
                    or not isinstance(evidence_sets, list)
                    or not evidence_sets
                    or not isinstance(classifications, list)
                    or len(classifications) != len(evidence_sets)
                    or any(value != "complete" for value in classifications)
                ):
                    raise ValueError(
                        f"Invalid primary-eligible record: {example_id}"
                    )
            elif key == "nei":
                if (
                    label != _NEI_LABEL
                    or record.get("evidence_sets") != []
                    or record.get("retrieval_recall") != "not_applicable"
                    or record.get("evidence_coverage") != "not_applicable"
                ):
                    raise ValueError(f"Invalid NEI manifest record: {example_id}")
            elif (
                label not in _PRIMARY_LABELS
                or not isinstance(record.get("exclusion_reason"), str)
                or not record["exclusion_reason"]
            ):
                raise ValueError(
                    f"Invalid incomplete-evidence exclusion: {example_id}"
                )
            target[example_id] = record

    overlap = (
        set(primary_by_id) & set(nei_by_id)
        | set(primary_by_id) & set(incomplete_by_id)
        | set(nei_by_id) & set(incomplete_by_id)
    )
    if overlap:
        raise ValueError(
            "Eligibility categories overlap: " + ", ".join(sorted(overlap)[:10])
        )

    duplicate_by_id: dict[str, dict[str, Any]] = {}
    category_by_id = {
        **primary_by_id,
        **nei_by_id,
        **incomplete_by_id,
    }
    for record in manifests["duplicate"]:
        example_id = record.get("excluded_example_id")
        source_record_id = record.get("excluded_source_record_id")
        split = record.get("original_split")
        if (
            not isinstance(example_id, str)
            or not isinstance(source_record_id, int)
            or isinstance(source_record_id, bool)
            or example_id != f"FEVER:{source_record_id}"
            or split not in _SPLITS
            or example_id in duplicate_by_id
        ):
            raise ValueError(
                f"Invalid or duplicate exclusion identity in "
                f"{_MANIFEST_NAMES['duplicate']}: {example_id!r}"
            )

        excluded_source = category_by_id.get(example_id)
        if excluded_source is None or (
            excluded_source.get("source_record_id") != source_record_id
            or excluded_source.get("split") != split
            or excluded_source.get("source_label") != record.get("original_label")
        ):
            raise ValueError(
                f"Duplicate exclusion does not match eligible/excluded source "
                f"record: {example_id}"
            )

        retained_id = record.get("retained_example_id")
        retained_source_id = record.get("retained_source_record_id")
        retained_split = record.get("retained_split")
        retained_source = category_by_id.get(retained_id)
        if (
            not isinstance(retained_id, str)
            or not isinstance(retained_source_id, int)
            or isinstance(retained_source_id, bool)
            or retained_source is None
            or retained_source.get("source_record_id") != retained_source_id
            or retained_source.get("split") != retained_split
        ):
            raise ValueError(
                f"Duplicate exclusion retained identity is invalid: {example_id}"
            )
        duplicate_by_id[example_id] = record

    return Phase6Population(
        primary_by_id=primary_by_id,
        nei_by_id=nei_by_id,
        incomplete_by_id=incomplete_by_id,
        duplicate_by_id=duplicate_by_id,
    )


def filter_retrieval_claims(
    claims: list[Any],
    population: Phase6Population,
) -> list[Any]:
    """Validate a frozen gold mapping against eligibility, then drop duplicates."""
    claims_by_id: dict[str, Any] = {}
    for claim in claims:
        claim_id = getattr(claim, "claim_id", None)
        if not isinstance(claim_id, str) or claim_id in claims_by_id:
            raise ValueError(f"Missing or duplicate frozen mapping ID: {claim_id!r}")
        claims_by_id[claim_id] = claim

    expected_ids = set(population.primary_by_id)
    incomplete_ids = set(population.incomplete_by_id)
    mapped_ids = set(claims_by_id)
    unexpected_ids = mapped_ids - expected_ids - incomplete_ids
    missing_ids = expected_ids - mapped_ids
    if unexpected_ids or missing_ids:
        raise ValueError(
            "Frozen mapping does not match the primary eligibility manifest. "
            f"Missing: {sorted(missing_ids)[:10]}; "
            f"unexpected: {sorted(unexpected_ids)[:10]}"
        )

    for claim_id, claim in claims_by_id.items():
        manifest_record = population.primary_by_id.get(claim_id)
        if manifest_record is None:
            manifest_record = population.incomplete_by_id[claim_id]
        alternatives = getattr(claim, "alternatives", None)
        if (
            getattr(claim, "claim", None) != manifest_record["claim"]
            or getattr(claim, "split", None) != manifest_record["split"]
            or getattr(claim, "label", None) != manifest_record["source_label"]
            or getattr(claim, "source_record_id", None)
            != manifest_record["source_record_id"]
            or not isinstance(alternatives, (list, tuple))
        ):
            raise ValueError(f"Frozen mapping identity mismatch for {claim_id}")

        if claim_id in population.incomplete_by_id:
            continue

        expected_indices = list(range(len(manifest_record["evidence_sets"])))
        actual_indices = [
            getattr(alternative, "evidence_set_index", None)
            for alternative in alternatives
        ]
        if actual_indices != expected_indices:
            raise ValueError(f"Evidence alternatives differ from manifest for {claim_id}")
        for index, alternative in enumerate(alternatives):
            document_ids = getattr(alternative, "document_ids", None)
            if (
                not isinstance(document_ids, (list, tuple))
                or not document_ids
                or len(document_ids) != len(manifest_record["evidence_sets"][index])
            ):
                raise ValueError(
                    f"Evidence references differ from manifest for {claim_id}, "
                    f"set {index}"
                )

    return [
        claim
        for claim in claims
        if claim.claim_id not in population.duplicate_by_id
        and claim.claim_id not in population.incomplete_by_id
    ]


def _assert_input_identity(
    row: dict[str, Any],
    manifest_record: dict[str, Any],
    *,
    row_number: int,
) -> None:
    identity_fields = (
        ("claim_id", "example_id"),
        ("source_record_id", "source_record_id"),
        ("split", "split"),
        ("source_label", "source_label"),
        ("claim", "claim"),
    )
    for input_key, manifest_key in identity_fields:
        if row.get(input_key) != manifest_record.get(manifest_key):
            raise ValueError(
                f"Verifier input identity mismatch at row {row_number}: "
                f"{input_key}"
            )


def filter_verifier_evaluation_inputs(
    primary_rows: list[dict[str, Any]],
    nei_rows: list[dict[str, Any]],
    population: Phase6Population,
    split: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Filter verifier-only inputs, retaining approved gold evidence verbatim."""
    if split not in _SPLITS:
        raise ValueError(f"Unsupported verifier evaluation split: {split}")

    expected_primary = {
        record["example_id"]: record for record in population.primary_records(split)
    }
    expected_nei = {
        record["example_id"]: record for record in population.nei_records(split)
    }
    retained_primary: list[dict[str, Any]] = []
    retained_nei: list[dict[str, Any]] = []
    seen_alternatives: dict[str, set[int]] = {}
    seen_nei: set[str] = set()
    excluded_duplicate_alternatives = 0
    excluded_incomplete_alternatives = 0
    excluded_nei_duplicates = 0

    for row_number, row in enumerate(primary_rows, start=1):
        if row.get("input_type") != "primary_verifier":
            raise ValueError(
                f"Unexpected primary verifier input type at row {row_number}"
            )
        if row.get("split") != split:
            raise ValueError(
                f"Unexpected verifier split at row {row_number}: "
                f"{row.get('split')!r}"
            )
        example_id = row.get("claim_id")
        source_record = (
            population.primary_by_id.get(example_id)
            or population.incomplete_by_id.get(example_id)
        )
        if source_record is None:
            raise ValueError(
                f"Unmanifested primary verifier input at row {row_number}: "
                f"{example_id!r}"
            )
        _assert_input_identity(row, source_record, row_number=row_number)

        if example_id in population.duplicate_by_id:
            excluded_duplicate_alternatives += 1
            continue
        if example_id in population.incomplete_by_id:
            excluded_incomplete_alternatives += 1
            continue
        if row.get("retrieval_metrics") != (
            "not_applicable_gold_evidence_supplied"
        ):
            raise ValueError(
                f"Primary verifier input does not declare gold-evidence "
                f"evaluation at row {row_number}"
            )

        set_index = row.get("evidence_set_index")
        evidence_sets = source_record["evidence_sets"]
        if (
            not isinstance(set_index, int)
            or isinstance(set_index, bool)
            or set_index < 0
            or set_index >= len(evidence_sets)
        ):
            raise ValueError(
                f"Invalid evidence_set_index at verifier input row {row_number}"
            )
        if set_index in seen_alternatives.setdefault(example_id, set()):
            raise ValueError(
                f"Duplicate verifier alternative input for {example_id}, "
                f"set {set_index}"
            )

        evidence = row.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            raise ValueError(
                f"Missing gold evidence in verifier-only input row {row_number}"
            )
        actual_references = [item.get("source_reference") for item in evidence]
        if actual_references != evidence_sets[set_index]:
            raise ValueError(
                f"Gold evidence alternative differs from manifest at row "
                f"{row_number}"
            )
        for item_index, item in enumerate(evidence):
            if (
                item.get("source_record_id") != source_record["source_record_id"]
                or item.get("source_claim_id") != example_id
                or item.get("evidence_set_index") != set_index
                or item.get("evidence_item_index") != item_index
            ):
                raise ValueError(
                    f"Gold evidence provenance mismatch at row {row_number}"
                )
        seen_alternatives[example_id].add(set_index)
        retained_primary.append(row)

    expected_sets = {
        example_id: set(range(len(record["evidence_sets"])))
        for example_id, record in expected_primary.items()
    }
    if seen_alternatives != expected_sets:
        missing_or_extra = sorted(
            set(expected_sets) ^ set(seen_alternatives)
        )
        bad_sets = sorted(
            example_id
            for example_id in set(expected_sets) & set(seen_alternatives)
            if expected_sets[example_id] != seen_alternatives[example_id]
        )
        raise ValueError(
            "Verifier primary inputs do not cover the approved alternatives; "
            f"claim differences={missing_or_extra[:10]}, "
            f"set differences={bad_sets[:10]}"
        )

    for row_number, row in enumerate(nei_rows, start=1):
        if row.get("input_type") != "nei_verifier_only":
            raise ValueError(f"Unexpected NEI verifier input type at row {row_number}")
        if row.get("split") != split:
            raise ValueError(
                f"Unexpected NEI verifier split at row {row_number}: "
                f"{row.get('split')!r}"
            )
        example_id = row.get("claim_id")
        source_record = population.nei_by_id.get(example_id)
        if source_record is None:
            raise ValueError(
                f"Unmanifested NEI verifier input at row {row_number}: "
                f"{example_id!r}"
            )
        _assert_input_identity(row, source_record, row_number=row_number)
        if example_id in population.duplicate_by_id:
            excluded_nei_duplicates += 1
            continue
        if row.get("evidence") != []:
            raise ValueError(
                f"NEI verifier input must not contain evidence: {example_id}"
            )
        if (
            row.get("retrieval_recall") != "not_applicable"
            or row.get("evidence_coverage") != "not_applicable"
        ):
            raise ValueError(
                f"NEI retrieval metrics must be not_applicable: {example_id}"
            )
        if example_id in seen_nei:
            raise ValueError(f"Duplicate NEI verifier input: {example_id}")
        seen_nei.add(example_id)
        retained_nei.append(row)

    if seen_nei != set(expected_nei):
        raise ValueError(
            "NEI verifier inputs do not match the approved population; "
            f"missing={sorted(set(expected_nei) - seen_nei)[:10]}, "
            f"unexpected={sorted(seen_nei - set(expected_nei))[:10]}"
        )

    return retained_primary, retained_nei, {
        "split": split,
        "primary_manifest_eligible_claims": len(
            population.primary_records(split, include_duplicates=True)
        ),
        "primary_duplicate_excluded_claims": sum(
            record["original_split"] == split
            and record["excluded_example_id"] in population.primary_by_id
            for record in population.duplicate_by_id.values()
        ),
        "primary_evaluation_claims": len(expected_primary),
        "primary_alternative_inputs_before_filter": (
            len(primary_rows)
        ),
        "primary_alternative_inputs_evaluated": len(retained_primary),
        "duplicate_excluded_primary_alternative_inputs": (
            excluded_duplicate_alternatives
        ),
        "incomplete_evidence_excluded_claims": len(
            population.incomplete_records(split)
        ),
        "incomplete_evidence_input_alternatives_excluded": (
            excluded_incomplete_alternatives
        ),
        "nei_manifest_eligible_claims": len(
            population.nei_records(split, include_duplicates=True)
        ),
        "nei_duplicate_excluded_claims": excluded_nei_duplicates,
        "nei_verifier_only_claims_evaluated": len(retained_nei),
        "duplicate_exclusions_in_split": len(
            population.duplicate_records(split)
        ),
    }


def filter_saved_claim_rows(
    saved_rows: dict[str, dict[str, Any]],
    expected_ids: set[str],
    population: Phase6Population,
    split: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Drop only explicitly manifested exclusions from saved rankings."""
    if split not in _SPLITS:
        raise ValueError(f"Unsupported ranking split: {split}")

    approved_ids = {
        record["example_id"] for record in population.primary_records(split)
    }
    if expected_ids != approved_ids:
        raise ValueError(
            "Saved-ranking expected IDs do not match the approved primary "
            f"population for {split}"
        )

    missing = expected_ids - set(saved_rows)
    excluded_ids = set(saved_rows) - expected_ids
    allowed_excluded: set[str] = set()
    duplicate_excluded = 0
    incomplete_excluded = 0

    for example_id in excluded_ids:
        row = saved_rows[example_id]
        duplicate = population.duplicate_by_id.get(example_id)
        incomplete = population.incomplete_by_id.get(example_id)
        if duplicate is not None and duplicate["original_split"] == split:
            if (
                row.get("split") != split
                or row.get("label") != duplicate["original_label"]
            ):
                raise ValueError(
                    f"Saved duplicate ranking identity mismatch: {example_id}"
                )
            allowed_excluded.add(example_id)
            duplicate_excluded += 1
        elif incomplete is not None and incomplete["split"] == split:
            if (
                row.get("split") != split
                or row.get("label") != incomplete["source_label"]
            ):
                raise ValueError(
                    f"Saved incomplete ranking identity mismatch: {example_id}"
                )
            allowed_excluded.add(example_id)
            incomplete_excluded += 1

    unapproved = excluded_ids - allowed_excluded
    if missing or unapproved:
        raise ValueError(
            "Saved ranking population mismatch. "
            f"Missing eligible examples: {sorted(missing)[:10]}; "
            f"unapproved examples: {sorted(unapproved)[:10]}"
        )

    for example_id in expected_ids:
        row = saved_rows[example_id]
        if row.get("split") != split:
            raise ValueError(
                f"Unexpected split in saved ranking for {example_id}: "
                f"{row.get('split')}"
            )
        eligible_record = population.primary_by_id.get(example_id)
        if eligible_record is None or row.get("label") != eligible_record["source_label"]:
            raise ValueError(
                f"Saved ranking label mismatch for approved claim {example_id}"
            )

    retained = {
        example_id: saved_rows[example_id] for example_id in sorted(expected_ids)
    }
    return retained, {
        "saved_ranking_rows_before_filter": len(saved_rows),
        "eligible_ranking_rows_evaluated": len(retained),
        "duplicate_exclusion_rows_removed": duplicate_excluded,
        "incomplete_exclusion_rows_removed": incomplete_excluded,
    }
