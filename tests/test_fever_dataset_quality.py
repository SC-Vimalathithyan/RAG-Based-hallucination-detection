"""Fixture tests for FEVER quality and evidence-link validation."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from validate_fever_quality import audit_dataset  # noqa: E402


MEMBER = "wiki-pages/wiki-001.jsonl"
TEXT = "Recovered sentence."


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def claim(sid: int, split: str, label: str, text: str, refs=None) -> dict:
    return {
        "example_id": f"FEVER:{sid}", "source_dataset": "FEVER", "source_record_id": sid,
        "domain": "general", "claim": text, "evidence_text": None, "label": label,
        "evidence_id": None, "split": split,
        "source_label": {"supported": "SUPPORTS", "contradicted": "REFUTES", "unverifiable": "NOT ENOUGH INFO"}.get(label, "INVALID"),
        "source_verifiable": "NOT VERIFIABLE" if label == "unverifiable" else "VERIFIABLE",
        "evidence_sets": [] if refs is None else refs,
        "evidence_text_status": "unavailable_not_reconstructed",
    }


def link(row: dict, set_i: int, item_i, ref, status: str, *, text=None, member=None) -> dict:
    page_id = ref[2] if isinstance(ref, list) and len(ref) > 2 else None
    sentence_id = ref[3] if isinstance(ref, list) and len(ref) > 3 else None
    return {
        "example_id": row["example_id"], "source_record_id": row["source_record_id"],
        "split": row["split"], "evidence_set_index": set_i, "evidence_item_index": item_i,
        "source_reference": ref, "page_id": page_id, "sentence_id": sentence_id,
        "recovered_sentence_text": text,
        "source_archive_member": member if member is not None else (MEMBER if status == "recovered" else None),
        "recovery_status": status,
    }


def page_record(page_id="Page_A", *, title="Page A", member=MEMBER):
    return {"page_id": page_id, "page_title": title, "source_archive_member": member}


def sentence_record(page_id="Page_A", sentence_id=0, *, title="Page A", member=MEMBER, text=TEXT):
    return {"page_id": page_id, "page_title": title, "sentence_id": sentence_id,
            "sentence_text": text, "source_archive_member": member}


def make_dataset(root: Path, claims_by_split=None, links=None, pages=None, sentences=None) -> Path:
    root.mkdir()
    claims_by_split = claims_by_split or {}
    for split in ("train", "paper_dev", "paper_test"):
        write_jsonl(root / f"{split}.jsonl", claims_by_split.get(split, []))
    write_jsonl(root / "evidence_pages.jsonl", pages or [])
    write_jsonl(root / "evidence_sentences.jsonl", sentences or [])
    write_jsonl(root / "evidence_links.jsonl", links or [])
    return root


def recovered_fixture(tmp_path, *, link_member=MEMBER, sentence_member=MEMBER,
                      page_member=MEMBER, sentence_title="Page A", page_title="Page A",
                      ref=None, links_override=None):
    ref = ref or [10, 20, "Page_A", 0]
    row = claim(1, "train", "supported", "A claim.", [[ref]])
    evidence_link = link(row, 0, 0, ref, "recovered", text=TEXT, member=link_member)
    if links_override is not None:
        evidence_links = links_override(row, evidence_link)
    else:
        evidence_links = [evidence_link]
    root = make_dataset(
        tmp_path / "fever", {"train": [row]}, evidence_links,
        [page_record(title=page_title, member=page_member)],
        [sentence_record(title=sentence_title, member=sentence_member)],
    )
    return root, row, evidence_link


def test_complete_alternative_can_be_used_when_another_alternative_is_missing(tmp_path):
    recovered = [10, 20, "Page_A", 0]
    absent = [10, 21, "Missing_Page", 2]
    row = claim(2, "train", "supported", "A claim.", [[recovered], [absent]])
    root = make_dataset(tmp_path / "fever", {"train": [row]}, [
        link(row, 0, 0, recovered, "recovered", text=TEXT),
        link(row, 1, 0, absent, "page_not_found"),
    ], [page_record()], [sentence_record()])
    result = audit_dataset(root)
    split = result["evidence"]["per_split"]["train"]
    assert split["claims_with_at_least_one_complete_alternative_set"] == 1
    assert split["concrete_reference_claims_partially_recovered"] == 1


def test_empty_annotation_is_distinct_from_unrecovered_concrete_reference(tmp_path):
    empty_claim = claim(3, "train", "unverifiable", "Unknown.", [[[1, None, None, None]]])
    concrete_claim = claim(4, "train", "supported", "Known.", [[[1, 2, "Missing", 0]]])
    result = audit_dataset(make_dataset(tmp_path / "fever", {"train": [empty_claim, concrete_claim]}, [
        link(empty_claim, 0, 0, empty_claim["evidence_sets"][0][0], "empty_source_reference"),
        link(concrete_claim, 0, 0, concrete_claim["evidence_sets"][0][0], "page_not_found"),
    ]))
    split = result["evidence"]["per_split"]["train"]
    assert split["claims_with_empty_evidence_annotations"] == 1
    assert split["concrete_reference_claims_none_recovered"] == 1


@pytest.mark.parametrize("kwargs,error", [
    ({"link_member": "wiki-pages/wiki-wrong.jsonl"}, "link_sentence_archive_member_mismatch"),
    ({"sentence_member": "wiki-pages/wiki-sentence.jsonl"}, "sentence_page_archive_member_mismatch"),
    ({"sentence_title": "Wrong title"}, "sentence_page_title_mismatch"),
])
def test_recovered_link_provenance_mismatches_are_reported(tmp_path, kwargs, error):
    root, _, _ = recovered_fixture(tmp_path, **kwargs)
    result = audit_dataset(root)
    assert any(error in item and "example=FEVER:1:set=0:item=0" in item
               for item in result["structural_errors"])


def test_missing_evidence_link_is_reported(tmp_path):
    ref = [10, 20, "Page_A", 0]
    row = claim(5, "train", "supported", "Claim.", [[ref]])
    result = audit_dataset(make_dataset(tmp_path / "fever", {"train": [row]}, [],
                                        [page_record()], [sentence_record()]))
    assert result["evidence"]["missing_evidence_link_records"] == 1
    assert any("missing_evidence_link:example=FEVER:5:set=0:item=0" in e
               for e in result["structural_errors"])


def test_duplicate_evidence_link_is_reported(tmp_path):
    root, row, evidence_link = recovered_fixture(
        tmp_path, links_override=lambda _row, item: [item, dict(item)]
    )
    result = audit_dataset(root)
    assert any("duplicate_evidence_link:example=FEVER:1:set=0:item=0" in e
               for e in result["structural_errors"])


@pytest.mark.parametrize("set_i,item_i,error", [
    (1, 0, "missing_evidence_link:example=FEVER:1:set=0:item=0"),
    (0, 1, "missing_evidence_link:example=FEVER:1:set=0:item=0"),
])
def test_wrong_evidence_indices_create_unexpected_and_missing_link(tmp_path, set_i, item_i, error):
    root, _, item = recovered_fixture(
        tmp_path, links_override=lambda _row, original: [
            {**original, "evidence_set_index": set_i, "evidence_item_index": item_i}
        ]
    )
    result = audit_dataset(root)
    assert any(error in item for item in result["structural_errors"])
    assert any("unexpected_evidence_link:example=FEVER:1" in e for e in result["structural_errors"])


def test_source_reference_metadata_is_checked_even_when_page_and_sentence_match(tmp_path):
    root, _, _ = recovered_fixture(
        tmp_path, links_override=lambda _row, original: [
            {**original, "source_reference": [999, 888, "Page_A", 0]}
        ]
    )
    result = audit_dataset(root)
    assert any("link_source_reference_mismatch:example=FEVER:1:set=0:item=0" in e
               for e in result["structural_errors"])


@pytest.mark.parametrize("field,value,error", [
    ("example_id", "FEVER:999", "unknown_link_example"),
    ("source_record_id", 999, "link_source_record_mismatch"),
    ("split", "paper_dev", "link_split_mismatch"),
])
def test_link_claim_identity_and_split_are_checked(tmp_path, field, value, error):
    root, _, _ = recovered_fixture(
        tmp_path, links_override=lambda _row, item: [{**item, field: value}]
    )
    result = audit_dataset(root)
    assert any(error in e for e in result["structural_errors"])


def test_sentence_id_not_found_must_match_page_and_sentence_corpus(tmp_path):
    ref = [1, 2, "Page_A", 9]
    row = claim(6, "train", "supported", "Claim.", [[ref]])
    result = audit_dataset(make_dataset(tmp_path / "fever", {"train": [row]},
                                        [link(row, 0, 0, ref, "sentence_id_not_found")],
                                        [page_record()], [sentence_record()]))
    assert result["structural_validation_passed"]
    wrong = link(row, 0, 0, ref, "sentence_id_not_found")
    wrong["page_id"] = "Missing_Page"
    result = audit_dataset(make_dataset(tmp_path / "other", {"train": [row]}, [wrong],
                                        [page_record()], [sentence_record()]))
    assert any("link_page_sentence_mismatch" in e for e in result["structural_errors"])


def test_invalid_source_reference_status_matches_reconstruction_rules(tmp_path):
    ref = [1, 2, 99, -1]
    row = claim(7, "train", "supported", "Claim.", [[ref]])
    invalid = link(row, 0, 0, ref, "invalid_source_reference")
    result = audit_dataset(make_dataset(tmp_path / "fever", {"train": [row]}, [invalid]))
    assert any("invalid_source_reference:example=FEVER:7:set=0:item=0" in e
               for e in result["structural_errors"])
    wrong = {**invalid, "recovery_status": "page_not_found"}
    result = audit_dataset(make_dataset(tmp_path / "other", {"train": [row]}, [wrong]))
    assert any("recovery_status_mismatch" in e for e in result["structural_errors"])


def test_mixed_empty_and_concrete_references_are_malformed_and_not_usable(tmp_path):
    empty = [1, None, None, None]
    concrete = [2, 3, "Page_A", 0]
    row = claim(8, "train", "supported", "Claim.", [[empty, concrete]])
    result = audit_dataset(make_dataset(tmp_path / "fever", {"train": [row]}, [
        link(row, 0, 0, empty, "empty_source_reference"),
        link(row, 0, 1, concrete, "recovered", text=TEXT),
    ], [page_record()], [sentence_record()]))
    split = result["evidence"]["per_split"]["train"]
    assert split["mixed_empty_concrete_evidence_sets"] == 1
    assert split["claims_with_at_least_one_complete_alternative_set"] == 0
    assert "mixed_empty_and_concrete_evidence_sets_present" in result["quality_warnings"]


@pytest.mark.parametrize("bad_sets", [1, "bad", None, ["bad item"], [["bad ref"]]])
def test_malformed_nested_evidence_values_are_reported_without_crashing(tmp_path, bad_sets):
    row = claim(9, "train", "unverifiable", "Malformed.", bad_sets)
    row["evidence_sets"] = bad_sets
    result = audit_dataset(make_dataset(tmp_path / "fever", {"train": [row]}, []))
    assert any("invalid_evidence_sets" in e or "malformed_source_reference" in e
               or "invalid_evidence_set" in e for e in result["structural_errors"])


@pytest.mark.parametrize("set_i,item_i", [(True, 0), ("0", 0), (0, False), (0, "0")])
def test_boolean_and_string_indices_are_rejected(tmp_path, set_i, item_i):
    root, _, _ = recovered_fixture(
        tmp_path, links_override=lambda _row, item: [
            {**item, "evidence_set_index": set_i, "evidence_item_index": item_i}
        ]
    )
    result = audit_dataset(root)
    assert any("invalid_evidence_set_index" in e for e in result["structural_errors"]) if not (isinstance(set_i, int) and not isinstance(set_i, bool)) else True
    assert any("invalid_evidence_item_index" in e for e in result["structural_errors"]) if not (isinstance(item_i, int) and not isinstance(item_i, bool)) else True


def test_multilabel_duplicate_group_is_warning_not_structural_error(tmp_path):
    rows = [claim(10, "train", "supported", "Same claim."),
            claim(11, "train", "contradicted", "Same claim.")]
    result = audit_dataset(make_dataset(tmp_path / "fever", {"train": rows}, []))
    assert result["claim_text_duplicates"]["exact"]["groups_with_multiple_labels"] == 1
    assert result["structural_validation_passed"]


def test_unicode_case_normalization_is_candidate_only(tmp_path):
    rows = [claim(12, "train", "supported", "Café claim."),
            claim(13, "train", "supported", "CAFE\u0301   CLAIM.")]
    result = audit_dataset(make_dataset(tmp_path / "fever", {"train": rows}, []))
    summary = result["claim_text_duplicates"]["normalized_nfkc_casefold_whitespace"]
    assert summary["duplicate_groups"] == 1
    assert result["duplicate_analysis_policy"].startswith("Duplicate candidates are reported only")
    assert len(result["splits"]["train"]["labels"]) == 1
    assert result["splits"]["train"]["records"] == 2


def test_cross_split_affected_records_are_counted_from_actual_rows(tmp_path):
    rows = {
        "train": [claim(14, "train", "supported", "Same claim.")],
        "paper_dev": [claim(15, "paper_dev", "supported", " SAME   CLAIM. ")],
        "paper_test": [claim(16, "paper_test", "supported", "Same claim.")],
    }
    result = audit_dataset(make_dataset(tmp_path / "fever", rows, []))
    summary = result["claim_text_duplicates"]["normalized_nfkc_casefold_whitespace"]
    assert summary["cross_split_groups"] == 1
    assert summary["cross_split_affected_record_count"] == 3
    assert len(summary["cross_split_examples"][0]["records"]) == 3


def test_malformed_jsonl_is_reported_and_other_files_are_audited(tmp_path):
    root = tmp_path / "fever"
    root.mkdir()
    for split in ("paper_dev", "paper_test"):
        write_jsonl(root / f"{split}.jsonl", [])
    (root / "train.jsonl").write_text("{bad json}\n", encoding="utf-8")
    for filename in ("evidence_pages.jsonl", "evidence_sentences.jsonl", "evidence_links.jsonl"):
        write_jsonl(root / filename, [])
    result = audit_dataset(root)
    assert any("malformed_json:train.jsonl:1" in e for e in result["structural_errors"])
    assert result["evidence"]["pages"] == 0
