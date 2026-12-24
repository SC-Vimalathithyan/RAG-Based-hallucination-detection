
import hashlib
import json
from pathlib import Path

import pytest

from scripts.phase6.freeze_fever_retrieval_corpus import (
    build,
    doc_id,
    run,
    sha,
)


def page(
    page_id="Page_A",
    page_title="Page A",
    source_archive_member="wiki-pages/wiki-001.jsonl",
):
    return {
        "page_id": page_id,
        "page_title": page_title,
        "source_archive_member": source_archive_member,
    }


def sentence(
    page_id="Page_A",
    page_title="Page A",
    sentence_id=0,
    sentence_text="A sample sentence.",
    source_archive_member="wiki-pages/wiki-001.jsonl",
):
    return {
        "page_id": page_id,
        "page_title": page_title,
        "sentence_id": sentence_id,
        "sentence_text": sentence_text,
        "source_archive_member": source_archive_member,
    }


def primary_input(
    claim_id="FEVER:1",
    claim="A sample claim.",
    source_record_id=1,
    split="train",
    source_label="SUPPORTS",
    evidence_set_index=0,
    evidence=None,
):
    if evidence is None:
        evidence = [
            {
                "evidence_document_id": doc_id("Page_A", 0),
                "page_id": "Page_A",
                "sentence_id": 0,
                "text": "A sample sentence.",
                "source_archive_member": "wiki-pages/wiki-001.jsonl",
                "source_claim_id": claim_id,
                "source_record_id": source_record_id,
                "evidence_set_index": evidence_set_index,
                "evidence_item_index": 0,
                "source_reference": [1, 2, "Page_A", 0],
            }
        ]
    return {
        "input_type": "primary_verifier",
        "claim_id": claim_id,
        "claim": claim,
        "source_record_id": source_record_id,
        "split": split,
        "source_label": source_label,
        "evidence_set_index": evidence_set_index,
        "evidence": evidence,
        "retrieval_metrics": "not_applicable_gold_evidence_supplied",
    }


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_one_sentence_creates_one_corpus_row():
    corpus, provenance, gold = build(
        [sentence()],
        [page()],
        [primary_input()],
    )

    assert len(corpus) == 1
    assert len(provenance) == 1
    assert len(gold) == 1
    assert corpus[0]["text"] == "A sample sentence."
    assert corpus[0]["domain"] == "general"


def test_document_id_is_stable():
    assert doc_id("Ireland", 10) == doc_id("Ireland", 10)


def test_document_id_encodes_page_id_safely():
    identifier = doc_id("Page with spaces/and symbols", 3)
    assert identifier.startswith("FEVER-WIKI:")
    assert identifier.endswith(":3")


def test_document_id_rejects_invalid_sentence_id():
    with pytest.raises(ValueError):
        doc_id("Page_A", True)


def test_duplicate_sentence_identity_is_rejected():
    with pytest.raises(ValueError, match="Duplicate sentence identity"):
        build(
            [sentence(), sentence(sentence_text="Different text.")],
            [page()],
            [primary_input()],
        )


def test_duplicate_page_id_is_rejected():
    with pytest.raises(ValueError, match="Duplicate page_id"):
        build(
            [sentence()],
            [page(), page(page_title="Conflicting title")],
            [primary_input()],
        )


def test_missing_page_id_is_rejected():
    bad = page()
    bad.pop("page_id")
    with pytest.raises(ValueError, match="page_id"):
        build([sentence()], [bad], [primary_input()])


def test_missing_page_title_is_rejected():
    bad = page()
    bad.pop("page_title")
    with pytest.raises(ValueError, match="page_title"):
        build([sentence()], [bad], [primary_input()])


def test_missing_page_archive_provenance_is_rejected():
    bad = page()
    bad.pop("source_archive_member")
    with pytest.raises(ValueError, match="source_archive_member"):
        build([sentence()], [bad], [primary_input()])


def test_missing_sentence_text_is_rejected():
    bad = sentence()
    bad["sentence_text"] = ""
    with pytest.raises(ValueError, match="sentence_text"):
        build([bad], [page()], [primary_input()])


def test_boolean_sentence_id_is_rejected():
    bad = sentence(sentence_id=True)
    with pytest.raises(ValueError, match="sentence_id"):
        build([bad], [page()], [primary_input()])


def test_sentence_referencing_unknown_page_is_rejected():
    with pytest.raises(ValueError, match="unknown page_id"):
        build(
            [sentence(page_id="Missing_Page")],
            [page()],
            [primary_input()],
        )


def test_sentence_page_title_mismatch_is_rejected():
    with pytest.raises(ValueError, match="page_title mismatch"):
        build(
            [sentence(page_title="Wrong title")],
            [page()],
            [primary_input()],
        )


def test_sentence_archive_member_mismatch_is_rejected():
    with pytest.raises(ValueError, match="archive-member mismatch"):
        build(
            [sentence(source_archive_member="wiki-pages/wiki-002.jsonl")],
            [page()],
            [primary_input()],
        )


def test_gold_evidence_resolves_to_frozen_sentence():
    corpus, provenance, gold = build(
        [sentence()],
        [page()],
        [primary_input()],
    )

    assert gold[0]["evidence"][0]["document_id"] == corpus[0]["document_id"]
    assert provenance[0]["document_id"] == corpus[0]["document_id"]


def test_missing_gold_sentence_fails():
    bad_input = primary_input(
        evidence=[
            {
                "evidence_document_id": doc_id("Missing_Page", 0),
                "page_id": "Missing_Page",
                "sentence_id": 0,
                "text": "Missing evidence.",
                "source_archive_member": "wiki-pages/wiki-001.jsonl",
                "source_record_id": 1,
                "evidence_set_index": 0,
                "evidence_item_index": 0,
            }
        ]
    )
    with pytest.raises(ValueError, match="missing frozen sentence"):
        build([sentence()], [page()], [bad_input])


def test_gold_evidence_text_mismatch_fails():
    bad_input = primary_input(
        evidence=[
            {
                "evidence_document_id": doc_id("Page_A", 0),
                "page_id": "Page_A",
                "sentence_id": 0,
                "text": "Altered evidence text.",
                "source_archive_member": "wiki-pages/wiki-001.jsonl",
                "source_record_id": 1,
                "evidence_set_index": 0,
                "evidence_item_index": 0,
            }
        ]
    )
    with pytest.raises(ValueError, match="text mismatch"):
        build([sentence()], [page()], [bad_input])


def test_gold_evidence_archive_member_mismatch_fails():
    bad_input = primary_input(
        evidence=[
            {
                "evidence_document_id": doc_id("Page_A", 0),
                "page_id": "Page_A",
                "sentence_id": 0,
                "text": "A sample sentence.",
                "source_archive_member": "wiki-pages/wiki-999.jsonl",
                "source_record_id": 1,
                "evidence_set_index": 0,
                "evidence_item_index": 0,
            }
        ]
    )
    with pytest.raises(ValueError, match="archive-member mismatch"):
        build([sentence()], [page()], [bad_input])


def test_gold_document_id_mismatch_fails():
    bad_input = primary_input()
    bad_input["evidence"][0]["evidence_document_id"] = "wrong-id"
    with pytest.raises(ValueError, match="document ID mismatch"):
        build([sentence()], [page()], [bad_input])


def test_evidence_item_order_is_preserved_and_checked():
    second_sentence = sentence(
        sentence_id=1,
        sentence_text="A second sentence.",
    )
    evidence = [
        primary_input()["evidence"][0],
        {
    "evidence_document_id": doc_id("Page_A", 1),
    "page_id": "Page_A",
    "sentence_id": 1,
    "text": "A second sentence.",
    "source_archive_member": "wiki-pages/wiki-001.jsonl",
    "source_record_id": 1,
    "evidence_set_index": 0,
    "evidence_item_index": 1,
    "source_reference": [1, 3, "Page_A", 1],
},
    ]
    record = primary_input(evidence=evidence)

    _, _, gold = build(
        [sentence(), second_sentence],
        [page()],
        [record],
    )
    assert [item["evidence_item_index"] for item in gold[0]["evidence"]] == [0, 1]


def test_wrong_evidence_item_index_fails():
    bad_input = primary_input()
    bad_input["evidence"][0]["evidence_item_index"] = 1
    with pytest.raises(ValueError, match="order/index mismatch"):
        build([sentence()], [page()], [bad_input])


def test_empty_primary_evidence_fails():
    bad_input = primary_input(evidence=[])
    with pytest.raises(ValueError, match="non-empty evidence list"):
        build([sentence()], [page()], [bad_input])


@pytest.mark.parametrize("split", ["invalid", "", None])
def test_invalid_split_fails(split):
    bad_input = primary_input(split=split)
    with pytest.raises(ValueError, match="split"):
        build([sentence()], [page()], [bad_input])


@pytest.mark.parametrize("label", ["NEI", "UNKNOWN", "", None])
def test_invalid_primary_label_fails(label):
    bad_input = primary_input(source_label=label)
    with pytest.raises(ValueError, match="source_label"):
        build([sentence()], [page()], [bad_input])


def test_boolean_source_record_id_fails():
    bad_input = primary_input(source_record_id=True)
    with pytest.raises(ValueError, match="source_record_id"):
        build([sentence()], [page()], [bad_input])


def test_boolean_evidence_set_index_fails():
    bad_input = primary_input(evidence_set_index=True)
    with pytest.raises(ValueError, match="evidence_set_index"):
        build([sentence()], [page()], [bad_input])


def test_duplicate_mapping_key_fails():
    first = primary_input()
    second = primary_input(claim="Another text, same key.")
    with pytest.raises(ValueError, match="Duplicate primary mapping key"):
        build([sentence()], [page()], [first, second])


def test_alternative_evidence_sets_remain_separate():
    first = primary_input(evidence_set_index=0)
    second = primary_input(evidence_set_index=1)
    second["evidence"][0]["evidence_set_index"] = 1

    _, _, gold = build([sentence()], [page()], [first, second])

    assert len(gold) == 2
    assert [row["evidence_set_index"] for row in gold] == [0, 1]


def test_shared_evidence_can_be_referenced_by_multiple_claims():
    first = primary_input(claim_id="FEVER:1", source_record_id=1)
    second = primary_input(claim_id="FEVER:2", source_record_id=2)
    second["evidence"][0]["source_record_id"] = 2
    second["evidence"][0]["source_claim_id"] = "FEVER:2"

    _, _, gold = build([sentence()], [page()], [first, second])

    assert len(gold) == 2
    assert (
    gold[0]["evidence"][0]["document_id"]
    == gold[1]["evidence"][0]["document_id"]
)

def test_deterministic_sentence_order():
    sentences = [
        sentence(page_id="Page_B", page_title="Page B"),
        sentence(page_id="Page_A", page_title="Page A", sentence_id=1),
        sentence(page_id="Page_A", page_title="Page A", sentence_id=0),
    ]
    pages = [
        page(page_id="Page_B", page_title="Page B"),
        page(page_id="Page_A", page_title="Page A"),
    ]

    corpus, provenance, _ = build(sentences, pages, [])

    assert len(corpus) == 3

    assert [
        (row["page_id"], row["sentence_id"]) for row in provenance
    ] == [
        ("Page_A", 0),
        ("Page_A", 1),
        ("Page_B", 0),
    ]


def test_mapping_order_is_deterministic_under_shuffled_inputs():
    first = primary_input(claim_id="FEVER:2", source_record_id=2)
    second = primary_input(claim_id="FEVER:1", source_record_id=1)

    _, _, gold_a = build([sentence()], [page()], [first, second])
    _, _, gold_b = build([sentence()], [page()], [second, first])

    assert gold_a == gold_b
    assert [row["source_record_id"] for row in gold_a] == [1, 2]


def test_split_and_label_are_preserved():
    record = primary_input(split="paper_dev", source_label="REFUTES")
    _, _, gold = build([sentence()], [page()], [record])

    assert gold[0]["split"] == "paper_dev"
    assert gold[0]["source_label"] == "REFUTES"


def test_empty_primary_input_list_produces_no_gold_mappings():
    corpus, provenance, gold = build([sentence()], [page()], [])

    assert len(corpus) == 1
    assert len(provenance) == 1
    assert gold == []


def test_checksum_detects_file_change(tmp_path):
    target = tmp_path / "sample.txt"
    target.write_text("first", encoding="utf-8")
    first_hash = sha(target)

    target.write_text("second", encoding="utf-8")
    second_hash = sha(target)

    assert first_hash != second_hash


def test_run_uses_custom_data_dir_and_writes_manifest(tmp_path):
    data_dir = tmp_path / "data" / "processed" / "fever"
    raw_dir = tmp_path / "data" / "raw" / "fever"
    adapter_dir = tmp_path / "adapter"
    output_dir = tmp_path / "output"

    pages = [page()]
    sentences = [sentence()]
    links = [
        {
            "evidence_item_index": 0,
            "evidence_set_index": 0,
            "example_id": "FEVER:1",
            "page_id": "Page_A",
            "recovered_sentence_text": "A sample sentence.",
            "recovery_status": "recovered",
            "sentence_id": 0,
            "source_archive_member": "wiki-pages/wiki-001.jsonl",
            "source_record_id": 1,
            "source_reference": [1, 2, "Page_A", 0],
            "split": "train",
        }
    ]
    primary = [primary_input()]

    write_jsonl(data_dir / "evidence_pages.jsonl", pages)
    write_jsonl(data_dir / "evidence_sentences.jsonl", sentences)
    write_jsonl(data_dir / "evidence_links.jsonl", links)
    write_jsonl(adapter_dir / "primary_verifier_inputs.jsonl", primary)

    raw_dir.mkdir(parents=True, exist_ok=True)

    source_files = {
        "train": ("train.jsonl", b"train source"),
        "paper_dev": ("paper_dev.jsonl", b"dev source"),
        "paper_test": ("paper_test.jsonl", b"test source"),
        "wiki_pages": ("wiki-pages.zip", b"wiki archive"),
    }

    acquisition_files = {}

    for key, (filename, content) in source_files.items():
        source_path = raw_dir / filename
        source_path.write_bytes(content)

        acquisition_files[key] = {
            "filename": filename,
            "url": f"https://example.test/{filename}",
            "size_bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }

    (data_dir / "acquisition_report.json").write_text(
        json.dumps({"files": acquisition_files}, indent=2),
        encoding="utf-8",
    )

    summary = run(
        data_dir=data_dir,
        adapter_dir=adapter_dir,
        out_dir=output_dir,
    )

    assert summary["corpus_rows"] == 1
    assert summary["provenance_rows"] == 1
    assert summary["primary_claim_alternative_mappings"] == 1

    assert (output_dir / "fever_retrieval_corpus.csv").is_file()
    assert (output_dir / "fever_retrieval_provenance.jsonl").is_file()
    assert (output_dir / "fever_gold_evidence_mapping.jsonl").is_file()
    assert (output_dir / "corpus_summary.json").is_file()
    assert (output_dir / "freeze_manifest.json").is_file()

    manifest = json.loads(
        (output_dir / "freeze_manifest.json").read_text(encoding="utf-8")
    )

    assert manifest["acquisition_report_verified"] is True
    assert manifest["outputs"]["fever_retrieval_corpus.csv"]["sha256"] == sha(
        output_dir / "fever_retrieval_corpus.csv"
    )


def test_run_rejects_acquisition_checksum_mismatch(tmp_path):
    data_dir = tmp_path / "data" / "processed" / "fever"
    raw_dir = tmp_path / "data" / "raw" / "fever"
    adapter_dir = tmp_path / "adapter"
    output_dir = tmp_path / "output"

    write_jsonl(data_dir / "evidence_pages.jsonl", [page()])
    write_jsonl(data_dir / "evidence_sentences.jsonl", [sentence()])
    write_jsonl(data_dir / "evidence_links.jsonl", [])
    write_jsonl(adapter_dir / "primary_verifier_inputs.jsonl", [primary_input()])

    raw_dir.mkdir(parents=True, exist_ok=True)

    source_files = {
        "train": ("train.jsonl", b"train source"),
        "paper_dev": ("paper_dev.jsonl", b"dev source"),
        "paper_test": ("paper_test.jsonl", b"test source"),
        "wiki_pages": ("wiki-pages.zip", b"wiki archive"),
    }

    acquisition_files = {}

    for key, (filename, content) in source_files.items():
        (raw_dir / filename).write_bytes(content)

        acquisition_files[key] = {
            "filename": filename,
            "url": f"https://example.test/{filename}",
            "size_bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }

    # Deliberately corrupt the train checksum.
    acquisition_files["train"]["sha256"] = "0" * 64

    (data_dir / "acquisition_report.json").write_text(
        json.dumps({"files": acquisition_files}, indent=2),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="checksum mismatch"):
        run(data_dir, adapter_dir, output_dir)