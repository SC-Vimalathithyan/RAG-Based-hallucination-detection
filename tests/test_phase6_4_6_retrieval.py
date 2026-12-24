
import json
from pathlib import Path

import pytest

from src.rag.fever_retrieval_evaluation import (
    DEFAULT_DATA_DIR,
    _validate_mapping,
    load_fever_evaluation_dataset,
)
from src.rag.fever_retrieval_runner import (
    load_evaluation_config,
    run_retrieval_evaluation,
)

def _write_fixture(tmp_path: Path):
    corpus_path = tmp_path / "fever_retrieval_corpus.csv"
    mapping_path = tmp_path / "fever_gold_evidence_mapping.jsonl"

    corpus_path.write_text(
        "document_id,domain,text\n"
        "DOC-1,general,James Garner starred in Maverick.\n"
        "DOC-2,general,Maverick was an American television series.\n"
        "DOC-3,general,James Garner starred in The Rockford Files.\n",
        encoding="utf-8",
    )

    rows = [
        {
            "claim_id": "CLAIM-1",
            "source_record_id": 1,
            "split": "paper_dev",
            "source_label": "SUPPORTS",
            "claim": "James Garner starred in American television series.",
            "evidence_set_index": 0,
            "evidence": [
                {"document_id": "DOC-1"},
                {"document_id": "DOC-2"},
                {"document_id": "DOC-2"},
            ],
        },
        {
            "claim_id": "CLAIM-1",
            "source_record_id": 1,
            "split": "paper_dev",
            "source_label": "SUPPORTS",
            "claim": "James Garner starred in American television series.",
            "evidence_set_index": 1,
            "evidence": [
                {"document_id": "DOC-3"},
            ],
        },
    ]

    mapping_path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )

    return tmp_path


def test_load_real_fever_dataset():
    dataset = load_fever_evaluation_dataset()

    assert len(dataset.corpus) == 40574
    assert len(dataset.claims) == 121964

    assert sum(c.split == "train" for c in dataset.claims) == 108771
    assert sum(c.split == "paper_dev" for c in dataset.claims) == 6591
    assert sum(c.split == "paper_test" for c in dataset.claims) == 6602

    assert len(dataset.corpus_ids) == len(dataset.corpus)


def test_loader_groups_alternative_evidence_sets(tmp_path):
    dataset = load_fever_evaluation_dataset(_write_fixture(tmp_path))

    assert len(dataset.claims) == 1

    claim = dataset.claims[0]

    assert claim.claim_id == "CLAIM-1"
    assert claim.split == "paper_dev"
    assert claim.label == "SUPPORTS"
    assert len(claim.alternatives) == 2

    assert claim.alternatives[0].evidence_set_index == 0
    assert claim.alternatives[1].evidence_set_index == 1


def test_duplicate_evidence_references_are_preserved(tmp_path):
    dataset = load_fever_evaluation_dataset(_write_fixture(tmp_path))

    alternative = dataset.claims[0].alternatives[0]

    assert alternative.document_ids == ("DOC-1", "DOC-2", "DOC-2")
    assert len(alternative.document_ids) == 3
    assert len(set(alternative.document_ids)) == 2


def test_missing_evidence_document_is_rejected():
    rows = [
        {
            "claim_id": "CLAIM-X",
            "claim": "Example claim",
            "split": "paper_dev",
            "source_label": "SUPPORTS",
            "evidence_set_index": 0,
            "evidence": [{"document_id": "MISSING-DOC"}],
        }
    ]

    with pytest.raises(ValueError, match="absent from corpus"):
        _validate_mapping(rows, frozenset({"DOC-1"}))


@pytest.mark.parametrize("invalid_split", ["validation", "", None])
def test_invalid_split_is_rejected(invalid_split):
    rows = [
        {
            "claim_id": "CLAIM-X",
            "claim": "Example claim",
            "split": invalid_split,
            "source_label": "SUPPORTS",
            "evidence_set_index": 0,
            "evidence": [{"document_id": "DOC-1"}],
        }
    ]

    with pytest.raises(ValueError, match="Invalid split"):
        _validate_mapping(rows, frozenset({"DOC-1"}))


@pytest.mark.parametrize("invalid_label", ["NEI", "", None])
def test_invalid_label_is_rejected(invalid_label):
    rows = [
        {
            "claim_id": "CLAIM-X",
            "claim": "Example claim",
            "split": "paper_dev",
            "source_label": invalid_label,
            "evidence_set_index": 0,
            "evidence": [{"document_id": "DOC-1"}],
        }
    ]

    with pytest.raises(ValueError, match="Invalid label"):
        _validate_mapping(rows, frozenset({"DOC-1"}))


def test_duplicate_evidence_set_index_is_rejected():
    row = {
        "claim_id": "CLAIM-X",
        "claim": "Example claim",
        "split": "paper_dev",
        "source_label": "SUPPORTS",
        "evidence_set_index": 0,
        "evidence": [{"document_id": "DOC-1"}],
    }

    with pytest.raises(ValueError, match="Duplicate evidence_set_index"):
        _validate_mapping(
            [row, row.copy()],
            frozenset({"DOC-1"}),
        )


def test_missing_data_directory_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Corpus file does not exist"):
        load_fever_evaluation_dataset(tmp_path / "missing")


def test_default_data_directory_is_frozen_phase_645():
    assert DEFAULT_DATA_DIR.name == "4_5_metadata_compatibility_final2"

def test_phase6_config_uses_development_split_only():
    config = load_evaluation_config()

    assert config["evaluation_splits"] == ["paper_dev"]


def test_paper_test_is_blocked_by_default():
    with pytest.raises(
        ValueError,
        match="paper_test is reserved for final evaluation",
    ):
        run_retrieval_evaluation(splits=["paper_test"])