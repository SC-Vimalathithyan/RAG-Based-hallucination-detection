"""Synthetic, model-free tests for Phase 6.4.13 end-to-end evaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

import scripts.phase6.run_fever_end_to_end_evaluation as end_to_end_runner
from src.rag.fever_rag_evaluation import (
    GoldEvaluationRecord,
    RuntimeClaim,
    checkpoint_path_for_output,
    load_runtime_claims,
    load_prediction_checkpoint,
    mark_prediction_checkpoint_complete,
    retrieve_and_verify,
    run_checkpointed_predictions,
    score_predictions,
    validate_checkpoint_output_directory,
    write_prediction_checkpoint,
    write_evaluation_outputs,
)


class FakeRetriever:
    def __init__(self, passages: list[dict[str, Any]]) -> None:
        self.passages = passages
        self.queries: list[str] = []
        self.requested_top_k: list[int] = []

    def retrieve(self, query: str, top_k: int) -> list[dict[str, Any]]:
        self.queries.append(query)
        self.requested_top_k.append(top_k)
        return self.passages


class FakeCombinedVerifier:
    def __init__(
        self,
        verdict: str = "supported",
        *,
        conflict: bool = False,
    ) -> None:
        self.verdict = verdict
        self.conflict = conflict
        self.received_claims: list[str] = []
        self.received_contexts: list[list[dict[str, Any]]] = []

    def verify_answer(
        self,
        answer: str,
        retrieved_contexts: list[dict[str, Any]],
        claims: list[str],
    ) -> list[dict[str, Any]]:
        self.received_claims.append(answer)
        self.received_contexts.append(retrieved_contexts)
        verdict = "unverifiable" if self.conflict else self.verdict
        return [
            {
                "final_verdict": verdict,
                "phase4_result": {
                    "verdict": verdict,
                    "evidence_conflict": self.conflict,
                    "verification_reason": "synthetic result",
                    "semantic_similarity": 0.8,
                    "sentence_semantic_similarity": 0.8,
                    "max_entailment_score": 0.8,
                    "max_contradiction_score": 0.1,
                    "max_neutral_score": 0.1,
                    "nli_evidence_scores": [
                        {
                            "document_id": "DOC-1_sentence_1",
                            "source_document_id": "DOC-1",
                            "sentence_index": 1,
                            "entailment_score": 0.8,
                            "contradiction_score": 0.1,
                            "neutral_score": 0.1,
                        }
                    ],
                    "sentence_semantic_evidence_scores": [],
                    "evidence_used": [],
                },
                "baseline_result": {"prediction": "supported"},
            }
        ]


def _passage(document_id: str, text: str, score: float) -> dict[str, Any]:
    return {
        "rank": 1,
        "document_id": document_id,
        "domain": "general",
        "text": text,
        "retrieval_score": score,
    }


def _prediction(
    claim_id: str,
    claim: str,
    gold_label: str,
    alternatives: tuple[tuple[str, ...], ...],
    retrieved: list[dict[str, Any]],
    prediction: str,
    conflict: bool = False,
) -> tuple[dict[str, Any], GoldEvaluationRecord]:
    return (
        {
            "claim_id": claim_id,
            "claim": claim,
            "split": "paper_dev",
            "prediction": prediction,
            "evidence_conflict": conflict,
            "verification_reason": "synthetic",
            "verifier_scores": {
                "max_entailment_score": 0.8,
                "max_contradiction_score": 0.1,
                "max_neutral_score": 0.1,
                "nli_evidence_scores": [],
            },
            "retrieved_passages": retrieved,
        },
        GoldEvaluationRecord(
            claim_id=claim_id,
            source_record_id=int(claim_id.split(":")[1]),
            split="paper_dev",
            source_label=gold_label,
            alternatives=alternatives,
        ),
    )


def _checkpoint_claims(count: int = 4) -> list[RuntimeClaim]:
    return [
        RuntimeClaim(
            claim_id=f"FEVER:{index}",
            claim=f"Synthetic claim {index}.",
            split="paper_dev",
        )
        for index in range(1, count + 1)
    ]


def _checkpoint_metadata(
    claims: list[RuntimeClaim],
) -> dict[str, Any]:
    return {
        "split": "paper_dev",
        "retriever": "embedding",
        "retrieval_top_k": 5,
        "verifier_top_k": 5,
        "claim_count": len(claims),
        "ordered_claim_ids": [claim.claim_id for claim in claims],
        "runtime_population_sha256": "runtime-population-hash",
        "corpus_sha256": "corpus-hash",
        "provenance_sha256": "provenance-hash",
        "gold_mapping_path": "synthetic/gold-mapping.jsonl",
        "gold_mapping_sha256": "mapping-hash",
        "retrieval_config_path": "synthetic/retrieval-config.json",
        "retrieval_config_sha256": "retrieval-config-hash",
        "phase4_config_path": "synthetic/phase4-config.json",
        "phase4_config_sha256": "phase4-config-hash",
        "manifest_sha256": {"synthetic-manifest.json": "manifest-hash"},
        "model_identifiers": {
            "retrieval_embedding": {
                "model_id": "synthetic-embedding",
                "revision": "embedding-revision-a",
            },
            "verifier_embedding": {
                "model_id": "synthetic-verifier-embedding",
                "revision": "verifier-embedding-revision-a",
            },
            "verifier_nli": {
                "model_id": "synthetic-nli",
                "revision": "nli-revision-a",
            },
            "baseline_model": "synthetic/baseline",
            "baseline_model_sha256": "baseline-model-hash",
        },
        "checkpoint_schema_version": 2,
    }


def _checkpoint_result(
    claim: RuntimeClaim,
    *,
    retrieved: bool = True,
) -> dict[str, Any]:
    verifier_scores: dict[str, Any] = {
        "max_entailment_score": 0.8,
        "max_contradiction_score": 0.1,
        "max_neutral_score": 0.1,
        "nli_evidence_scores": [],
        "semantic_evidence_scores": [],
        "baseline_result": None,
    }
    if retrieved:
        verifier_scores.update(
            {
                "semantic_similarity": 0.8,
                "sentence_semantic_similarity": 0.8,
                "evidence_used": [],
            }
        )
    return {
        "prediction": "supported",
        "evidence_conflict": False,
        "verification_reason": "synthetic verifier result",
        "verifier_scores": verifier_scores,
        "retrieved_passages": (
            [
                {
                    "rank": 1,
                    "document_id": "DOC-1",
                    "text": "Retrieved evidence.",
                    "retrieval_score": 0.9,
                    "domain": "general",
                }
            ]
            if retrieved
            else []
        ),
    }


def _saved_prediction(claim: RuntimeClaim) -> dict[str, Any]:
    return {
        "claim_id": claim.claim_id,
        "claim": claim.claim,
        "split": claim.split,
        **_checkpoint_result(claim),
    }


def _completed_checkpoint(tmp_path, claims=None):
    claims = claims or _checkpoint_claims(1)
    output_dir = tmp_path / "completed"
    checkpoint = checkpoint_path_for_output(output_dir)
    metadata = _checkpoint_metadata(claims)
    predictions = [_saved_prediction(claim) for claim in claims]
    write_prediction_checkpoint(checkpoint, metadata, claims, predictions)
    write_evaluation_outputs(
        output_dir,
        [{"claim_id": claim.claim_id} for claim in claims],
        {"synthetic": True},
        checkpointed_run=True,
    )
    mark_prediction_checkpoint_complete(
        checkpoint,
        metadata,
        claims,
        predictions,
        output_dir=output_dir,
    )
    return output_dir, checkpoint, metadata, claims


def test_retriever_and_verifier_receive_only_runtime_fields():
    retriever = FakeRetriever(
        [
            _passage("DOC-1", "Retrieved sentence.", 0.75),
            _passage("DOC-2", "Second retrieved sentence.", 0.5),
        ]
    )
    verifier = FakeCombinedVerifier()
    runtime_claim = RuntimeClaim(
        claim_id="FEVER:10",
        claim="A claim submitted to retrieval and verification.",
        split="paper_dev",
    )

    result = retrieve_and_verify(
        runtime_claim.claim,
        retriever,
        verifier,
        retrieval_top_k=5,
        verifier_top_k=3,
    )

    assert retriever.queries == [runtime_claim.claim]
    assert verifier.received_claims == [runtime_claim.claim]
    assert verifier.received_contexts == [
        [
            {"document_id": "DOC-1", "text": "Retrieved sentence."},
            {"document_id": "DOC-2", "text": "Second retrieved sentence."},
        ]
    ]
    assert set(verifier.received_contexts[0][0]) == {"document_id", "text"}
    assert result["retrieved_passages"][0]["rank"] == 1
    assert result["retrieved_passages"][0]["retrieval_score"] == 0.75
    assert set(vars(runtime_claim)) == {"claim_id", "claim", "split"}


def test_fresh_checkpoint_creation_and_periodic_updates(tmp_path, monkeypatch):
    claims = _checkpoint_claims(5)
    checkpoint = checkpoint_path_for_output(tmp_path / "embedding_k5")
    seen: list[str] = []
    saved_counts: list[int] = []
    original_write = write_prediction_checkpoint

    def tracking_write(
        checkpoint_path,
        metadata,
        runtime_claims,
        predictions,
        *,
        complete=False,
    ):
        saved_counts.append(len(predictions))
        original_write(
            checkpoint_path,
            metadata,
            runtime_claims,
            predictions,
            complete=complete,
        )

    monkeypatch.setattr(
        "src.rag.fever_rag_evaluation.write_prediction_checkpoint",
        tracking_write,
    )

    def predict(claim: RuntimeClaim) -> dict[str, Any]:
        seen.append(claim.claim_id)
        if claim.claim_id == "FEVER:5":
            raise RuntimeError("synthetic interruption")
        return _checkpoint_result(claim)

    with pytest.raises(RuntimeError, match="synthetic interruption"):
        run_checkpointed_predictions(
            claims,
            predict,
            checkpoint_path=checkpoint,
            metadata=_checkpoint_metadata(claims),
            checkpoint_interval=2,
        )

    saved, complete = load_prediction_checkpoint(
        checkpoint,
        _checkpoint_metadata(claims),
        claims,
    )
    assert checkpoint.is_file()
    assert [row["claim_id"] for row in saved] == [
        "FEVER:1",
        "FEVER:2",
        "FEVER:3",
        "FEVER:4",
    ]
    assert not complete
    assert saved_counts == [0, 2, 4]
    assert seen == [
        "FEVER:1",
        "FEVER:2",
        "FEVER:3",
        "FEVER:4",
        "FEVER:5",
    ]


def test_resume_skips_completed_claims_and_preserves_claim_order(tmp_path):
    claims = _checkpoint_claims()
    checkpoint = checkpoint_path_for_output(tmp_path / "embedding_k5")
    metadata = _checkpoint_metadata(claims)
    first_calls: list[str] = []

    def interrupted_predict(claim: RuntimeClaim) -> dict[str, Any]:
        first_calls.append(claim.claim_id)
        if claim.claim_id == "FEVER:3":
            raise RuntimeError("stop after checkpoint")
        return _checkpoint_result(claim)

    with pytest.raises(RuntimeError, match="stop after checkpoint"):
        run_checkpointed_predictions(
            claims,
            interrupted_predict,
            checkpoint_path=checkpoint,
            metadata=metadata,
            checkpoint_interval=2,
        )

    resumed_calls: list[str] = []
    predictions = run_checkpointed_predictions(
        claims,
        lambda claim: (
            resumed_calls.append(claim.claim_id)
            or _checkpoint_result(claim)
        ),
        checkpoint_path=checkpoint,
        metadata=metadata,
        checkpoint_interval=2,
        resume=True,
    )

    assert first_calls == ["FEVER:1", "FEVER:2", "FEVER:3"]
    assert resumed_calls == ["FEVER:3", "FEVER:4"]
    assert [row["claim_id"] for row in predictions] == [
        claim.claim_id for claim in claims
    ]


def test_checkpoint_metadata_mismatch_is_rejected(tmp_path):
    claims = _checkpoint_claims(1)
    checkpoint = checkpoint_path_for_output(tmp_path / "embedding_k5")
    metadata = _checkpoint_metadata(claims)
    write_prediction_checkpoint(
        checkpoint,
        metadata,
        claims,
        [{"claim_id": "FEVER:1", "claim": claims[0].claim,
          "split": "paper_dev", **_checkpoint_result(claims[0])}],
    )

    incompatible = {**metadata, "corpus_sha256": "different-corpus"}
    with pytest.raises(ValueError, match="metadata does not match"):
        load_prediction_checkpoint(checkpoint, incompatible, claims)


def test_model_revision_mismatch_is_rejected(tmp_path):
    claims = _checkpoint_claims(1)
    checkpoint = checkpoint_path_for_output(tmp_path / "embedding_k5")
    metadata = _checkpoint_metadata(claims)
    write_prediction_checkpoint(
        checkpoint,
        metadata,
        claims,
        [_saved_prediction(claims[0])],
    )
    incompatible = json.loads(json.dumps(metadata))
    incompatible["model_identifiers"]["verifier_nli"]["revision"] = (
        "different-immutable-revision"
    )

    with pytest.raises(ValueError, match="metadata does not match"):
        load_prediction_checkpoint(checkpoint, incompatible, claims)


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("prediction", "contradicted"),
        ("retrieved_passages", [
            {
                "rank": 1,
                "document_id": "DOC-1",
                "text": "Altered passage.",
                "retrieval_score": 0.9,
                "domain": "general",
            }
        ]),
    ],
)
def test_prediction_content_tampering_is_rejected(
    tmp_path,
    field,
    replacement,
):
    claims = _checkpoint_claims(1)
    checkpoint = checkpoint_path_for_output(tmp_path / "embedding_k5")
    metadata = _checkpoint_metadata(claims)
    write_prediction_checkpoint(
        checkpoint,
        metadata,
        claims,
        [_saved_prediction(claims[0])],
    )
    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
    payload["predictions"][0][field] = replacement
    checkpoint.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="prediction-content SHA-256 mismatch"):
        load_prediction_checkpoint(checkpoint, metadata, claims)


def test_reordered_prediction_content_is_rejected(tmp_path):
    claims = _checkpoint_claims(2)
    checkpoint = checkpoint_path_for_output(tmp_path / "embedding_k5")
    metadata = _checkpoint_metadata(claims)
    predictions = [_saved_prediction(claim) for claim in claims]
    write_prediction_checkpoint(checkpoint, metadata, claims, predictions)
    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
    payload["predictions"].reverse()
    checkpoint.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="ordered runtime claim"):
        load_prediction_checkpoint(checkpoint, metadata, claims)


def test_valid_prediction_digest_is_accepted(tmp_path):
    claims = _checkpoint_claims(1)
    checkpoint = checkpoint_path_for_output(tmp_path / "embedding_k5")
    metadata = _checkpoint_metadata(claims)
    predictions = [_saved_prediction(claims[0])]
    write_prediction_checkpoint(checkpoint, metadata, claims, predictions)

    saved, complete = load_prediction_checkpoint(checkpoint, metadata, claims)

    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
    canonical = json.dumps(
        predictions,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    assert payload["predictions_sha256"] == hashlib.sha256(canonical).hexdigest()
    assert saved == predictions
    assert not complete


def test_corrupted_checkpoint_is_rejected(tmp_path):
    claims = _checkpoint_claims(1)
    checkpoint = checkpoint_path_for_output(tmp_path / "embedding_k5")
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text("{ invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid or unreadable checkpoint"):
        load_prediction_checkpoint(
            checkpoint,
            _checkpoint_metadata(claims),
            claims,
        )


@pytest.mark.parametrize(
    ("records", "completed_count", "message"),
    [
        (
            ["duplicate", "duplicate"],
            2,
            "Duplicate checkpoint claim record",
        ),
        (["unexpected"], 1, "Unexpected checkpoint claim record"),
        (["FEVER:1"], 2, "completed prediction count is invalid"),
        (
            ["FEVER:2", "FEVER:1"],
            2,
            "does not match the ordered runtime claim",
        ),
    ],
)
def test_invalid_checkpoint_claim_sequences_are_rejected(
    tmp_path,
    records,
    completed_count,
    message,
):
    claims = _checkpoint_claims(2)
    checkpoint = checkpoint_path_for_output(tmp_path / "embedding_k5")
    rows = []
    for record_id in records:
        claim = claims[0]
        row = {
            "claim_id": claim.claim_id,
            "claim": claim.claim,
            "split": claim.split,
            **_checkpoint_result(claim),
        }
        if record_id == "unexpected":
            row["claim_id"] = "FEVER:999"
        elif record_id.startswith("FEVER:"):
            row["claim_id"] = record_id
            row["claim"] = claims[int(record_id.split(":")[1]) - 1].claim
        rows.append(row)
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "metadata": _checkpoint_metadata(claims),
                "completed_count": completed_count,
                "complete": False,
                "predictions": rows,
                "predictions_sha256": "0" * 64,
                "completed_output_hashes": None,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        load_prediction_checkpoint(
            checkpoint,
            _checkpoint_metadata(claims),
            claims,
        )


def test_atomic_checkpoint_write_preserves_previous_valid_checkpoint(
    tmp_path,
    monkeypatch,
):
    claims = _checkpoint_claims(1)
    checkpoint = checkpoint_path_for_output(tmp_path / "embedding_k5")
    metadata = _checkpoint_metadata(claims)
    write_prediction_checkpoint(checkpoint, metadata, claims, [])

    def fail_replace(source, destination):
        raise OSError("synthetic replace failure")

    monkeypatch.setattr(
        "src.rag.fever_rag_evaluation.os.replace",
        fail_replace,
    )
    with pytest.raises(OSError, match="synthetic replace failure"):
        write_prediction_checkpoint(
            checkpoint,
            metadata,
            claims,
            [
                {
                    "claim_id": "FEVER:1",
                    "claim": claims[0].claim,
                    "split": "paper_dev",
                    **_checkpoint_result(claims[0]),
                }
            ],
        )

    saved, complete = load_prediction_checkpoint(
        checkpoint,
        metadata,
        claims,
    )
    assert saved == []
    assert not complete
    assert not list(checkpoint.parent.glob("*.tmp"))
    assert not list(checkpoint.parent.glob(".*.tmp"))


def test_resumed_and_uninterrupted_final_outputs_are_equivalent(tmp_path):
    claims = _checkpoint_claims(2)
    metadata = _checkpoint_metadata(claims)
    uninterrupted_checkpoint = checkpoint_path_for_output(
        tmp_path / "uninterrupted"
    )
    resumed_checkpoint = checkpoint_path_for_output(tmp_path / "resumed")

    uninterrupted_predictions = run_checkpointed_predictions(
        claims,
        lambda claim: _checkpoint_result(
            claim,
            retrieved=claim.claim_id == "FEVER:1",
        ),
        checkpoint_path=uninterrupted_checkpoint,
        metadata=metadata,
        checkpoint_interval=1,
    )

    def stop_after_first(claim: RuntimeClaim) -> dict[str, Any]:
        if claim.claim_id == "FEVER:2":
            raise RuntimeError("synthetic interruption")
        return _checkpoint_result(claim)

    with pytest.raises(RuntimeError, match="synthetic interruption"):
        run_checkpointed_predictions(
            claims,
            stop_after_first,
            checkpoint_path=resumed_checkpoint,
            metadata=metadata,
            checkpoint_interval=1,
        )
    resumed_predictions = run_checkpointed_predictions(
        claims,
        lambda claim: _checkpoint_result(
            claim,
            retrieved=claim.claim_id == "FEVER:1",
        ),
        checkpoint_path=resumed_checkpoint,
        metadata=metadata,
        checkpoint_interval=1,
        resume=True,
    )

    gold_records = [
        GoldEvaluationRecord(
            claim_id="FEVER:1",
            source_record_id=1,
            split="paper_dev",
            source_label="SUPPORTS",
            alternatives=(("DOC-1",),),
        ),
        GoldEvaluationRecord(
            claim_id="FEVER:2",
            source_record_id=2,
            split="paper_dev",
            source_label="NOT ENOUGH INFO",
            alternatives=(),
        ),
    ]
    provenance = {
        "DOC-1": {
            "page_id": "Page",
            "page_title": "Page",
            "sentence_id": 1,
            "source_archive_member": "wiki.jsonl",
        }
    }
    uninterrupted_rows, uninterrupted_summary = score_predictions(
        uninterrupted_predictions,
        gold_records,
        provenance,
        verifier_top_k=5,
    )
    resumed_rows, resumed_summary = score_predictions(
        resumed_predictions,
        gold_records,
        provenance,
        verifier_top_k=5,
    )
    write_evaluation_outputs(
        tmp_path / "uninterrupted",
        uninterrupted_rows,
        uninterrupted_summary,
        checkpointed_run=True,
    )
    write_evaluation_outputs(
        tmp_path / "resumed",
        resumed_rows,
        resumed_summary,
        checkpointed_run=True,
    )

    for filename in (
        "per_claim_predictions.jsonl",
        "evaluation_summary.json",
    ):
        assert (
            (tmp_path / "uninterrupted" / filename).read_bytes()
            == (tmp_path / "resumed" / filename).read_bytes()
        )
    mark_prediction_checkpoint_complete(
        resumed_checkpoint,
        metadata,
        claims,
        resumed_predictions,
        output_dir=tmp_path / "resumed",
    )
    _, completed = load_prediction_checkpoint(
        resumed_checkpoint,
        metadata,
        claims,
    )
    assert completed
    validate_checkpoint_output_directory(tmp_path / "resumed")
    with pytest.raises(FileExistsError, match="already complete"):
        run_checkpointed_predictions(
            claims,
            lambda claim: pytest.fail("completed checkpoint was reprocessed"),
            checkpoint_path=resumed_checkpoint,
            metadata=metadata,
            resume=True,
        )


def test_valid_completed_output_hashes_are_accepted(tmp_path):
    output_dir, checkpoint, metadata, claims = _completed_checkpoint(tmp_path)

    predictions, complete = load_prediction_checkpoint(
        checkpoint,
        metadata,
        claims,
    )

    assert complete
    assert len(predictions) == len(claims)
    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert set(payload["completed_output_hashes"]) == {
        "per_claim_predictions.jsonl",
        "evaluation_summary.json",
    }
    assert all(
        len(digest) == 64
        for digest in payload["completed_output_hashes"].values()
    )
    assert output_dir.is_dir()


def test_missing_completed_output_is_rejected(tmp_path):
    output_dir, checkpoint, metadata, claims = _completed_checkpoint(tmp_path)
    (output_dir / "evaluation_summary.json").unlink()

    with pytest.raises(FileNotFoundError, match="Completed evaluation output"):
        load_prediction_checkpoint(checkpoint, metadata, claims)


def test_modified_completed_output_is_rejected(tmp_path):
    output_dir, checkpoint, metadata, claims = _completed_checkpoint(tmp_path)
    (output_dir / "evaluation_summary.json").write_text(
        '{"modified":true}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="output hash mismatch"):
        load_prediction_checkpoint(checkpoint, metadata, claims)


def test_gold_mapping_is_loaded_and_hashed_from_the_same_path(
    tmp_path,
    monkeypatch,
):
    mapping_path = tmp_path / "fever_gold_evidence_mapping.jsonl"
    mapping_bytes = b'{"claim_id":"FEVER:1"}\n'
    mapping_path.write_bytes(mapping_bytes)
    loaded_from: list[Path] = []

    def fake_load_gold_evaluation_records(
        *,
        data_dir,
        manifest_dir,
        split,
    ):
        loaded_from.append(Path(data_dir) / mapping_path.name)
        assert split == "paper_dev"
        return []

    monkeypatch.setattr(
        end_to_end_runner,
        "load_gold_evaluation_records",
        fake_load_gold_evaluation_records,
    )

    gold_records, mapping_sha256 = (
        end_to_end_runner._load_gold_records_and_hash(
            mapping_path,
            tmp_path,
            "paper_dev",
        )
    )

    assert gold_records == []
    assert loaded_from == [mapping_path.resolve()]
    assert mapping_sha256 == end_to_end_runner._sha256(mapping_path)


def test_missing_gold_mapping_fails_with_selected_corpus_path(tmp_path):
    with pytest.raises(
        FileNotFoundError,
        match="Gold evidence mapping required for scoring",
    ):
        end_to_end_runner._resolve_gold_mapping_path(tmp_path)


def test_sentence_passages_from_same_page_keep_distinct_document_ids():
    passage_ids = ("FEVER-WIKI:Page:1", "FEVER-WIKI:Page:2")
    retrieved = [
        _passage(passage_ids[0], "First sentence.", 0.9),
        _passage(passage_ids[1], "Second sentence.", 0.8),
    ]
    prediction, gold = _prediction(
        "FEVER:12",
        "Claim supported by two sentences.",
        "SUPPORTS",
        (passage_ids,),
        retrieved,
        "supported",
    )
    provenance = {
        passage_ids[0]: {
            "page_id": "Page",
            "page_title": "Page",
            "sentence_id": 1,
            "source_archive_member": "wiki.jsonl",
        },
        passage_ids[1]: {
            "page_id": "Page",
            "page_title": "Page",
            "sentence_id": 2,
            "source_archive_member": "wiki.jsonl",
        },
    }

    rows, _ = score_predictions(
        [prediction],
        [gold],
        provenance,
        verifier_top_k=5,
    )

    evidence = rows[0]["retrieved_evidence"]
    assert [item["document_id"] for item in evidence] == list(passage_ids)
    assert [item["sentence_id"] for item in evidence] == [1, 2]


def test_runtime_claim_loader_projects_manifest_rows_without_gold_fields(
    tmp_path,
):
    primary = [
        {
            "example_id": "FEVER:1",
            "source_record_id": 1,
            "split": "paper_dev",
            "source_label": "SUPPORTS",
            "claim": "Eligible claim.",
            "evidence_sets": [[[1, 2, "Page", 0]]],
        },
        {
            "example_id": "FEVER:2",
            "source_record_id": 2,
            "split": "paper_dev",
            "source_label": "REFUTES",
            "claim": "Duplicate claim.",
            "evidence_sets": [[[2, 3, "Duplicate", 0]]],
        },
    ]
    nei = [
        {
            "example_id": "FEVER:3",
            "source_record_id": 3,
            "split": "paper_dev",
            "source_label": "NOT ENOUGH INFO",
            "claim": "NEI claim.",
            "evidence_sets": [],
        }
    ]
    for name, records in (
        ("primary_verifier_eligible.json", primary),
        ("nei_verifier_only_eligible.json", nei),
        (
            "duplicate_claim_exclusions.json",
            [
                {
                    "excluded_example_id": "FEVER:2",
                    "excluded_source_record_id": 2,
                    "original_split": "paper_dev",
                }
            ],
        ),
    ):
        (tmp_path / name).write_text(
            json.dumps({"schema_version": 1, "records": records}),
            encoding="utf-8",
        )

    runtime_claims = load_runtime_claims("paper_dev", tmp_path)

    assert runtime_claims == [
        RuntimeClaim("FEVER:1", "Eligible claim.", "paper_dev"),
        RuntimeClaim("FEVER:3", "NEI claim.", "paper_dev"),
    ]
    assert not hasattr(runtime_claims[0], "source_label")
    assert not hasattr(runtime_claims[0], "evidence_sets")
    assert set(vars(runtime_claims[0])) == {"claim_id", "claim", "split"}


def test_no_usable_retrieval_returns_unverifiable_without_verifier_call():
    retriever = FakeRetriever([_passage("DOC-1", "  ", 0.6)])
    verifier = FakeCombinedVerifier()

    result = retrieve_and_verify(
        "Claim without usable context.",
        retriever,
        verifier,
        retrieval_top_k=5,
        verifier_top_k=5,
    )

    assert result["prediction"] == "unverifiable"
    assert result["retrieved_passages"] == []
    assert verifier.received_contexts == []


def test_conflicting_evidence_policy_is_preserved():
    verifier = FakeCombinedVerifier(conflict=True)
    result = retrieve_and_verify(
        "Claim with conflicting evidence.",
        FakeRetriever([_passage("DOC-1", "Retrieved passage.", 0.8)]),
        verifier,
        retrieval_top_k=5,
        verifier_top_k=5,
    )

    assert result["prediction"] == "unverifiable"
    assert result["evidence_conflict"] is True
    assert result["verifier_scores"]["max_entailment_score"] == 0.8


def test_alternative_hit_requires_one_whole_complete_set_and_keeps_provenance():
    retrieved = [
        {
            "rank": 1,
            "document_id": "DOC-1",
            "text": "Retrieved evidence.",
            "retrieval_score": 0.9,
            "domain": "general",
        },
        {
            "rank": 2,
            "document_id": "DOC-3",
            "text": "Alternative evidence.",
            "retrieval_score": 0.7,
            "domain": "general",
        },
    ]
    prediction, gold = _prediction(
        "FEVER:11",
        "Claim",
        "REFUTES",
        (("DOC-1", "DOC-2"), ("DOC-3",)),
        retrieved,
        "contradicted",
    )
    provenance = {
        "DOC-1": {
            "page_id": "Page one",
            "page_title": "Page one",
            "sentence_id": 1,
            "source_archive_member": "wiki-001.jsonl",
        },
        "DOC-3": {
            "page_id": "Page three",
            "page_title": "Page three",
            "sentence_id": 3,
            "source_archive_member": "wiki-003.jsonl",
        },
    }

    rows, summary = score_predictions(
        [prediction],
        [gold],
        provenance,
        verifier_top_k=5,
    )

    assert rows[0]["retrieval_hit_at_verifier_k"] is True
    assert rows[0]["retrieval_metrics"]["evidence_set_coverage@5"] == 1
    assert rows[0]["retrieved_evidence"][1]["page_id"] == "Page three"
    assert rows[0]["retrieved_evidence"][1]["rank"] == 2
    assert summary["retrieval"]["retrieval_hit_count"] == 1


def test_retrieval_miss_and_verifier_error_are_reported_separately():
    prediction_a, gold_a = _prediction(
        "FEVER:21",
        "Supported claim",
        "SUPPORTS",
        (("GOLD-1", "GOLD-2"),),
        [_passage("GOLD-1", "Partial evidence.", 0.6)],
        "supported",
    )
    prediction_b, gold_b = _prediction(
        "FEVER:22",
        "Refuted claim",
        "REFUTES",
        (("GOLD-3",),),
        [_passage("GOLD-3", "Complete evidence.", 0.9)],
        "supported",
    )
    prediction_c, gold_c = _prediction(
        "FEVER:23",
        "NEI claim",
        "NOT ENOUGH INFO",
        (),
        [],
        "unverifiable",
    )
    provenance = {
        document_id: {
            "page_id": document_id,
            "page_title": document_id,
            "sentence_id": 0,
            "source_archive_member": "wiki.jsonl",
        }
        for document_id in ("GOLD-1", "GOLD-3")
    }

    rows, summary = score_predictions(
        [prediction_a, prediction_b, prediction_c],
        [gold_a, gold_b, gold_c],
        provenance,
        verifier_top_k=5,
    )

    assert summary["retrieval"]["retrieval_miss_count_at_verifier_k"] == 1
    assert summary["verification"]["classification_error_count"] == 1
    assert summary["verification"]["verifier_errors_after_retrieval_hit"] == 1
    assert summary["joint"]["incorrect_predictions_after_retrieval_miss"] == 0
    assert summary["verification"]["unverifiable_rate"] == pytest.approx(1 / 3)
    assert summary["verification"]["verification_coverage"] == pytest.approx(2 / 3)
    assert len(summary["verification"]["classification"]["confusion_matrix"]) == 3


def test_retrieval_miss_and_wrong_prediction_are_both_counted():
    prediction, gold = _prediction(
        "FEVER:31",
        "Claim",
        "REFUTES",
        (("GOLD-1",),),
        [_passage("OTHER", "Unrelated retrieved evidence.", 0.7)],
        "supported",
    )
    provenance = {
        "OTHER": {
            "page_id": "Other",
            "page_title": "Other",
            "sentence_id": 0,
            "source_archive_member": "wiki.jsonl",
        }
    }
    _, summary = score_predictions(
        [prediction], [gold], provenance, verifier_top_k=5
    )

    assert summary["joint"]["retrieval_misses"] == 1
    assert summary["joint"]["incorrect_predictions_after_retrieval_miss"] == 1
    assert summary["joint"]["verifier_errors_after_retrieval_hit"] == 0


def test_gold_population_mismatch_fails_closed():
    prediction, gold = _prediction(
        "FEVER:41",
        "Claim",
        "SUPPORTS",
        (("DOC-1",),),
        [],
        "unverifiable",
    )
    with pytest.raises(ValueError, match="populations differ"):
        score_predictions(
            [prediction],
            [gold, GoldEvaluationRecord(
                "FEVER:42", 42, "paper_dev", "REFUTES", (("DOC-2",),)
            )],
            {},
            verifier_top_k=5,
        )
