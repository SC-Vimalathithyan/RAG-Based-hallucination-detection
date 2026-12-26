from __future__ import annotations

import unittest

from scripts.phase6.build_paper_test_isolated_fever_corpus import build_isolated_data
from scripts.phase6.disposition_phase6_4_11_mismatches import build_dispositions


def _corpus_row(document_id: str, page_id: str, sentence_id: int) -> dict:
    return {
        "document_id": document_id,
        "domain": "general",
        "text": f"Sentence {document_id}.",
    }


def _provenance_row(document_id: str, page_id: str, sentence_id: int) -> dict:
    return {
        "document_id": document_id,
        "page_id": page_id,
        "page_title": page_id,
        "sentence_id": sentence_id,
        "source_archive_member": "wiki-pages/wiki-001.jsonl",
    }


def _link(
    split: str,
    document_id: str,
    page_id: str,
    sentence_id: int,
) -> dict:
    return {
        "split": split,
        "recovery_status": "recovered",
        "page_id": page_id,
        "sentence_id": sentence_id,
        "recovered_sentence_text": f"Sentence {document_id}.",
        "source_archive_member": "wiki-pages/wiki-001.jsonl",
    }


class PaperTestIsolationTests(unittest.TestCase):
    def test_excludes_test_only_and_retains_explicitly_shared_evidence(self) -> None:
        ids = [
            ("doc-train", "Train", 1),
            ("doc-dev", "Dev", 2),
            ("doc-test", "TestOnly", 3),
            ("doc-shared", "Shared", 4),
        ]
        corpus = [_corpus_row(*item) for item in ids]
        provenance = [_provenance_row(*item) for item in ids]
        links = [
            _link("train", "doc-train", "Train", 1),
            _link("paper_dev", "doc-dev", "Dev", 2),
            _link("paper_test", "doc-test", "TestOnly", 3),
            _link("train", "doc-shared", "Shared", 4),
            _link("paper_test", "doc-shared", "Shared", 4),
        ]
        mapping = [
            {
                "claim_id": "FEVER:train",
                "split": "train",
                "evidence": [{"document_id": "doc-train"}],
            },
            {
                "claim_id": "FEVER:dev",
                "split": "paper_dev",
                "evidence": [{"document_id": "doc-dev"}],
            },
            {
                "claim_id": "FEVER:test",
                "split": "paper_test",
                "evidence": [{"document_id": "doc-test"}],
            },
        ]

        filtered, filtered_provenance, memberships, filtered_mapping, summary = (
            build_isolated_data(corpus, provenance, mapping, links)
        )

        self.assertEqual(
            {row["document_id"] for row in filtered},
            {"doc-train", "doc-dev", "doc-shared"},
        )
        self.assertEqual(
            {row["document_id"] for row in filtered_provenance},
            {"doc-train", "doc-dev", "doc-shared"},
        )
        shared = next(row for row in memberships if row["document_id"] == "doc-shared")
        self.assertEqual(shared["source_splits"], ["paper_test", "train"])
        self.assertTrue(shared["also_paper_test_linked"])
        self.assertEqual(
            {row["claim_id"] for row in filtered_mapping},
            {"FEVER:train", "FEVER:dev"},
        )
        self.assertEqual(summary["excluded_paper_test_only_rows"], 1)
        self.assertEqual(summary["retained_rows_also_linked_to_paper_test"], 1)
        self.assertFalse(summary["strictly_paper_test_unlinked"])

    def test_rejects_non_test_mapping_to_test_only_document(self) -> None:
        corpus = [_corpus_row("doc-test", "TestOnly", 3)]
        provenance = [_provenance_row("doc-test", "TestOnly", 3)]
        links = [_link("paper_test", "doc-test", "TestOnly", 3)]
        mapping = [
            {
                "claim_id": "FEVER:dev",
                "split": "paper_dev",
                "evidence": [{"document_id": "doc-test"}],
            }
        ]
        with self.assertRaisesRegex(ValueError, "references excluded evidence"):
            build_isolated_data(corpus, provenance, mapping, links)


def _target_source(claim_id: str, source_text: str, page_id: str, sentence_id: int):
    return {
        "claim_id": claim_id,
        "source_record_id": int(claim_id.split(":")[1]),
        "split": "paper_dev",
        "input_type": "primary_verifier",
        "evidence_set_index": 0,
        "evidence": [
            {
                "evidence_document_id": f"FEVER-WIKI:{page_id}:{sentence_id}",
                "page_id": page_id,
                "sentence_id": sentence_id,
                "text": source_text,
                "source_archive_member": "wiki-pages/source.jsonl",
                "source_reference": [1, 2, page_id, sentence_id],
            }
        ],
    }


def _prior_audit(claim_ids: list[str]) -> list[dict]:
    return [
        {
            "claim_id": claim_id,
            "evidence_set_index": 0,
            "source_record_id": int(claim_id.split(":")[1]),
            "split": "paper_dev",
            "match_status": "passage_text_mismatch",
        }
        for claim_id in claim_ids
    ]


class Phase6411MismatchDispositionTests(unittest.TestCase):
    def test_both_saved_mismatches_are_exact_source_segments(self) -> None:
        cases = [
            (
                "FEVER:209093",
                "Stadium_Arcadium",
                1,
                "The album was released on May 9 , 2006 , on Warner Bros. .",
                "The album was released on May 9 , 2006 , on Warner Bros.",
            ),
            (
                "FEVER:65790",
                "Randy_Savage",
                4,
                "He was recognizable by wrestling fans for his distinctively deep and raspy voice , "
                "his flamboyant ring attire , intensity exhibited in and out of the ring , using "
                "`` Pomp and Circumstance '' as his entrance music , and his signature catch phrase , "
                "`` Oooh yeah ! ''",
                "He was recognizable by wrestling fans for his distinctively deep and raspy voice , "
                "his flamboyant ring attire , intensity exhibited in and out of the ring , using "
                "`` Pomp and Circumstance '' as his entrance music , and his signature catch phrase , "
                "`` Oooh yeah !",
            ),
        ]
        sources = []
        diagnostics = []
        links = []
        for claim_id, page_id, sentence_id, source_text, diagnostic_text in cases:
            source = _target_source(claim_id, source_text, page_id, sentence_id)
            sources.append(source)
            diagnostics.append(
                {
                    "claim_id": claim_id,
                    "evidence_set_index": 0,
                    "passages": [
                        {
                            "source_document_id": source["evidence"][0][
                                "evidence_document_id"
                            ],
                            "text": diagnostic_text,
                        }
                    ],
                }
            )
            links.append(
                {
                    "split": "paper_dev",
                    "example_id": claim_id,
                    "evidence_set_index": 0,
                    "evidence_item_index": 0,
                    "recovery_status": "recovered",
                    "page_id": page_id,
                    "sentence_id": sentence_id,
                    "recovered_sentence_text": source_text,
                    "source_archive_member": "wiki-pages/source.jsonl",
                    "source_reference": [1, 2, page_id, sentence_id],
                }
            )

        results = build_dispositions(
            diagnostics,
            sources,
            links,
            _prior_audit([claim_id for claim_id, *_ in cases]),
        )

        self.assertEqual(len(results), 2)
        for result in results:
            self.assertEqual(
                result["disposition"],
                "explained_non_exact_phase4_sentence_segment",
            )
            self.assertFalse(result["full_source_text_exact_match"])
            self.assertFalse(result["correction_applied"])
            self.assertIsNone(result["corrected_text"])
            self.assertIn(
                result["original_diagnostic_text"],
                result["phase4_segmented_texts"],
            )

    def test_rejects_a_diagnostic_that_is_not_an_exact_segment(self) -> None:
        claim_id = "FEVER:209093"
        source = _target_source(
            claim_id,
            "The album was released on May 9 , 2006 , on Warner Bros. .",
            "Stadium_Arcadium",
            1,
        )
        diagnostic = {
            "claim_id": claim_id,
            "evidence_set_index": 0,
            "passages": [
                {
                    "source_document_id": source["evidence"][0][
                        "evidence_document_id"
                    ],
                    "text": "The album was released on May 9 , 2006 , on Warner Bros",
                }
            ],
        }
        link = {
            "split": "paper_dev",
            "example_id": claim_id,
            "evidence_set_index": 0,
            "evidence_item_index": 0,
            "recovery_status": "recovered",
            "page_id": "Stadium_Arcadium",
            "sentence_id": 1,
            "recovered_sentence_text": source["evidence"][0]["text"],
            "source_archive_member": "wiki-pages/source.jsonl",
            "source_reference": source["evidence"][0]["source_reference"],
        }
        other_id = "FEVER:65790"
        other_text = (
            "He was recognizable by wrestling fans for his distinctively deep "
            "and raspy voice , his flamboyant ring attire , intensity exhibited "
            "in and out of the ring , using `` Pomp and Circumstance '' as his "
            "entrance music , and his signature catch phrase , `` Oooh yeah ! ''"
        )
        other_source = _target_source(
            other_id, other_text, "Randy_Savage", 4
        )
        other_diagnostic = {
            "claim_id": other_id,
            "evidence_set_index": 0,
            "passages": [
                {
                    "source_document_id": other_source["evidence"][0][
                        "evidence_document_id"
                    ],
                    "text": (
                        "He was recognizable by wrestling fans for his "
                        "distinctively deep and raspy voice , his flamboyant "
                        "ring attire , intensity exhibited in and out of the "
                        "ring , using `` Pomp and Circumstance '' as his "
                        "entrance music , and his signature catch phrase , "
                        "`` Oooh yeah !"
                    ),
                }
            ],
        }
        other_link = {
            "split": "paper_dev",
            "example_id": other_id,
            "evidence_set_index": 0,
            "evidence_item_index": 0,
            "recovery_status": "recovered",
            "page_id": "Randy_Savage",
            "sentence_id": 4,
            "recovered_sentence_text": other_text,
            "source_archive_member": "wiki-pages/source.jsonl",
            "source_reference": other_source["evidence"][0]["source_reference"],
        }
        with self.assertRaisesRegex(ValueError, "not an exact Phase 4 segment"):
            build_dispositions(
                [diagnostic, other_diagnostic],
                [source, other_source],
                [link, other_link],
                _prior_audit([claim_id, other_id]),
            )


if __name__ == "__main__":
    unittest.main()
