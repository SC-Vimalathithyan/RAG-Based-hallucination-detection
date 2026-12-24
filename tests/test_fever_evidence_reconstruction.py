import unittest

from scripts.reconstruct_fever_evidence import (
    evidence_items,
    parse_page_lines,
    resolve_evidence,
)


class FeverEvidenceReconstructionTests(unittest.TestCase):
    def test_page_lines_extract_sentence_and_exclude_entity_annotations(self):
        page = {
        "id": "Example_Page",
        "lines": (
            "0\tFirst sentence.\n"
            "1\tSecond sentence.\tEntity A\tEntity B\n"
            "2\tThird sentence without annotations.\n"
            "3\t"
        ),
    }
        self.assertEqual(
        parse_page_lines(page),
        {
            0: "First sentence.",
            1: "Second sentence.",
            2: "Third sentence without annotations.",
            3: "",
        },
    )

    def test_all_alternative_sets_and_multi_page_items_are_retained(self):
        claim = {
            "evidence_sets": [
                [[10, 20, "Page_A", 1], [10, 20, "Page_B", 4]],
                [[11, 21, "Page_A", 2]],
            ]
        }
        items = evidence_items(claim)
        self.assertEqual(
            [(item["evidence_set_index"], item["page_id"], item["sentence_id"])
             for item in items],
            [(0, "Page_A", 1), (0, "Page_B", 4), (1, "Page_A", 2)],
        )

    def test_empty_nei_reference_is_distinct_from_missing_page(self):
        items = evidence_items(
            {"evidence_sets": [[[30, None, None, None]]]}
        )
        self.assertEqual(items[0]["recovery_status"], "empty_source_reference")

    def test_links_keep_partial_recovery_and_empty_annotation_status(self):
        annotated = {
            "example_id": "FEVER:1",
            "source_record_id": 1,
            "_split": "train",
            "_evidence_items": evidence_items(
                {
                    "evidence_sets": [
                        [
                            [10, 20, "Page_A", 1],
                            [10, 20, "Page_B", 4],
                            [10, 20, "Page_A", 5],
                        ]
                    ]
                }
            ),
        }
        empty = {
            "example_id": "FEVER:2",
            "source_record_id": 2,
            "_split": "train",
            "_evidence_items": evidence_items(
                {"evidence_sets": [[[30, None, None, None]]]}
            ),
        }
        links, report = resolve_evidence(
            [annotated, empty],
            {
                ("Page_A", 1): {
                    "sentence_text": "Recovered sentence.",
                    "source_archive_member": "wiki-pages/wiki-001.jsonl",
                }
            },
            {"Page_A"},
        )
        self.assertEqual(links[0]["recovery_status"], "recovered")
        self.assertEqual(links[0]["recovered_sentence_text"], "Recovered sentence.")
        self.assertEqual(links[1]["recovery_status"], "page_not_found")
        self.assertEqual(links[2]["recovery_status"], "sentence_id_not_found")
        self.assertEqual(links[3]["recovery_status"], "empty_source_reference")
        self.assertEqual(
            report["claims_by_split"]["train"][
                "claims_with_partially_recovered_evidence"
            ],
            1,
        )
        self.assertEqual(
            report["claims_by_split"]["train"][
                "claims_with_empty_evidence_annotation"
            ],
            1,
        )
        self.assertEqual(
            report["claims_by_split"]["train"][
                "claims_with_no_recovered_evidence"
            ],
            0,
        )


if __name__ == "__main__":
    unittest.main()
