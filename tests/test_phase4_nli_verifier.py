import unittest

import numpy as np

from src.rag.nli_verifier import NLIVerifier


class FakeTokenizer:
    def __call__(self, premise, hypothesis, **kwargs):
        return {"premise": premise, "hypothesis": hypothesis}


class FakeOutput:
    def __init__(self, logits):
        self.logits = np.asarray([logits], dtype=np.float32)


class FakeModel:
    # Deliberately nonstandard order verifies id2label-based mapping.
    config = type(
        "Config",
        (),
        {"id2label": {0: "neutral", 1: "contradiction", 2: "entailment"}},
    )()

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self

    def __call__(self, **inputs):
        text = inputs["premise"].lower()
        if "supports" in text:
            return FakeOutput([0.0, 0.0, 4.0])
        if "opposes" in text:
            return FakeOutput([0.0, 4.0, 0.0])
        return FakeOutput([4.0, 0.0, 0.0])


def make_verifier():
    return NLIVerifier(
        tokenizer=FakeTokenizer(),
        model=FakeModel(),
        confidence_thresholds={"entailment": 0.75, "contradiction": 0.75},
    )


class NLIVerifierTests(unittest.TestCase):
    def test_label_mapping_and_probabilities(self):
        verifier = make_verifier()
        result = verifier.verify(
            "The claim.", [{"document_id": "d1", "text": "This supports claim."}]
        )
        self.assertEqual(result["verdict"], "supported")
        self.assertGreater(result["max_entailment_score"], 0.75)
        self.assertEqual(result["evidence_used"][0]["document_id"], "d1")
        scores = result["all_evidence_scores"][0]
        self.assertAlmostEqual(
            scores["entailment_score"]
            + scores["contradiction_score"]
            + scores["neutral_score"],
            1.0,
            places=6,
        )
        self.assertEqual(
            result["max_entailment_score"], scores["entailment_score"]
        )
        self.assertEqual(
            result["max_contradiction_score"], scores["contradiction_score"]
        )
        self.assertEqual(result["max_neutral_score"], scores["neutral_score"])

    def test_aggregate_scores_are_independent_maxima(self):
        result = make_verifier().verify(
            "Claim.",
            [
                {"document_id": "support", "text": "This supports claim."},
                {"document_id": "oppose", "text": "This opposes claim."},
                {"document_id": "neutral", "text": "Unrelated passage."},
            ],
        )
        evidence = result["all_evidence_scores"]
        self.assertEqual(
            result["max_entailment_score"],
            max(item["entailment_score"] for item in evidence),
        )
        self.assertEqual(
            result["max_contradiction_score"],
            max(item["contradiction_score"] for item in evidence),
        )
        self.assertEqual(
            result["max_neutral_score"],
            max(item["neutral_score"] for item in evidence),
        )
        self.assertGreater(
            result["max_entailment_score"]
            + result["max_contradiction_score"]
            + result["max_neutral_score"],
            1.0,
        )
        for item in evidence:
            self.assertAlmostEqual(sum(item["probabilities"].values()), 1.0)
            for label in ("entailment", "contradiction", "neutral"):
                self.assertEqual(
                    item["probabilities"][label], item[f"{label}_score"]
                )

    def test_neutral_is_unverifiable_not_contradicted(self):
        result = make_verifier().verify(
            "Unrelated claim.", [{"document_id": "d1", "text": "Unrelated passage."}]
        )
        self.assertEqual(result["verdict"], "unverifiable")
        self.assertGreater(result["max_neutral_score"], 0.75)

    def test_contradiction_threshold_maps_to_contradicted(self):
        result = make_verifier().verify(
            "Claim.", [{"document_id": "d1", "text": "This opposes claim."}]
        )
        self.assertEqual(result["verdict"], "contradicted")

    def test_conflicting_evidence_is_explicit(self):
        result = make_verifier().verify(
            "Claim.",
            [
                {"document_id": "support", "text": "This supports claim."},
                {"document_id": "oppose", "text": "This opposes claim."},
            ],
        )
        self.assertEqual(result["verdict"], "unverifiable")
        self.assertTrue(result["evidence_conflict"])
        self.assertEqual(
            {item["document_id"] for item in result["evidence_used"]},
            {"support", "oppose"},
        )

    def test_missing_evidence_is_unverifiable(self):
        result = make_verifier().verify("Claim.", [])
        self.assertEqual(result["verdict"], "unverifiable")
        self.assertEqual(result["max_entailment_score"], 0.0)
        self.assertEqual(result["max_contradiction_score"], 0.0)
        self.assertEqual(result["max_neutral_score"], 1.0)


if __name__ == "__main__":
    unittest.main()
