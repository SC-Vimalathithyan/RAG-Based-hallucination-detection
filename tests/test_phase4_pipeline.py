import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.rag.pipeline import BaselineRAG


class FakeSemanticVerifier:
    def __init__(self, model, similarity_threshold):
        pass

    def analyze(self, claim, contexts):
        evidence = contexts[0]
        return {
            "claim": claim,
            "semantic_similarity": 0.9,
            "evidence_scores": [
                {
                    "document_id": evidence["document_id"],
                    "text": evidence["text"],
                    "semantic_similarity": 0.9,
                    "relevance_status": "relevant",
                }
            ],
        }


class LowSimilarityVerifier(FakeSemanticVerifier):
    def analyze(self, claim, contexts):
        result = super().analyze(claim, contexts)
        result["semantic_similarity"] = 0.1
        result["evidence_scores"][0]["semantic_similarity"] = 0.1
        result["evidence_scores"][0]["relevance_status"] = "below_threshold"
        return result


class FakeNliVerifier:
    def __init__(self, **kwargs):
        self.confidence_thresholds = {"entailment": 0.75, "contradiction": 0.75}

    def verify(self, claim, evidence):
        item = {
            "document_id": evidence[0]["document_id"],
            "text": evidence[0]["text"],
            "entailment_score": 0.9,
            "contradiction_score": 0.05,
            "neutral_score": 0.05,
            "probabilities": {
                "entailment": 0.9,
                "contradiction": 0.05,
                "neutral": 0.05,
            },
        }
        return {
            "verdict": "supported",
            "max_entailment_score": 0.9,
            "max_contradiction_score": 0.05,
            "max_neutral_score": 0.05,
            "evidence_used": [item],
            "all_evidence_scores": [item],
            "verification_reason": "mock integration result",
            "evidence_conflict": False,
        }


class Phase4PipelineTests(unittest.TestCase):
    def test_nli_mode_returns_full_claim_level_pipeline_result(self):
        with tempfile.TemporaryDirectory() as directory:
            kb = Path(directory) / "kb.csv"
            kb.write_text(
                "document_id,domain,text\nd1,cs,Python was created by Guido van Rossum.\n",
                encoding="utf-8",
            )
            with (
                patch("src.rag.pipeline.EmbeddingRetriever.load_model", return_value=object()),
                patch("src.rag.pipeline.SemanticVerifier", FakeSemanticVerifier),
                patch("src.rag.nli_verifier.NLIVerifier", FakeNliVerifier),
            ):
                pipeline = BaselineRAG(kb, retrieval_method="tfidf")
                result = pipeline.run(
                    "Who created Python?", verification_mode="nli"
                )
        self.assertEqual(result["retrieval_method"], "tfidf")
        self.assertEqual(result["claim_verification_results"][0]["verdict"], "supported")
        self.assertEqual(result["overall_summary"]["supported"], 1)
        self.assertEqual(
            result["claim_verification_results"][0]["max_entailment_score"],
            0.9,
        )
        self.assertEqual(result["claim_verification_results"][0]["evidence_document_id"], "d1")
        self.assertEqual(
            result["claim_verification_results"][0]["nli_evidence_scores"][0][
                "probabilities"
            ],
            {"entailment": 0.9, "contradiction": 0.05, "neutral": 0.05},
        )

    def test_original_phase3_run_shape_remains_available(self):
        root = Path(__file__).resolve().parents[1]
        pipeline = BaselineRAG(root / "data/processed/knowledge_base.csv")
        result = pipeline.run("Who created Python?", verification_mode="none")
        self.assertEqual(result["retrieval_method"], "tfidf")
        self.assertTrue(result["retrieved_contexts"])
        self.assertTrue(result["answer"])
        self.assertIn("generated_answer", result)

    def test_insufficient_semantic_relevance_stays_unverifiable(self):
        with tempfile.TemporaryDirectory() as directory:
            kb = Path(directory) / "kb.csv"
            kb.write_text(
                "document_id,domain,text\nd1,cs,Python was created by Guido van Rossum.\n",
                encoding="utf-8",
            )
            with (
                patch("src.rag.pipeline.EmbeddingRetriever.load_model", return_value=object()),
                patch("src.rag.pipeline.SemanticVerifier", LowSimilarityVerifier),
                patch("src.rag.nli_verifier.NLIVerifier", FakeNliVerifier),
            ):
                pipeline = BaselineRAG(kb, retrieval_method="tfidf")
                result = pipeline.run("Who created Python?", verification_mode="nli")
        analysis = result["claim_verification_results"][0]
        self.assertEqual(analysis["verdict"], "unverifiable")
        self.assertEqual(analysis["evidence_used"], [])
        self.assertEqual(analysis["max_entailment_score"], 0.0)
        self.assertEqual(analysis["max_contradiction_score"], 0.0)
        self.assertEqual(analysis["max_neutral_score"], 1.0)


if __name__ == "__main__":
    unittest.main()


from src.rag.phase4_verifier import Phase4Verifier


def test_sentence_splitter_preserves_single_letter_initial():
    text = (
        "The film stars Steve McQueen and Edward G. Robinson "
        "as Howard."
    )
    document = {"document_id": "film_1", "text": text}

    result = Phase4Verifier._split_into_sentences(document)

    assert len(result) == 1
    assert result[0]["text"] == text


def test_sentence_splitter_preserves_multiple_initials():
    text = "J. R. R. Tolkien wrote The Hobbit. It was published in 1937."

    result = Phase4Verifier._split_into_sentences(text)

    assert result == [
        "J. R. R. Tolkien wrote The Hobbit.",
        "It was published in 1937.",
    ]


def test_sentence_splitter_preserves_common_abbreviations():
    text = "Dr. Smith reviewed the report. Mr. Jones approved it."

    result = Phase4Verifier._split_into_sentences(text)

    assert result == [
        "Dr. Smith reviewed the report.",
        "Mr. Jones approved it.",
    ]


def test_sentence_splitter_handles_normal_sentence_boundaries():
    document = {
        "document_id": "doc_1",
        "text": "The film was released in 1965. It received positive reviews.",
    }

    result = Phase4Verifier._split_into_sentences(document)

    assert [item["text"] for item in result] == [
        "The film was released in 1965.",
        "It received positive reviews.",
    ]



def test_sentence_splitter_handles_abbreviations_and_multiple_sentences():
    document = {
        "document_id": "doc_2",
        "text": (
            "Dr. Smith met Prof. Jones. "
            "They discussed the work of J. R. R. Tolkien. "
            "The meeting ended."
        ),
    }

    result = Phase4Verifier._split_into_sentences(document)

    assert [item["text"] for item in result] == [
        "Dr. Smith met Prof. Jones.",
        "They discussed the work of J. R. R. Tolkien.",
        "The meeting ended.",
    ]


def test_sentence_splitter_preserves_g_robinson():
    document = {
        "document_id": "film_1",
        "text": "The film stars Steve McQueen and Edward G. Robinson as Howard.",
    }

    result = Phase4Verifier._split_into_sentences(document)

    assert len(result) == 1
    assert result[0]["text"] == document["text"]
    assert result[0]["document_id"] == "film_1_sentence_1"
    assert result[0]["source_document_id"] == "film_1"
    assert result[0]["sentence_index"] == 1


def test_sentence_splitter_preserves_multiple_initials():
    document = {
        "document_id": "book_1",
        "text": "J. R. R. Tolkien wrote The Hobbit. It was published in 1937.",
    }

    result = Phase4Verifier._split_into_sentences(document)

    assert [item["text"] for item in result] == [
        "J. R. R. Tolkien wrote The Hobbit.",
        "It was published in 1937.",
    ]


def test_sentence_splitter_preserves_common_abbreviations():
    document = {
        "document_id": "doc_1",
        "text": "Dr. Smith reviewed the report. Mr. Jones approved it.",
    }

    result = Phase4Verifier._split_into_sentences(document)

    assert [item["text"] for item in result] == [
        "Dr. Smith reviewed the report.",
        "Mr. Jones approved it.",
    ]


def test_sentence_splitter_preserves_normal_boundaries():
    document = {
        "document_id": "doc_2",
        "text": "Python is popular. It is used in machine learning.",
    }

    result = Phase4Verifier._split_into_sentences(document)

    assert [item["text"] for item in result] == [
        "Python is popular.",
        "It is used in machine learning.",
    ]


def test_sentence_splitter_handles_empty_evidence():
    document = {"document_id": "empty", "text": ""}

    assert Phase4Verifier._split_into_sentences(document) == []
