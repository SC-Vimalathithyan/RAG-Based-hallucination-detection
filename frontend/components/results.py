"""Rendering helpers for live RAG results and saved demonstration cases."""

from collections.abc import Mapping
from typing import Any

import streamlit as st

from frontend.examples import SAVED_PAPER_DEV_EXAMPLES


_VERDICT_LABELS = {
    "supported": "SUPPORTED",
    "contradicted": "CONTRADICTED",
    "unverifiable": "UNVERIFIABLE",
}


def _show_verdict(verdict: str) -> None:
    label = _VERDICT_LABELS.get(verdict, verdict.upper())
    if verdict == "supported":
        st.success(label)
    elif verdict == "contradicted":
        st.error(label)
    else:
        st.warning(label)


def _show_evidence(
    evidence: Mapping[str, Any],
    title: str,
    source_id: str | None = None,
) -> None:
    with st.expander(title):
        document_id = source_id or evidence.get(
            "source_document_id", evidence.get("document_id")
        )
        sentence_id = evidence.get("document_id")
        if document_id:
            st.caption(f"Document ID: `{document_id}`")
        if sentence_id and sentence_id != document_id:
            st.caption(f"Sentence ID: `{sentence_id}`")
        page_title = evidence.get("page_title")
        if page_title:
            st.caption(f"Source: {page_title}")
        score = evidence.get("retrieval_score")
        if isinstance(score, (int, float)):
            st.caption(f"Retrieval score: {score:.4f}")
        st.write(evidence.get("text", ""))


def _show_nli_scores(phase4: Mapping[str, Any]) -> None:
    scores = phase4.get("nli_evidence_scores", [])
    if not scores:
        st.caption(
            "No NLI passage scores were produced. The 0 / 0 / 1 no-evidence "
            "values, if shown, are fallback sentinels, not model probabilities."
        )
        return

    for index, item in enumerate(scores, start=1):
        probabilities = item.get("probabilities", {})
        evidence = {
            **item,
            "document_id": item.get("document_id"),
            "source_document_id": item.get("source_document_id"),
        }
        title = f"NLI passage {index}: {item.get('source_document_id') or item.get('document_id') or 'source unknown'}"
        _show_evidence(evidence, title)
        st.caption(
            "Per-passage probabilities — "
            f"entailment {probabilities.get('entailment', item.get('entailment_score', 0.0)):.3f}, "
            f"contradiction {probabilities.get('contradiction', item.get('contradiction_score', 0.0)):.3f}, "
            f"neutral {probabilities.get('neutral', item.get('neutral_score', 0.0)):.3f}"
        )


def render_live_result(result: Mapping[str, Any], generator_name: str) -> None:
    contexts = result.get("retrieved_contexts", [])
    claims = result.get("extracted_claims", [])
    analyses = result.get("claim_verification_results", [])
    mode = result.get("verification_mode", "none")

    st.subheader("Question")
    st.write(result.get("question", ""))

    st.subheader("Retrieved evidence")
    if not contexts:
        st.info("No relevant evidence was retrieved.")
    else:
        for index, context in enumerate(contexts, start=1):
            domain = context.get("domain", "source domain not provided")
            score = context.get("retrieval_score")
            score_text = f" · score {score:.4f}" if isinstance(score, (int, float)) else ""
            title = (
                f"{index}. {context.get('document_id', 'source ID unavailable')} "
                f"· {domain}{score_text}"
            )
            _show_evidence(context, title)

    st.subheader("Answer")
    if generator_name == "extractive":
        st.caption(
            "Extractive answer: retrieved passage text combined verbatim; "
            "this is not LLM-generated."
        )
    else:
        st.caption(f"Answer produced by the configured `{generator_name}` generator.")
    answer = result.get("generated_answer", "")
    st.write(answer or "No answer was generated from the retrieved evidence.")

    st.subheader("Claim extraction and verification")
    if not claims:
        if not contexts:
            st.info("No claims to analyze because retrieval returned no passages.")
        else:
            st.info("No claim-like statements were extracted from the answer.")
        return

    if mode == "none":
        st.info("Verification is disabled. Extracted claims are shown without verdicts.")
        for claim in claims:
            st.markdown(f"- {claim}")
        return

    if not analyses:
        st.warning("The backend returned no verification records for the extracted claims.")
        return

    for index, analysis in enumerate(analyses, start=1):
        claim_text = analysis.get("claim_text", claims[index - 1] if index <= len(claims) else "")
        with st.container(border=True):
            st.markdown(f"**Claim {index}:** {claim_text}")
            if mode == "combined":
                verdict = analysis.get("final_verdict", "unverifiable")
                phase4 = analysis.get("phase4_result", {})
                baseline = analysis.get("baseline_result", {})
            else:
                verdict = analysis.get("verdict", "unverifiable")
                phase4 = analysis
                baseline = {}

            _show_verdict(str(verdict))
            if baseline or mode == "baseline":
                baseline_prediction = (
                    baseline.get("prediction")
                    if baseline
                    else analysis.get("verdict")
                )
                max_probability = (
                    baseline.get("confidence")
                    if baseline
                    else analysis.get("confidence")
                )
                probability_map = (
                    baseline.get("probabilities", {})
                    if baseline
                    else analysis.get("probabilities", {})
                )
                score_text = (
                    f" · max class probability {max_probability:.3f} "
                    "(not calibrated)"
                    if isinstance(max_probability, (int, float))
                    else ""
                )
                st.caption(
                    f"Baseline classifier prediction: "
                    f"{baseline_prediction or 'unavailable'}{score_text}"
                )
                if baseline.get("disagreement"):
                    st.warning("The baseline classifier and Phase 4 verifier disagree.")
                if probability_map:
                    with st.expander("Baseline class probabilities"):
                        st.json(probability_map)

            if phase4.get("evidence_conflict"):
                st.warning(
                    "Conflicting evidence crossed the configured entailment and "
                    "contradiction thresholds; the final verdict is unverifiable."
                )
            reason = analysis.get(
                "verification_reason", phase4.get("verification_reason")
            )
            if reason:
                st.caption(f"Reason: {reason}")

            if "semantic_similarity" in phase4:
                st.caption(
                    "Best document semantic relevance: "
                    f"{phase4['semantic_similarity']:.3f} "
                    "(relevance signal, not truth probability)."
                )
            if any(
                key in phase4
                for key in (
                    "max_entailment_score",
                    "max_contradiction_score",
                    "max_neutral_score",
                )
            ):
                st.caption(
                    "Independent maxima across passages (not one distribution): "
                    f"entailment {phase4.get('max_entailment_score', 0.0):.3f} · "
                    f"contradiction {phase4.get('max_contradiction_score', 0.0):.3f} · "
                    f"neutral {phase4.get('max_neutral_score', 0.0):.3f}"
                )

            if phase4.get("nli_evidence_scores") is not None:
                _show_nli_scores(phase4)
            elif mode == "combined" or mode == "nli":
                evidence_used = phase4.get("evidence_used", [])
                for evidence_index, evidence in enumerate(evidence_used, start=1):
                    _show_evidence(evidence, f"Verifier evidence {evidence_index}")
            elif analysis.get("evidence_text"):
                _show_evidence(
                    {
                        "text": analysis.get("evidence_text", ""),
                        "document_id": analysis.get("evidence_document_id"),
                    },
                    "Baseline evidence",
                )


def render_saved_examples() -> None:
    st.subheader("Saved FEVER demonstration cases")
    st.caption(
        "Historical TF-IDF paper_dev records (K=5), copied from the saved "
        "Phase 6.4.13 per-claim output. These are not live frontend predictions. "
        "Gold labels and saved predictions are shown separately."
    )
    for case in SAVED_PAPER_DEV_EXAMPLES:
        with st.container(border=True):
            st.markdown(f"**{case['claim_id']}** · {case['claim']}")
            col_prediction, col_gold, col_hit = st.columns(3)
            col_prediction.metric("Saved prediction", case["prediction"].title())
            col_gold.metric("Gold label", case["gold_label"].title())
            col_hit.metric(
                "Complete retrieval hit @5",
                "N/A" if case["retrieval_hit"] is None else (
                    "Yes" if case["retrieval_hit"] else "No"
                ),
            )
            st.caption(
                f"Retrieved source: `{case['document_id']}` · "
                f"{case['page_title']}"
            )
            st.write(case["text"])
            st.caption(
                "This is a retrieved passage, not necessarily the verifier's "
                "selected evidence."
            )
