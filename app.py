"""Local Streamlit interface for the existing RAG question-answering pipeline."""

import streamlit as st

from frontend.components.dashboard import render_evaluation_dashboard
from frontend.components.results import render_live_result, render_saved_examples
from frontend.examples import LIVE_QUESTION_EXAMPLES
from frontend.services.backend import RagService
from frontend.services.evaluation import load_frozen_evaluation_summaries


@st.cache_resource(show_spinner=False)
def get_rag_service() -> RagService:
    """Keep backend models and retrievers alive across Streamlit reruns."""
    return RagService()


@st.cache_data(show_spinner=False)
def get_evaluation_summaries():
    """Cache reads of the immutable saved evaluation JSON files."""
    return load_frozen_evaluation_summaries()


def _show_question_page(service: RagService) -> None:
    st.title("Ask a factual question")
    st.write(
        "Retrieve passages from the configured knowledge base, produce an "
        "evidence-grounded answer, extract claim-like statements, and optionally "
        "verify them with the existing backend."
    )
    st.caption(
        "Verification applies to claims extracted from the generated answer; "
        "the submitted question itself is not directly classified."
    )

    retrieval_method = st.sidebar.selectbox(
        "Retriever",
        options=("tfidf", "embedding"),
        index=("tfidf", "embedding").index(service.default_retrieval_method)
        if service.default_retrieval_method in ("tfidf", "embedding")
        else 0,
        help="TF-IDF is the configured default. Embedding retrieval loads its configured model on first use.",
    )
    verification_mode = st.sidebar.selectbox(
        "Verification mode",
        options=("baseline", "combined", "nli", "none"),
        index=("baseline", "combined", "nli", "none").index(
            service.default_verification_mode
        )
        if service.default_verification_mode in ("baseline", "combined", "nli", "none")
        else 0,
        help=(
            "The existing baseline classifier is the configured default. "
            "NLI and combined modes may initialize local Phase 4 models."
        ),
    )
    st.sidebar.caption(
        f"Configured generator: `{service.generator_name}` · "
        f"Top-K: {service.top_k_for(retrieval_method)}"
    )
    if retrieval_method == "embedding" or verification_mode in ("nli", "combined"):
        st.sidebar.info(
            "The selected Phase 4 mode may load local models on first submission. "
            "The pipeline instance is reused for later questions."
        )

    example = st.selectbox(
        "Example question from the configured knowledge base",
        options=LIVE_QUESTION_EXAMPLES,
        help="Examples are prompts only; the verdict is always computed by the live backend.",
    )
    example_col, clear_col = st.columns(2)
    if example_col.button("Load example", width="stretch"):
        st.session_state["question_input"] = example
        st.session_state.pop("last_result", None)
        st.session_state.pop("last_run_settings", None)
        st.rerun()
    if clear_col.button("Clear / reset", width="stretch"):
        st.session_state["question_input"] = ""
        st.session_state.pop("last_result", None)
        st.session_state.pop("last_run_settings", None)
        st.rerun()

    with st.form("question_form", clear_on_submit=False):
        question = st.text_area(
            "Question",
            key="question_input",
            height=110,
            placeholder="For example: Who created Python?",
        )
        submitted = st.form_submit_button(
            "Retrieve and verify",
            type="primary",
            width="stretch",
        )

    if submitted:
        st.session_state.pop("last_result", None)
        st.session_state.pop("last_run_settings", None)
        if not question.strip():
            st.error("Enter a non-empty question.")
        else:
            with st.spinner("Running the configured RAG pipeline…"):
                try:
                    result = service.run_question(
                        question,
                        retrieval_method=retrieval_method,
                        verification_mode=verification_mode,
                    )
                except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
                    st.error(f"The RAG pipeline could not complete: {exc}")
                except Exception as exc:  # Keep unexpected failures visible to the researcher.
                    st.error("An unexpected backend error occurred; no result was displayed.")
                    with st.expander("Technical details"):
                        st.exception(exc)
                else:
                    st.session_state["last_result"] = result
                    st.session_state["last_run_settings"] = {
                        "retrieval_method": retrieval_method,
                        "verification_mode": verification_mode,
                    }

    result = st.session_state.get("last_result")
    if result:
        settings = st.session_state.get("last_run_settings", {})
        st.caption(
            f"Backend run · {settings.get('retrieval_method', result.get('retrieval_method'))} "
            f"retrieval · {settings.get('verification_mode', result.get('verification_mode'))} verification"
        )
        render_live_result(result, service.generator_name)

    st.divider()
    render_saved_examples()


def _show_evaluation_page() -> None:
    try:
        summaries = get_evaluation_summaries()
    except (OSError, ValueError) as exc:
        st.title("Research evaluation")
        st.error(f"Could not load the saved evaluation summaries: {exc}")
        return
    render_evaluation_dashboard(summaries)


def main() -> None:
    st.set_page_config(
        page_title="RAG Hallucination Detection",
        page_icon="🔎",
        layout="wide",
    )
    st.markdown(
        """
        <style>
        .block-container { max-width: 1280px; padding-top: 2rem; }
        div[data-testid="stMetric"] { border: 1px solid #e6eaf0; padding: 0.8rem; border-radius: 0.6rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.title("RAG Research Demo")
    page = st.sidebar.radio(
        "Navigate",
        ("Question & evidence", "Evaluation dashboard", "About"),
    )
    st.sidebar.caption(
        "Research prototype · no held-out paper_test evaluation is shown here."
    )

    if page == "Question & evidence":
        _show_question_page(get_rag_service())
    elif page == "Evaluation dashboard":
        _show_evaluation_page()
    else:
        st.title("About this demonstration")
        st.write(
            "This interface calls the repository's Python RAG backend directly. "
            "It does not add an HTTP service or replace retrieval, generation, "
            "claim extraction, or verification logic."
        )
        st.markdown(
            """
            - TF-IDF retrieval and the configured verifier are the defaults.
            - The default answer generator is extractive: retrieved text is
              combined verbatim and is not an LLM-generated answer.
            - Claim extraction is heuristic and does not guarantee atomic claims.
            - `Unverifiable` means the available evidence did not establish the
              claim; it is not a finding that the claim is false.
            - The research dashboard reads saved `paper_dev` summaries only.
            """
        )
        st.warning(
            "The saved paper_dev experiments used a corpus containing recovered "
            "evidence associated with multiple source splits. They are "
            "development results, not an independent held-out evaluation."
        )
        render_saved_examples()


if __name__ == "__main__":
    main()
