"""Read-only visualization of frozen Phase 6.4.13 evaluation summaries."""

import html
import math
from typing import Any

import pandas as pd
import streamlit as st


METHOD_LABELS = {"tfidf": "TF-IDF", "embedding": "Embedding"}
CLASS_LABELS = ("supported", "contradicted", "unverifiable")


def _percent(value: float) -> str:
    return f"{value:.1%}"


def _render_comparison_bars(rows: list[tuple[str, float]]) -> None:
    """Render a lightweight accessible chart without an optional chart engine."""
    for label, value in rows:
        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            raise ValueError(f"Saved chart value for {label!r} is not finite.")
        width = min(max(numeric_value * 100.0, 0.0), 100.0)
        safe_label = html.escape(label)
        st.markdown(
            f"""
            <div role="img" aria-label="{safe_label}: {_percent(numeric_value)}"
                 style="display:grid;grid-template-columns:190px 1fr 64px;
                        gap:12px;align-items:center;margin:8px 0;">
              <span>{safe_label}</span>
              <div style="background:#edf1f5;border-radius:6px;height:18px;">
                <div style="background:#2878b5;width:{width:.2f}%;
                            border-radius:6px;height:18px;"></div>
              </div>
              <span style="text-align:right;font-variant-numeric:tabular-nums;">
                {_percent(numeric_value)}
              </span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_evaluation_dashboard(data: dict[str, Any]) -> None:
    comparison = data["comparison"]
    runs = data["runs"]
    classification = comparison["classification"]
    retrieval = comparison["retrieval"]

    st.title("Research evaluation")
    st.caption(
        "Frozen Phase 6.4.13 FEVER paper_dev summaries only. This dashboard "
        "displays saved metrics; it does not rerun evaluation or recompute scores."
    )
    st.warning(
        "Development-only evidence: these historical runs used the frozen "
        "retrieval corpus, which includes recovered evidence associated with "
        "multiple source splits. They are not an independent paper_test result."
    )

    for method in ("tfidf", "embedding"):
        run = runs[method]
        cls = run["verification"]["classification"]
        ret = run["retrieval"]
        name = METHOD_LABELS[method]
        st.subheader(name)
        st.caption(
            f"{cls['claim_count']:,} classified claims · "
            f"{ret['retrieval_evaluable_claims']:,} claims eligible for retrieval-hit scoring · "
            f"top-K {ret['verifier_top_k']}"
        )
        cols = st.columns(5)
        cols[0].metric("Accuracy", _percent(cls["accuracy"]))
        cols[1].metric("Macro precision", _percent(cls["macro_precision"]))
        cols[2].metric("Macro recall", _percent(cls["macro_recall"]))
        cols[3].metric("Macro F1", _percent(cls["macro_f1"]))
        cols[4].metric(
            "Complete retrieval hit rate @K",
            _percent(ret["retrieval_hit_rate_at_verifier_k"]),
        )
        coverage_cols = st.columns(2)
        coverage_cols[0].metric(
            "Verification coverage", _percent(run["verification"]["verification_coverage"])
        )
        coverage_cols[1].metric(
            "Unverifiable rate", _percent(run["verification"]["unverifiable_rate"])
        )

    st.subheader("TF-IDF vs embedding")
    _render_comparison_bars(
        [
            (
                f"{METHOD_LABELS[method]} · {metric}",
                value,
            )
            for method in ("tfidf", "embedding")
            for metric, value in (
                ("Accuracy", classification[method]["accuracy"]),
                ("Macro F1", classification[method]["macro_f1"]),
                (
                    "Retrieval hit rate @5",
                    retrieval[method]["by_k"]["5"]["complete_alternative_hit_rate"],
                ),
            )
        ]
    )

    class_rows = []
    for label in CLASS_LABELS:
        row: dict[str, Any] = {"Class": label.title()}
        for method in ("tfidf", "embedding"):
            per_class = classification[method]["per_class"][label]
            row[f"{METHOD_LABELS[method]} precision"] = per_class["precision"]
            row[f"{METHOD_LABELS[method]} recall"] = per_class["recall"]
            row[f"{METHOD_LABELS[method]} F1"] = per_class["f1"]
        class_rows.append(row)
    st.markdown("#### Per-class precision, recall and F1")
    st.dataframe(pd.DataFrame(class_rows).set_index("Class"), width="stretch")

    st.markdown("#### Confusion matrices")
    matrix_columns = st.columns(2)
    for column, method in zip(matrix_columns, ("tfidf", "embedding")):
        cls = classification[method]
        labels = cls["confusion_matrix_labels"]
        matrix = pd.DataFrame(
            cls["confusion_matrix"],
            index=[f"Actual {label}" for label in labels],
            columns=[f"Predicted {label}" for label in labels],
        )
        column.markdown(f"**{METHOD_LABELS[method]}**")
        column.dataframe(matrix, width="stretch")

    st.caption(
        "Retrieval hit rate is measured only over the primary retrieval-evaluable "
        "claims; NEI verifier-only claims have retrieval marked not applicable. "
        "Classification metrics use the full saved claim population."
    )
    with st.expander("Saved-run comparison details"):
        st.json(
            {
                "split": comparison["split"],
                "claim_count": comparison["claim_count"],
                "retrieval": comparison["retrieval"]["embedding_minus_tfidf_rate_delta"],
                "classification": comparison["classification"]["embedding_minus_tfidf_delta"],
            }
        )
