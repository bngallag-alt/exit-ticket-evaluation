from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from analysis_engine import detect_period_column, load_config, load_responses, run_analysis


def _render_overview(analysis: dict):
    c1, c2, c3 = st.columns(3)
    c1.metric("Responses", analysis["num_responses"])
    c2.metric("Confusion Rate", f"{analysis['confusion_rate']}%")
    c3.metric("Misconception Rate", f"{analysis['misconception_rate']}%")


def _render_concept_chart(concept_coverage: dict[str, float]):
    st.subheader("Concept Coverage")
    if not concept_coverage:
        st.info("No key concepts configured.")
        return

    labels = [c.title() for c in concept_coverage.keys()]
    values = list(concept_coverage.values())

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(labels, values)
    ax.set_ylabel("Coverage (%)")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=25)
    st.pyplot(fig)


def _render_misconceptions(misconceptions: dict[str, float]):
    st.subheader("Misconceptions")
    if not misconceptions:
        st.info("No misconception keywords configured.")
        return

    shown = False
    for misconception, pct in misconceptions.items():
        if pct > 0:
            shown = True
            st.write(f"- **{pct}%**: {misconception}")
    if not shown:
        st.success("No configured misconceptions detected.")


def _render_clusters(clusters: list[dict]):
    st.subheader("Response Clusters")
    if not clusters:
        st.info("No text clusters available.")
        return

    for cluster in clusters:
        with st.expander(f"{cluster['label']} ({cluster['size']} responses)", expanded=False):
            for ex in cluster.get("examples", []):
                st.write(f"- {ex}")


def _render_reteach(analysis: dict):
    st.subheader("Suggested Reteach Topics")
    suggestions = []

    if analysis["missing_concepts"]:
        suggestions.extend([f"Reinforce concept: {c.title()}" for c in analysis["missing_concepts"]])

    misconception_hits = [m for m, p in analysis["misconceptions"].items() if p > 0]
    if misconception_hits:
        suggestions.append("Clarify common misconceptions about branch roles and constitutionality.")

    if analysis["confusion_rate"] >= 20:
        suggestions.append("Model a think-aloud example to reduce uncertainty and confusion signals.")

    if not suggestions:
        suggestions = ["Continue with next lesson and include a brief review check."]

    for i, item in enumerate(suggestions, start=1):
        st.write(f"{i}. {item}")

    st.subheader("Warm-up Questions")
    for i, q in enumerate(analysis["warmup_questions"], start=1):
        st.write(f"{i}. {q}")


def main() -> None:
    st.set_page_config(page_title="Exit Ticket Insight Engine", layout="wide")
    st.title("Exit Ticket Insight Engine")

    if len(sys.argv) < 3:
        st.error("Usage: streamlit run dashboard.py -- responses.csv config.json")
        st.stop()

    csv_path = sys.argv[1]
    config_path = sys.argv[2]

    cfg = load_config(config_path)
    df = load_responses(csv_path)

    period_col = detect_period_column(df)
    if period_col:
        options = ["All Classes"] + sorted(df[period_col].dropna().astype(str).unique().tolist())
        selected = st.sidebar.selectbox("Filter by class period", options=options)
        if selected != "All Classes":
            df = df[df[period_col].astype(str) == selected].copy()

    st.caption(f"Lesson Topic: **{cfg.lesson_topic}**")
    analysis = run_analysis(df, cfg)

    st.header("Overview")
    _render_overview(analysis)

    _render_concept_chart(analysis["concept_coverage"])
    _render_misconceptions(analysis["misconceptions"])
    _render_clusters(analysis["clusters"])
    _render_reteach(analysis)


if __name__ == "__main__":
    main()
