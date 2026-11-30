"""Evaluation page: measure how often the right passage is found."""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from brainlite.analytics import finish
from brainlite.evaluation import (compare_rankers, evaluate, load_questions,
                                  summarise, sweep_chunk_sizes)
from brainlite.loaders import load_folder
from brainlite.ui import (PROJECT_ROOT, page_header, require_brain, section,
                          stat_row)


DEFAULT_QUESTIONS = PROJECT_ROOT / "eval" / "sample_questions.csv"
METRICS = ["recall@1", "recall@3", "mrr"]


def question_editor():
    """Let the user edit or upload the test questions; return a table."""
    uploaded = st.file_uploader("Question file (CSV, optional)", type="csv")
    source = uploaded if uploaded else DEFAULT_QUESTIONS
    if not uploaded and not Path(DEFAULT_QUESTIONS).exists():
        source = None
    questions = (load_questions(source) if source is not None else
                 pd.DataFrame(columns=["question", "expected_file",
                                       "expected_page"]))
    st.caption("Edit the table directly: one row for every question whose "
               "answer location you know.")
    return st.data_editor(questions, num_rows="dynamic", height=300,
                          use_container_width=True, hide_index=True)


def show_summary(summary):
    """Show Recall@k and MRR as large figures."""
    stat_row({"Recall@1": f"{summary['recall@1']:.0%}",
              "Recall@3": f"{summary['recall@3']:.0%}",
              "Recall@5": f"{summary['recall@5']:.0%}",
              "MRR": f"{summary['mrr']:.3f}",
              "Questions": summary["questions"]})


def outcome(rank):
    """Describe where the correct passage was found."""
    if pd.isna(rank):
        return "Missed"
    return "First" if rank == 1 else ("Top 3" if rank <= 3 else "Lower")


def per_question_table(per_question):
    """Show one row per question with a plain-language outcome."""
    table = per_question.assign(outcome=per_question["found_rank"]
                                .map(outcome))
    st.dataframe(
        table[["outcome", "question", "expected_file", "expected_page",
               "found_rank", "top_result"]],
        use_container_width=True, hide_index=True, height=360,
        column_config={
            "outcome": st.column_config.TextColumn("Outcome", width="small"),
            "question": st.column_config.TextColumn("Question",
                                                    width="medium"),
            "expected_file": "Expected file", "expected_page": "Page",
            "found_rank": st.column_config.NumberColumn("Rank found"),
            "top_result": st.column_config.TextColumn("Top result",
                                                      width="medium")})


def plot_comparison(comparison):
    """Dot plot of Recall@1 and MRR for each ranker and the fusion."""
    data = comparison.melt(id_vars="method", value_vars=["recall@1", "mrr"],
                           var_name="metric", value_name="value")
    base = alt.Chart(data).encode(
        y=alt.Y("method:N", title=None, sort=list(comparison["method"])),
        x=alt.X("value:Q", title=None, scale=alt.Scale(domain=[0.5, 1]),
                axis=alt.Axis(format="%", grid=True, tickCount=5)))
    rule = alt.Chart(comparison).mark_rule(strokeWidth=2,
                                           opacity=0.3).encode(
        y=alt.Y("method:N", sort=list(comparison["method"])),
        x="recall@1:Q", x2="mrr:Q")
    dots = base.mark_circle(size=110, opacity=1).encode(
        color=alt.Color("metric:N", title=None,
                        legend=alt.Legend(orient="top")),
        tooltip=["method", "metric", alt.Tooltip("value:Q", format=".3f")])
    return finish(alt.layer(rule, dots), 190)


def plot_sweep(sweep):
    """Line chart of the metrics for each passage size."""
    data = sweep.melt(id_vars="chunk_words", value_vars=METRICS,
                      var_name="metric", value_name="value")
    chart = alt.Chart(data).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("chunk_words:Q", title="Passage size (words)",
                axis=alt.Axis(values=list(sweep["chunk_words"]))),
        y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=[0.5, 1]),
                axis=alt.Axis(format="%", grid=True, tickCount=5)),
        color=alt.Color("metric:N", title=None,
                        legend=alt.Legend(orient="top")))
    return finish(chart, 220)


def ranker_section(brain, questions):
    """Compare each ranker alone with the fused result."""
    section("Rankers", "Each ranker alone against the fused list.")
    comparison = compare_rankers(brain.engine, questions)
    table, chart = st.columns([2, 3], gap="large",
                              vertical_alignment="center")
    table.dataframe(comparison[["method"] + METRICS].round(3),
                    hide_index=True, use_container_width=True)
    chart.altair_chart(plot_comparison(comparison), theme="streamlit",
                       use_container_width=True)


def passage_size_experiment(brain, questions):
    """Re-index with several passage sizes and chart the results."""
    section("Passage size", "The same questions with shorter and longer "
                            "passages.")
    with st.spinner("Re-indexing the collection four times..."):
        pages, _ = load_folder(brain.folder)
        sweep = sweep_chunk_sizes(pages, questions, brain.settings)
    table, chart = st.columns([2, 3], gap="large",
                              vertical_alignment="center")
    table.dataframe(sweep[["chunk_words", "passages"] + METRICS].round(3),
                    hide_index=True, use_container_width=True)
    chart.altair_chart(plot_sweep(sweep), theme="streamlit",
                       use_container_width=True)


def main():
    """Render the evaluation page."""
    page_header("Evaluation", "How often is the <em>right</em> passage "
                              "found?",
                "Recall@k is the share of questions whose expected source "
                "is in the top k results. MRR averages 1 / rank of the "
                "first correct result.")
    brain = require_brain()
    questions = question_editor().dropna(subset=["question",
                                                 "expected_file"])
    left, right = st.columns([1, 4], vertical_alignment="center")
    run = left.button("Run evaluation", type="primary",
                      disabled=questions.empty)
    with_sweep = right.toggle("Also test four passage sizes (slower)")
    if run:
        st.session_state["evaluated"] = True
    if questions.empty or not st.session_state.get("evaluated"):
        return
    per_question = evaluate(brain.engine, questions)
    section("Results")
    show_summary(summarise(per_question))
    per_question_table(per_question)
    ranker_section(brain, questions)
    if with_sweep:
        passage_size_experiment(brain, questions)


main()
