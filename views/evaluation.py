"""Evaluation page: measure how often the right passage is found."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from brainlite.evaluation import (compare_rankers, evaluate, load_questions,
                                  summarise, sweep_chunk_sizes)
from brainlite.loaders import load_folder
from brainlite.ui import PROJECT_ROOT, require_brain, show_figure


DEFAULT_QUESTIONS = PROJECT_ROOT / "eval" / "sample_questions.csv"


def question_editor():
    """Let the user edit or upload the test questions; return a table."""
    uploaded = st.file_uploader("Upload a question CSV (optional)",
                                type="csv")
    source = uploaded if uploaded else DEFAULT_QUESTIONS
    if not uploaded and not Path(DEFAULT_QUESTIONS).exists():
        source = None
    questions = (load_questions(source) if source is not None else
                 pd.DataFrame(columns=["question", "expected_file",
                                       "expected_page"]))
    st.caption("Edit the table directly: add a row for every question "
               "whose answer location you know.")
    return st.data_editor(questions, num_rows="dynamic",
                          use_container_width=True, hide_index=True)


def show_summary(summary):
    """Show Recall@k and MRR as metric tiles."""
    columns = st.columns(4)
    for column, key in zip(columns, ["recall@1", "recall@3", "recall@5"]):
        column.metric(key.capitalize(), f"{summary[key]:.0%}")
    columns[3].metric("MRR", f"{summary['mrr']:.3f}")


def highlight_misses(per_question):
    """Colour rows by where the correct passage was found."""
    def colour(row):
        """Return one CSS style per cell of a row."""
        rank = row["found_rank"]
        shade = ("#d3f9d8" if rank == 1 else "#fff3bf" if rank <= 3
                 else "#ffe3e3")
        return [f"background-color: {shade}; color: #1a1a1a"] * len(row)
    return per_question.style.apply(colour, axis=1)


def plot_comparison(comparison):
    """Bar chart of Recall@1 and MRR for each ranker and the fusion."""
    data = comparison.melt(id_vars="method", value_vars=["recall@1", "mrr"],
                           var_name="metric", value_name="value")
    figure, axes = plt.subplots(figsize=(6, 3.6))
    sns.barplot(data=data, x="method", y="value", hue="metric",
                palette="crest", ax=axes)
    axes.set(ylim=(0, 1.25), xlabel="", ylabel="",
             title="Each ranker alone vs. fused")
    axes.legend(loc="upper center", ncol=2, frameon=False)
    figure.tight_layout()
    return figure


def passage_size_experiment(brain, questions):
    """Re-index with several passage sizes and chart the results."""
    with st.spinner("Re-indexing the collection four times..."):
        pages, _ = load_folder(brain.folder)
        sweep = sweep_chunk_sizes(pages, questions, brain.settings)
    st.subheader("Passage size experiment")
    table, chart = st.columns(2, vertical_alignment="center")
    columns = ["chunk_words", "passages", "recall@1", "recall@3", "mrr"]
    table.dataframe(sweep[columns].round(3), hide_index=True,
                    use_container_width=True)
    figure, axes = plt.subplots(figsize=(6, 3.6))
    for metric in ("recall@1", "recall@3", "mrr"):
        axes.plot(sweep["chunk_words"], sweep[metric], marker="o",
                  label=metric)
    axes.set(xlabel="Passage size (words)", ylim=(0, 1.05),
             title="Effect of passage size")
    axes.legend(loc="lower right")
    figure.tight_layout()
    with chart:
        show_figure(figure)


def main():
    """Render the evaluation page."""
    st.title("✅ Evaluation")
    st.caption("Recall@k = share of questions whose expected source is in "
               "the top k results. MRR = average of 1 / rank of the first "
               "correct result.")
    brain = require_brain()
    questions = question_editor().dropna(subset=["question",
                                                 "expected_file"])
    with_sweep = st.toggle("Also test different passage sizes (slower)")
    if questions.empty or not st.button("Run evaluation", type="primary"):
        return
    per_question = evaluate(brain.engine, questions)
    show_summary(summarise(per_question))
    st.subheader("Per question")
    st.dataframe(highlight_misses(per_question), use_container_width=True,
                 hide_index=True)
    comparison = compare_rankers(brain.engine, questions)
    st.subheader("Each ranker alone and fused")
    table, chart = st.columns(2, vertical_alignment="center")
    columns = ["method", "recall@1", "recall@3", "mrr"]
    table.dataframe(comparison[columns].round(3), hide_index=True,
                    use_container_width=True)
    with chart:
        show_figure(plot_comparison(comparison))
    if with_sweep:
        passage_size_experiment(brain, questions)


main()
