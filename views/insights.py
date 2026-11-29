"""Collection insights page: numbers and charts about the documents."""

import matplotlib.pyplot as plt
import streamlit as st

from brainlite import analytics
from brainlite.ui import require_brain


def show_figure(figure):
    """Display a matplotlib figure and free its memory afterwards."""
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)


def headline_metrics(brain):
    """Show the headline numbers as a row of metric tiles."""
    numbers = analytics.overview_numbers(brain.passages, brain.report)
    for column, (label, value) in zip(st.columns(len(numbers)),
                                      numbers.items()):
        column.metric(label.capitalize(), f"{value:,}")


def main():
    """Render the insights page."""
    st.title("\U0001F4CA Collection insights")
    brain = require_brain()
    headline_metrics(brain)
    if brain.report.skipped:
        st.warning("Skipped: " + ", ".join(
            f"**{name}** ({reason})"
            for name, reason in brain.report.skipped.items()))
    files_tab, words_tab, table_tab = st.tabs(["Files", "Words", "Table"])
    with files_tab:
        left, right = st.columns([2, 3])
        with left:
            show_figure(analytics.plot_files_by_type(brain.passages))
        with right:
            show_figure(analytics.plot_words_per_file(brain.passages))
        left, _ = st.columns([3, 2])
        with left:
            show_figure(analytics.plot_passage_lengths(brain.passages))
    with words_tab:
        count = st.slider("Number of words", 5, 40, 20)
        show_figure(analytics.plot_top_terms(brain.passages, count))
        show_figure(analytics.plot_term_heatmap(brain.passages))
    with table_tab:
        st.dataframe(analytics.passages_per_file(brain.passages),
                     use_container_width=True, hide_index=True)
        st.dataframe(brain.passages, use_container_width=True,
                     hide_index=True)


main()
