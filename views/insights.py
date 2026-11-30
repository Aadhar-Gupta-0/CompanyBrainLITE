"""Insights page: the numbers and the shape of the document collection."""

import streamlit as st

from brainlite import analytics
from brainlite.ui import page_header, require_brain, section, stat_row


def show_chart(chart):
    """Draw an Altair chart in the app's theme, full column width."""
    st.altair_chart(chart, use_container_width=True, theme="streamlit")


def headline_numbers(brain):
    """Show the headline numbers as a row of large figures."""
    numbers = analytics.overview_numbers(brain.passages, brain.report)
    stat_row({label.capitalize(): f"{value:,}"
              for label, value in numbers.items()})


def composition(brain):
    """Files by type next to the largest documents."""
    section("Composition", "What the collection is made of.")
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.html("<div class='cb-label'>Files by type</div>")
        show_chart(analytics.plot_files_by_type(brain.passages))
        st.html("<div class='cb-label'>Passage length</div>")
        show_chart(analytics.plot_passage_lengths(brain.passages))
    with right:
        st.html("<div class='cb-label'>Largest documents, in words</div>")
        show_chart(analytics.plot_words_per_file(brain.passages))


def vocabulary(brain):
    """Most common words and where they appear."""
    section("Vocabulary", "The words that carry the collection, and the "
                          "documents they come from.")
    left, right = st.columns([2, 3], gap="large")
    with left:
        count = st.slider("Words shown", 5, 30, 15)
        show_chart(analytics.plot_top_terms(brain.passages, count))
    with right:
        st.html("<div class='cb-label'>Occurrences per document</div>")
        show_chart(analytics.plot_term_heatmap(brain.passages))


def tables(brain):
    """The raw numbers, for readers who want them."""
    section("Data", "Every document and every passage, as tables.")
    with st.expander("Documents"):
        st.dataframe(analytics.passages_per_file(brain.passages),
                     use_container_width=True, hide_index=True)
    with st.expander("Passages"):
        st.dataframe(brain.passages, use_container_width=True,
                     hide_index=True)


def main():
    """Render the insights page."""
    page_header("Insights", "Your collection, <em>at a glance</em>.",
                "Size, composition and vocabulary of the documents that "
                "were indexed.")
    brain = require_brain()
    headline_numbers(brain)
    if brain.report.skipped:
        st.caption("Skipped: " + ", ".join(
            f"{name} ({reason})"
            for name, reason in brain.report.skipped.items()))
    composition(brain)
    vocabulary(brain)
    tables(brain)


main()
