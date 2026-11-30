"""Search page: type a question, see the best passages with their source."""

import time

import streamlit as st

from brainlite.ui import require_brain, result_card


EXAMPLE_QUERIES = ["How many vacation days do I get?",
                   "Why was the API down in October?",
                   "Which payment provider did we choose?",
                   "What does the parameter b do in BM25?"]
RANKER_LABELS = {"BM25 · keywords": "bm25", "TF-IDF · overlap": "tfidf",
                 "LSA · meaning": "lsa"}


def search_controls(brain):
    """Draw the query box and options; return the chosen values."""
    initial = st.session_state.get("search_query",
                                   st.query_params.get("q", ""))
    query = st.text_input("Your question", value=initial,
                          placeholder="e.g. How quickly are expenses paid "
                                      "back?")
    left, middle, right = st.columns([1, 3, 2], vertical_alignment="bottom")
    top_k = left.number_input("Results", 1, 30, 5)
    chosen = middle.pills("Rankers to fuse", list(RANKER_LABELS),
                          selection_mode="multi",
                          default=list(RANKER_LABELS))
    files = right.multiselect("Only these files", brain.file_names(),
                              placeholder="All files")
    return query, int(top_k), [RANKER_LABELS[c] for c in chosen], files


def example_buttons():
    """Show clickable example questions for a quick start."""
    st.caption("Try one of these:")
    columns = st.columns(2)
    for number, example in enumerate(EXAMPLE_QUERIES):
        if columns[number % 2].button(example, use_container_width=True,
                                      icon=":material/arrow_outward:"):
            st.session_state["search_query"] = example
            st.rerun()


def show_results(results, query, seconds):
    """Show the result cards and a CSV download button."""
    if results.empty:
        st.warning("No passage contains these words. Try synonyms, or "
                   "switch on the LSA ranker.")
        return
    st.caption(f"{len(results)} passages in {seconds * 1000:.0f} ms. "
               "Badges show each ranker's own position before fusion.")
    for _, row in results.iterrows():
        result_card(row, query)
    st.download_button("Download results as CSV",
                       results.to_csv(index=False).encode("utf-8"),
                       file_name="company_brain_results.csv",
                       mime="text/csv", icon=":material/download:")


def main():
    """Render the search page."""
    st.title("\U0001F50E Search your documents")
    brain = require_brain()
    query, top_k, rankers, files = search_controls(brain)
    if not query.strip():
        example_buttons()
        return
    if not rankers:
        st.error("Select at least one ranker.")
        return
    started = time.perf_counter()
    results = brain.search(query, top_k, rankers, files or None)
    show_results(results, query, time.perf_counter() - started)


main()
