"""Search page: type a question, see the best passages with their source."""

import time

import streamlit as st

from brainlite.ui import page_header, require_brain, result_card


EXAMPLE_QUERIES = ["How many vacation days do I get?",
                   "Why was the API down in October?",
                   "Which payment provider did we choose?",
                   "What does the parameter b do in BM25?"]
RANKER_LABELS = {"BM25": "bm25", "TF-IDF": "tfidf", "LSA": "lsa"}


def search_controls(brain):
    """Draw the query box and options; return the chosen values."""
    initial = st.session_state.get("search_query",
                                   st.query_params.get("q", ""))
    query = st.text_input("Question", value=initial,
                          label_visibility="collapsed",
                          placeholder="Ask anything, for example: How "
                                      "quickly are expenses paid back?")
    left, middle, right = st.columns([1.1, 2, 2.4],
                                     vertical_alignment="bottom")
    top_k = left.number_input("Results", 1, 30, 5)
    chosen = middle.pills("Rankers", list(RANKER_LABELS),
                          selection_mode="multi",
                          default=list(RANKER_LABELS),
                          help="BM25 matches keywords, TF-IDF overall word "
                               "overlap, LSA related meaning. Their lists "
                               "are merged with Reciprocal Rank Fusion.")
    files = right.multiselect("Files", brain.file_names(),
                              placeholder="All files")
    return query, int(top_k), [RANKER_LABELS[c] for c in chosen], files


def example_buttons():
    """Show example questions as quiet text buttons."""
    st.html("<div class='cb-label' style='margin-top:1.6rem'>TRY</div>")
    for example in EXAMPLE_QUERIES:
        if st.button(example, type="tertiary",
                     icon=":material/arrow_forward:"):
            st.session_state["search_query"] = example
            st.rerun()


def show_results(results, query, seconds):
    """Show the result rows and a CSV download button."""
    if results.empty:
        st.html("<p class='cb-meta'>No passage contains these words. Try "
                "other words, or keep the LSA ranker switched on.</p>")
        return
    st.html(f"<p class='cb-meta'>{len(results)} passages · "
            f"{seconds * 1000:.0f} ms · numbers on the right are each "
            "ranker's own position before fusion</p>")
    for _, row in results.iterrows():
        result_card(row, query)
    st.download_button("Download as CSV",
                       results.to_csv(index=False).encode("utf-8"),
                       file_name="company_brain_results.csv",
                       mime="text/csv", type="tertiary",
                       icon=":material/download:")


def main():
    """Render the search page."""
    page_header("Search", "Find the <em>exact</em> passage.",
                "Hybrid keyword and meaning search across every document "
                "in your collection, with the file and page of each "
                "result.")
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
