"""Company Brain Lite - Streamlit entry point.

Start the app from the project folder with::

    streamlit run app.py

This script draws the sidebar (folder choice and indexing status), stores
the loaded collection in ``st.session_state["brain"]`` and then runs the
page the user selected. The pages themselves live in the ``views`` folder.
"""

import streamlit as st

from brainlite.ui import apply_style, sidebar_collection, theme_toggle


PAGES = [
    st.Page("views/search.py", title="Search", icon=":material/search:",
            default=True),
    st.Page("views/ask.py", title="Ask the agent", url_path="ask",
            icon=":material/smart_toy:"),
    st.Page("views/insights.py", title="Collection insights",
            url_path="insights", icon=":material/bar_chart:"),
    st.Page("views/graph.py", title="Knowledge graph", url_path="graph",
            icon=":material/hub:"),
    st.Page("views/evaluation.py", title="Evaluation",
            url_path="evaluation", icon=":material/fact_check:"),
]


def main():
    """Configure the page, load the collection and run the chosen view."""
    st.set_page_config(page_title="Company Brain Lite", page_icon="\U0001F9E0",
                       layout="wide")
    apply_style()
    navigation = st.navigation(PAGES)
    st.sidebar.markdown("## \U0001F9E0 Company Brain Lite")
    st.sidebar.caption("Ask your folder a question. "
                       "Get the exact source back.")
    theme_toggle()
    st.session_state["brain"] = sidebar_collection()
    navigation.run()


main()
