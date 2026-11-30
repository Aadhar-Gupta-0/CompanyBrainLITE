"""Company Brain Lite - Streamlit entry point.

Start the app from the project folder with::

    streamlit run app.py

This script draws the sidebar (folder choice and indexing status), stores
the loaded collection in ``st.session_state["brain"]`` and then runs the
page the user selected. The pages themselves live in the ``views`` folder.
"""

import streamlit as st

from brainlite.ui import (apply_style, secrets_to_environment,
                          sidebar_brand, sidebar_collection,
                          theme_switch)


PAGES = [
    st.Page("views/search.py", title="Search", default=True),
    st.Page("views/ask.py", title="Ask", url_path="ask"),
    st.Page("views/insights.py", title="Insights", url_path="insights"),
    st.Page("views/graph.py", title="Knowledge graph", url_path="graph"),
    st.Page("views/evaluation.py", title="Evaluation",
            url_path="evaluation"),
]


def main():
    """Configure the page, load the collection and run the chosen view."""
    st.set_page_config(page_title="Company Brain Lite", layout="wide")
    secrets_to_environment()
    apply_style()
    navigation = st.navigation(PAGES, position="top")
    sidebar_brand()
    st.session_state["brain"] = sidebar_collection()
    st.sidebar.divider()
    theme_switch()
    navigation.run()


main()
