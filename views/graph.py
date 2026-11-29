"""Knowledge graph page: which people and topics appear together."""

import matplotlib.pyplot as plt
import streamlit as st

from brainlite import knowledge_graph
from brainlite.ui import require_brain, result_card


def graph_controls():
    """Draw the sliders and return ``(max_nodes, min_shared)``."""
    left, right = st.columns(2)
    max_nodes = left.slider("Entities to show", 5, 60, 25)
    min_shared = right.slider("Minimum shared passages per link", 1, 5, 1)
    return max_nodes, min_shared


def mentions_explorer(brain, entities):
    """Let the user pick an entity and list the passages that mention it."""
    choice = st.selectbox("Show the passages that mention...",
                          entities["entity"].tolist(), index=None,
                          placeholder="Pick a person or topic")
    if not choice:
        return
    mask = brain.passages["text"].str.contains(choice, regex=False)
    matches = brain.passages[mask].copy()
    matches.insert(0, "rank", range(1, len(matches) + 1))
    st.caption(f"{len(matches)} passages mention **{choice}**.")
    for _, row in matches.iterrows():
        result_card(row, choice, show_ranks=False)


def main():
    """Render the knowledge graph page."""
    st.title("\U0001F578️ Knowledge graph")
    st.caption("Names and topics written with capital letters, connected "
               "when they appear in the same passage.")
    brain = require_brain()
    max_nodes, min_shared = graph_controls()
    graph = knowledge_graph.build_graph(brain.passages, max_nodes, min_shared)
    figure = knowledge_graph.plot_graph(graph)
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)
    entities = knowledge_graph.entity_table(brain.passages)
    left, right = st.columns(2)
    left.markdown("**Most mentioned**")
    left.dataframe(entities.head(25), hide_index=True,
                   use_container_width=True)
    right.markdown("**Strongest links**")
    right.dataframe(knowledge_graph.strongest_links(graph), hide_index=True,
                    use_container_width=True)
    mentions_explorer(brain, entities)


main()
