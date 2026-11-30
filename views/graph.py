"""Knowledge graph page: documents, people and topics, and how they link."""

import streamlit as st

from brainlite import knowledge_graph
from brainlite.graph_view import show_graph
from brainlite.ui import (is_dark, page_header, require_brain, result_card,
                          section)


def graph_controls():
    """Draw the sliders and return ``(max_entities, min_shared)``."""
    left, right, _ = st.columns([2, 2, 1])
    max_entities = left.slider("Names shown", 5, 40, 25)
    min_shared = right.slider("Co-mentions needed for a link", 1, 5, 1)
    return max_entities, min_shared


def mentions_explorer(brain, entities):
    """Let the user pick an entity and list the passages that mention it."""
    section("Mentions", "Every passage that names a person or topic.")
    choice = st.selectbox("Name", entities["entity"].tolist(), index=None,
                          placeholder="Choose a person or topic",
                          label_visibility="collapsed")
    if not choice:
        return
    mask = brain.passages["text"].str.contains(choice, regex=False)
    matches = brain.passages[mask].copy()
    matches.insert(0, "rank", range(1, len(matches) + 1))
    st.html(f"<p class='cb-meta'>{len(matches)} passages</p>")
    for _, row in matches.iterrows():
        result_card(row, choice, show_ranks=False)


def main():
    """Render the knowledge graph page."""
    page_header("Knowledge graph", "Who and what, <em>connected</em>.",
                "People and topics found in your documents. Lines show "
                "which document mentions them; select a node to see its "
                "co-mentions, shown as dashed lines.")
    brain = require_brain()
    max_entities, min_shared = graph_controls()
    payload = knowledge_graph.graph_payload(brain.passages, max_entities,
                                            min_shared)
    show_graph(payload, is_dark(), title=brain.folder.name or "Collection")
    entities = knowledge_graph.entity_table(brain.passages)
    graph = knowledge_graph.build_graph(brain.passages, max_entities,
                                        min_shared)
    section("Rankings")
    left, right = st.columns(2, gap="large")
    left.html("<div class='cb-label'>Most mentioned</div>")
    left.dataframe(entities.head(25), hide_index=True,
                   use_container_width=True)
    right.html("<div class='cb-label'>Strongest co-mentions</div>")
    right.dataframe(knowledge_graph.strongest_links(graph), hide_index=True,
                    use_container_width=True)
    mentions_explorer(brain, entities)


main()
