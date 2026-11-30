"""Build a graph of which people and topics appear together.

An *entity* here is a run of capitalised words that is not at the start of a
sentence, for example "Maya Chen" or "Payments Team". Two entities are
connected when they occur in the same passage; the more passages they share,
the thicker the edge. The result is a quick map of "who works on what" that
is computed entirely from the documents, with no external model.
"""

import re
from collections import Counter
from itertools import combinations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from brainlite.text_utils import STOPWORDS, split_sentences  # noqa: E402


CAPITALISED_RUN = re.compile(r"\b[A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*")
IGNORED_ENTITIES = frozenset({
    "The", "This", "That", "These", "Page", "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday", "January", "February",
    "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December", "Q1", "Q2", "Q3", "Q4", "Note",
    "Notes", "Action", "Actions", "Decision", "Decisions", "Owner", "Yes",
    "No", "If", "When", "We", "Our", "All", "Each", "For", "In", "On",
})


def clean_entity(candidate):
    """Strip ignored leading/trailing words; return None if nothing left."""
    words = candidate.split()
    while words and (words[0] in IGNORED_ENTITIES or
                     words[0].lower() in STOPWORDS):
        words.pop(0)
    while words and words[-1] in IGNORED_ENTITIES:
        words.pop()
    entity = " ".join(words)
    return entity if len(entity) > 2 else None


def extract_entities(text):
    """Return the set of capitalised entities in a passage.

    A single capitalised word at the start of a sentence is skipped, because
    it is capitalised for grammatical reasons only ("Riders can ..."). A run
    of several capitalised words at the start ("Tomas Ruiz argued ...") is
    kept, after removing ignored leading words such as "The".
    """
    entities = set()
    for sentence in split_sentences(text):
        for match in CAPITALISED_RUN.finditer(sentence):
            if match.start() == 0 and " " not in match.group(0):
                continue
            entity = clean_entity(match.group(0))
            if entity:
                entities.add(entity)
    return entities


def entity_table(passages):
    """Return entities with the number of passages and files they appear in.
    """
    passage_counts, file_sets = Counter(), {}
    for row in passages.itertuples():
        for entity in extract_entities(row.text):
            passage_counts[entity] += 1
            file_sets.setdefault(entity, set()).add(row.file_name)
    rows = [{"entity": entity, "passages": count,
             "files": len(file_sets[entity])}
            for entity, count in passage_counts.items()]
    table = pd.DataFrame(rows, columns=["entity", "passages", "files"])
    return table.sort_values(["passages", "entity"],
                             ascending=[False, True]).reset_index(drop=True)


def build_graph(passages, max_nodes=30, min_shared=2):
    """Build a weighted co-occurrence graph of the most frequent entities.

    Args:
        passages: The passage DataFrame.
        max_nodes: Keep only this many most frequent entities.
        min_shared: Minimum number of shared passages for an edge.

    Returns:
        A ``networkx.Graph``; node attribute ``count`` = passages mentioning
        the entity, edge attribute ``weight`` = passages shared.
    """
    top = entity_table(passages).head(max_nodes)
    keep = set(top["entity"])
    pair_counts = Counter()
    for text in passages["text"]:
        present = sorted(extract_entities(text) & keep)
        pair_counts.update(combinations(present, 2))
    graph = nx.Graph()
    for entity, count in zip(top["entity"], top["passages"]):
        graph.add_node(entity, count=int(count))
    for (first, second), shared in pair_counts.items():
        if shared >= min_shared:
            graph.add_edge(first, second, weight=shared)
    graph.remove_nodes_from(list(nx.isolates(graph)))
    return graph


def strongest_links(graph, count=15):
    """Return the heaviest edges as a DataFrame."""
    rows = [{"entity A": a, "entity B": b, "shared passages": d["weight"]}
            for a, b, d in graph.edges(data=True)]
    table = pd.DataFrame(rows, columns=["entity A", "entity B",
                                        "shared passages"])
    return table.sort_values("shared passages", ascending=False) \
        .head(count).reset_index(drop=True)


def compact_layout(graph):
    """Place the nodes so that close entities sit close together.

    Kamada-Kawai places nodes at distances that follow the shortest paths.
    Separate groups get a fixed, larger distance, so they stay apart
    without drifting to the edge of the picture.
    """
    lengths = dict(nx.all_pairs_shortest_path_length(graph))
    far = max(max(row.values()) for row in lengths.values()) + 1
    distances = {a: {b: lengths[a].get(b, far) for b in graph}
                 for a in graph}
    return nx.kamada_kawai_layout(graph, dist=distances)


def spread_labels(layout, rounds=300, char_width=0.017, height=0.1):
    """Push nodes apart until their text labels no longer overlap.

    Each label is treated as a box as wide as its text; every round,
    overlapping pairs move away from each other a little.
    """
    names = list(layout)
    points = np.array([layout[name] for name in names], dtype=float)
    widths = np.array([char_width * len(name) + 0.05 for name in names])
    for _ in range(rounds):
        delta = points[:, None, :] - points[None, :, :]
        half_widths = (widths[:, None] + widths[None, :]) / 2
        overlap_x = half_widths - abs(delta[..., 0])
        overlap_y = height - abs(delta[..., 1])
        clash = (overlap_x > 0) & (overlap_y > 0)
        np.fill_diagonal(clash, False)
        if not clash.any():
            break
        direction = np.where(delta[..., 1] >= 0, 1.0, -1.0) * clash
        points[:, 1] += 0.25 * (direction * overlap_y).sum(axis=1)
    return dict(zip(names, points))


def plot_graph(graph):
    """Draw the graph; node size = mentions, edge width = shared passages."""
    figure, axes = plt.subplots(figsize=(11, 6.5))
    axes.axis("off")
    if graph.number_of_nodes() == 0:
        axes.text(0.5, 0.5, "Not enough shared entities to draw a graph.",
                  ha="center", va="center")
        return figure
    layout = spread_labels(compact_layout(graph))
    sizes = [250 + 90 * graph.nodes[n]["count"] for n in graph.nodes]
    widths = [0.6 + 0.8 * graph.edges[e]["weight"] for e in graph.edges]
    nx.draw_networkx_edges(graph, layout, width=widths, alpha=0.5,
                           edge_color="#20c997", ax=axes)
    nx.draw_networkx_nodes(graph, layout, node_size=sizes, alpha=0.9,
                           node_color="#5c7cfa", ax=axes)
    nx.draw_networkx_labels(graph, layout, font_size=9, ax=axes,
                            bbox={"facecolor": "white", "alpha": 0.85,
                                  "edgecolor": "none", "pad": 1})
    figure.tight_layout()
    return figure
