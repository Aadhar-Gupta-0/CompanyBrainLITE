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

import networkx as nx
import pandas as pd

from brainlite.text_utils import STOPWORDS, split_sentences


CAPITALISED_RUN = re.compile(r"\b[A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*")
IGNORED_ENTITIES = frozenset({
    "The", "This", "That", "These", "Page", "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday", "January", "February",
    "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December", "Q1", "Q2", "Q3", "Q4", "Note",
    "Notes", "Action", "Actions", "Decision", "Decisions", "Owner", "Yes",
    "No", "If", "When", "We", "Our", "All", "Each", "For", "In", "On",
})


NAME_WORD = re.compile(r"^[A-Z][a-z]+$")
NOT_A_SURNAME = frozenset({
    "Pass", "Union", "University", "Native", "Promoter", "Score", "Handbook",
    "Report", "Fusion", "Rank", "Team", "Board", "Day", "Week", "Office",
    "Portal", "Card", "City", "Station", "Library", "Studio", "Centre",
    "Center", "Group", "School", "App", "Service", "Policy", "Plan", "Store",
    "Street", "Road", "Lab", "Labs", "Bank", "Cloud", "Search", "Swap",
    "Checklist", "Retrospective", "Kickoff", "Review", "Support", "Manager"})
DOCUMENT_LIMIT = 16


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


def entity_kind(entity):
    """Guess whether an entity is a person ("Maya Chen") or a topic.

    A person is two capitalised words such as a first name and a surname,
    where the second word is not a common noun like "University".

    >>> entity_kind("Maya Chen"), entity_kind("Northbridge University")
    ('person', 'topic')
    """
    words = entity.split()
    if (len(words) == 2 and all(NAME_WORD.match(w) for w in words)
            and words[1] not in NOT_A_SURNAME):
        return "person"
    return "topic"


def mentions_by_file(passages, entities):
    """Return ``{(file, entity): passages}`` for the given entities."""
    counts = Counter()
    for row in passages.itertuples():
        for entity in extract_entities(row.text) & entities:
            counts[(row.file_name, entity)] += 1
    return counts


def graph_payload(passages, max_entities=25, min_shared=1):
    """Return the nodes and links drawn by the interactive graph.

    The picture has four stages, left to right: the collection, its
    documents, the people and the topics. Documents are linked to the
    entities they mention; entities that appear in the same passage are
    linked to each other ("co-mentioned").
    """
    top = entity_table(passages).head(max_entities)
    keep = set(top["entity"])
    mentions = mentions_by_file(passages, keep)
    sizes = passages.groupby("file_name")["n_words"].sum()
    files = sorted({f for f, _ in mentions}, key=lambda f: -sizes[f])
    files = files[:DOCUMENT_LIMIT]
    nodes = [{"id": f"doc:{f}", "name": f.rsplit("/", 1)[-1], "path": f,
              "kind": "document", "count": int(sizes[f])} for f in files]
    nodes += [{"id": f"ent:{e}", "name": e, "kind": entity_kind(e),
               "count": int(c), "files": int(n)}
              for e, c, n in top.itertuples(index=False)]
    links = [{"source": f"doc:{f}", "target": f"ent:{e}", "weight": int(n),
              "type": "mention"}
             for (f, e), n in mentions.items() if f in files]
    graph = build_graph(passages, max_entities, min_shared)
    links += [{"source": f"ent:{a}", "target": f"ent:{b}",
               "weight": int(d["weight"]), "type": "related"}
              for a, b, d in graph.edges(data=True)]
    return {"nodes": nodes, "links": links}
