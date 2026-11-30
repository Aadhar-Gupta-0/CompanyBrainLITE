"""Show the interactive knowledge graph inside the Streamlit app.

The drawing itself is a self-contained HTML/JavaScript canvas
(``graph_view.html``) in the visual language of the cIAo "Atlas" view:
a breathing particle sphere for the collection, columns for documents,
people and topics, and thin metallic connection lines. This module only
fills the template with the graph data and the active theme.
"""

import json
from pathlib import Path

from streamlit.components.v1 import html as embed_html


TEMPLATE = Path(__file__).with_name("graph_view.html")


def build_page(payload, theme, title="Collection"):
    """Return the complete HTML page for a graph payload.

    ``</`` is escaped inside the JSON so a document name can never close
    the script tag early.

    >>> "Maya" in build_page({"nodes": [{"name": "Maya"}], "links": []},
    ...                      "light")
    True
    """
    data = dict(payload, title=title)
    text = json.dumps(data).replace("</", "<\\/")
    page = TEMPLATE.read_text(encoding="utf-8")
    return page.replace("__DATA__", text).replace("__THEME__",
                                                  json.dumps(theme))


def show_graph(payload, dark, height=660, title="Collection"):
    """Embed the interactive graph in the current Streamlit page."""
    embed_html(build_page(payload, "dark" if dark else "light", title),
               height=height)
