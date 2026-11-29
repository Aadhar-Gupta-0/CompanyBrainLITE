"""Shared Streamlit building blocks used by every page of the app.

Keeping these helpers in one module means the five pages do not repeat the
same code for loading the collection, drawing result cards or showing
citations.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

from brainlite.brain import CompanyBrain
from brainlite.config import Settings
from brainlite.storage import folder_fingerprint
from brainlite.text_utils import highlight_terms


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FOLDER = PROJECT_ROOT / "sample_docs"
UPLOAD_FOLDER = PROJECT_ROOT / ".brainlite_cache" / "uploads"
STYLE_FILE = Path(__file__).with_name("style.css")
CONFIDENCE_COLOURS = {"high": "green", "medium": "orange", "low": "red",
                      "none": "gray"}


@st.cache_resource(show_spinner="Reading and indexing your documents...")
def load_brain(folder, chunk_words, fingerprint):
    """Open a folder once and keep the index in memory.

    Streamlit re-runs the whole script after every click. This function is
    cached on its arguments, so the documents are only re-indexed when the
    folder, the passage size or the folder's *fingerprint* (its files and
    their modification times) changes.
    """
    settings = Settings(chunk_words=chunk_words,
                        overlap_words=chunk_words // 4,
                        cache_dir=PROJECT_ROOT / ".brainlite_cache")
    return CompanyBrain.open(folder, settings)


def apply_style():
    """Inject the app's small custom stylesheet."""
    st.html(f"<style>{STYLE_FILE.read_text(encoding='utf-8')}</style>")


def save_uploads(uploaded_files):
    """Store uploaded files in the upload folder and return that folder."""
    UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
    for uploaded in uploaded_files:
        (UPLOAD_FOLDER / Path(uploaded.name).name).write_bytes(
            uploaded.getvalue())
    return UPLOAD_FOLDER


def choose_folder():
    """Sidebar widgets to pick a folder path or upload files."""
    source = st.sidebar.radio("Documents", ["Folder on this computer",
                                            "Upload files"],
                              horizontal=True, label_visibility="collapsed")
    if source == "Upload files":
        uploaded = st.sidebar.file_uploader(
            "PDF, TXT or Markdown", type=["pdf", "txt", "md"],
            accept_multiple_files=True)
        return save_uploads(uploaded) if uploaded else None
    folder = st.sidebar.text_input(
        "Folder path", value=str(DEFAULT_FOLDER),
        help="Paste the full path of any folder. Sub-folders are included.")
    return Path(folder.strip().strip('"'))


def sidebar_collection():
    """Render the sidebar and return the loaded brain (or ``None``)."""
    st.sidebar.markdown("### \U0001F4C2 Your collection")
    folder = choose_folder()
    with st.sidebar.expander("Indexing settings"):
        chunk_words = st.slider("Passage size (words)", 40, 300, 120, 20,
                                help="Shorter passages are more precise, "
                                     "longer ones keep more context.")
        if st.button("Re-index from scratch", use_container_width=True):
            load_brain.clear()
    if folder is None:
        st.sidebar.info("Upload some files to begin.")
        return None
    try:
        brain = load_brain(str(folder), chunk_words,
                           folder_fingerprint(folder))
    except FileNotFoundError:
        st.sidebar.error(f"Folder not found:\n\n`{folder}`")
        return None
    show_collection_summary(brain)
    return brain


def show_collection_summary(brain):
    """Show indexed/skipped file counts in the sidebar."""
    report = brain.report
    st.sidebar.success(f"**{len(report.loaded)}** files · "
                       f"**{len(brain.passages)}** passages · "
                       f"indexed in {brain.build_seconds:.2f}s")
    if report.skipped:
        with st.sidebar.expander(f"⚠️ {len(report.skipped)} file(s)"
                                 " skipped"):
            for name, reason in report.skipped.items():
                st.markdown(f"**{name}** — {reason}")


def location_label(row):
    """Return "file · p. 3" for PDFs and "file · § section"
    otherwise."""
    if str(row["file_name"]).endswith(".pdf"):
        return f"{row['file_name']} · p. {int(row['page'])}"
    section = row.get("section") or ""
    return f"{row['file_name']}" + (f" · § {section}"
                                    if section else "")


def ranker_badges(row):
    """Return small HTML badges with each ranker's own position."""
    badges = []
    for name, label in (("bm25", "BM25"), ("tfidf", "TF-IDF"),
                        ("lsa", "LSA")):
        rank = row.get(f"{name}_rank")
        text = f"#{int(rank)}" if pd.notna(rank) else "–"
        badges.append(f"<span class='badge'>{label} {text}</span>")
    return " ".join(badges)


def result_card(row, query, show_ranks=True):
    """Draw one search result as a card with highlighted query words."""
    text = highlight_terms(row["text"], query).replace("\n", "<br>")
    ranks = ranker_badges(row) if show_ranks else ""
    st.html(f"""
    <div class="result-card">
      <div class="result-head">
        <span class="result-rank">{int(row['rank'])}</span>
        <span class="result-source">{location_label(row)}</span>
        <span class="result-score">{ranks}</span>
      </div>
      <div class="result-text">{text}</div>
    </div>""")


def render_answer(answer):
    """Show an answer with a confidence badge and a list of sources."""
    colour = CONFIDENCE_COLOURS.get(answer.confidence, "gray")
    method = "Claude" if answer.method == "claude" else "offline agent"
    st.markdown(f":{colour}-badge[confidence: {answer.confidence}] "
                f":gray-badge[{method}]")
    st.markdown(answer.text)
    if answer.citations:
        sources = "  \n".join(f"**[{c.number}]** {c.label()}"
                              f" · `{c.passage_id}`"
                              for c in answer.citations)
        st.caption(sources)


def require_brain():
    """Return the brain stored by ``app.py`` or stop the page politely."""
    brain = st.session_state.get("brain")
    if brain is None:
        st.info("Choose a folder (or upload files) in the sidebar to start.")
        st.stop()
    if brain.passages.empty:
        st.warning("No readable text was found in this folder.")
        st.stop()
    return brain
