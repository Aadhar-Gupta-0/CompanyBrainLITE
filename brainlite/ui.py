"""Shared Streamlit building blocks used by every page of the app.

Keeping these helpers in one module means the five pages do not repeat the
same code for loading the collection, drawing page headers, result rows,
answers or the theme switch. All visual styling lives in ``style.css``;
the colours it uses are filled in here for the active (light/dark) theme.
"""

import html
import json
import os
import re
import shutil
import uuid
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
PAGE_PATHS = ("", "ask", "insights", "graph", "evaluation")
PALETTES = {
    "light": {"text": "#1d1d1f", "muted": "#6e6e73", "line": "#e3e3e8",
              "surface": "#f5f5f7", "accent": "#0a7799",
              "accent-soft": "rgba(10, 119, 153, 0.13)"},
    "dark": {"text": "#f5f5f7", "muted": "#98989d", "line": "#2a2a2e",
             "surface": "#141416", "accent": "#5cc8ff",
             "accent-soft": "rgba(92, 200, 255, 0.17)"},
}
CITATION = re.compile(r"\[(\d+)\]")
THEME_SCRIPT = """<script>
(() => {
  const theme = JSON.stringify(%s);
  const here = window.location.pathname;
  const base = here.slice(0, here.length - %s.length);
  for (const page of %s) {
    const path = (base + "/" + page).replace(/[/]+/g, "/");
    window.localStorage.setItem("stActiveTheme-" + path + "-v2", theme);
  }
  window.localStorage.setItem("stActiveTheme-" + here + "-v2", theme);
  window.location.reload();
})();
</script>"""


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


def secrets_to_environment():
    """Copy hosted secrets (e.g. ``GEMINI_API_KEY``) into the environment.

    On Streamlit Community Cloud, API keys are stored as "secrets". The
    AI providers look for keys in environment variables, so this makes a
    hosted key work exactly like a key set on a laptop. Without a secrets
    file nothing happens.
    """
    try:
        items = dict(st.secrets)
    except Exception:  # no secrets file: running locally
        return
    for name, value in items.items():
        if isinstance(value, str) and name.isupper():
            os.environ.setdefault(name, value)


# ------------------------------------------------------------------ theme
def is_dark():
    """Return True when the browser currently shows the dark theme."""
    return getattr(st.context.theme, "type", None) == "dark"


def palette():
    """Return the colour palette of the active theme."""
    return PALETTES["dark" if is_dark() else "light"]


def apply_style():
    """Inject the stylesheet with the active theme's colour variables."""
    variables = "".join(f"--{name}: {value};"
                        for name, value in palette().items())
    css = STYLE_FILE.read_text(encoding="utf-8")
    st.html(f"<style>:root {{{variables}}}\n{css}</style>")


def remember_theme_choice():
    """Callback: remember which theme the user asked for."""
    st.session_state["theme_target"] = st.session_state["appearance"]


def theme_switch():
    """Sidebar switch between the light and the dark theme.

    Streamlit keeps the chosen theme in the browser's local storage, one
    entry per page. The switch writes that entry for every page of the app
    and reloads, so all built-in widgets, tables and charts change
    together.
    """
    target = st.session_state.pop("theme_target", None)
    current = "Dark" if is_dark() else "Light"
    st.session_state["appearance"] = target or current
    st.sidebar.segmented_control("Appearance", ["Light", "Dark"],
                                 key="appearance",
                                 on_change=remember_theme_choice)
    if target and target != current:
        page = str(getattr(st.context, "url", "") or "")
        page = page.split("?")[0].rstrip("/").rsplit("/", 1)[-1]
        page = page if page in PAGE_PATHS else ""
        st.html(THEME_SCRIPT % (json.dumps(target), json.dumps(page),
                                json.dumps(PAGE_PATHS)),
                unsafe_allow_javascript=True)


# ----------------------------------------------------------- typography
def page_header(eyebrow, title, subtitle=""):
    """Draw a page header: small label, large title, quiet subtitle.

    ``title`` may contain one ``<em>`` word, shown in the accent colour.
    """
    sub = f"<p class='cb-sub'>{subtitle}</p>" if subtitle else ""
    st.html(f"<div class='cb-header'><div class='cb-eyebrow'>{eyebrow}"
            f"</div><h1 class='cb-title'>{title}</h1>{sub}</div>")


def section(title, caption=""):
    """Draw a section heading with a hairline above it."""
    text = f"<p>{caption}</p>" if caption else ""
    st.html(f"<div class='cb-section'><h3>{title}</h3>{text}</div>")


def stat_row(numbers):
    """Draw a row of large numbers with small labels under them."""
    cells = "".join(
        f"<div class='cb-stat'><div class='cb-stat-value'>{value}</div>"
        f"<div class='cb-stat-label'>{html.escape(label)}</div></div>"
        for label, value in numbers.items())
    st.html(f"<div class='cb-stats'>{cells}</div>")


# --------------------------------------------------------------- sidebar
def sidebar_brand():
    """Draw the wordmark at the top of the sidebar."""
    st.sidebar.html("<div class='cb-brand'><span class='cb-brand-mark'>"
                    "</span>Company Brain <span class='lite'>Lite</span>"
                    "</div><p class='cb-tagline'>Ask your folder a "
                    "question. Get the exact source back.</p>")


def is_hosted():
    """Return True when the app runs as a public website.

    Streamlit Community Cloud runs apps from ``/mount/src``; any other host
    can set the environment variable ``BRAINLITE_HOSTED=1``. A public site
    must not let visitors read folders on the server's disk, so it only
    offers the sample collection and their own uploads.
    """
    return bool(os.environ.get("BRAINLITE_HOSTED")) or \
        Path("/mount/src").exists()


def save_uploads(uploaded_files):
    """Store this visitor's uploads in their own folder; return it.

    Every browser session gets a private folder, so visitors of a hosted
    app never see each other's files. The folder holds exactly the files
    currently uploaded.
    """
    session = st.session_state.setdefault("upload_id", uuid.uuid4().hex)
    folder = UPLOAD_FOLDER / session
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for uploaded in uploaded_files:
        (folder / Path(uploaded.name).name).write_bytes(uploaded.getvalue())
    return folder


def choose_folder():
    """Sidebar widgets to pick a folder path or upload files."""
    first = "Sample" if is_hosted() else "Folder"
    source = st.sidebar.segmented_control(
        "Source", [first, "Upload"], default=first,
        label_visibility="collapsed")
    if source == "Upload":
        uploaded = st.sidebar.file_uploader(
            "PDF, TXT or Markdown", type=["pdf", "txt", "md"],
            accept_multiple_files=True)
        return save_uploads(uploaded) if uploaded else None
    if source != "Folder":
        st.sidebar.caption("The sample documents of Orbitwise, a fictional "
                           "start-up. Choose Upload to try your own files.")
        return DEFAULT_FOLDER
    folder = st.sidebar.text_input(
        "Folder path", value=str(DEFAULT_FOLDER),
        help="Paste the full path of any folder. Sub-folders are included.")
    return Path(folder.strip().strip('"'))


def sidebar_collection():
    """Render the sidebar and return the loaded brain (or ``None``)."""
    st.sidebar.html("<div class='cb-label'>COLLECTION</div>")
    folder = choose_folder()
    with st.sidebar.expander("Indexing settings"):
        chunk_words = st.slider("Passage size (words)", 40, 300, 120, 20,
                                help="Shorter passages are more precise, "
                                     "longer ones keep more context.")
        if st.button("Re-index from scratch", use_container_width=True):
            load_brain.clear()
    if folder is None:
        st.sidebar.caption("Upload some files to begin.")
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
    skipped = (f"<br>{len(report.skipped)} skipped (no readable text)"
               if report.skipped else "")
    st.sidebar.html(f"<div class='cb-status'><b>{len(report.loaded)}</b> "
                    f"files · <b>{len(brain.passages)}</b> passages<br>"
                    f"indexed in {brain.build_seconds:.2f}s{skipped}</div>")
    if report.skipped:
        with st.sidebar.expander("Skipped files"):
            for name, reason in report.skipped.items():
                st.caption(f"**{name}** — {reason}")


# --------------------------------------------------------------- results
def location_parts(row):
    """Return ``(file, where)``: the file name and its page or section."""
    if str(row["file_name"]).endswith(".pdf"):
        return row["file_name"], f"Page {int(row['page'])}"
    return row["file_name"], row.get("section") or ""


def ranker_positions(row):
    """Return "BM25 1 · TF-IDF 2 · LSA 1": each ranker's own position."""
    parts = []
    for name, label in (("bm25", "BM25"), ("tfidf", "TF-IDF"),
                        ("lsa", "LSA")):
        rank = row.get(f"{name}_rank")
        parts.append(f"{label} {int(rank) if pd.notna(rank) else '–'}")
    return " · ".join(parts)


def result_card(row, query, show_ranks=True):
    """Draw one search result as a row with highlighted query words."""
    text = highlight_terms(row["text"], query).replace("\n", "<br>")
    file_name, where = location_parts(row)
    ranks = (f"<span class='cb-rankers'>{ranker_positions(row)}</span>"
             if show_ranks else "")
    st.html(f"""
    <article class="cb-result">
      <div class="cb-result-head">
        <span class="cb-rank">{int(row['rank']):02d}</span>
        <span class="cb-source">{html.escape(file_name)}</span>
        <span class="cb-where">{html.escape(str(where))}</span>{ranks}
      </div>
      <div class="cb-text">{text}</div>
    </article>""")


def render_answer(answer):
    """Show an answer with its confidence, its author and its sources."""
    method = ("Offline agent" if answer.method == "extractive"
              else answer.method)
    accent = " is-accent" if answer.confidence in ("high", "medium") else ""
    text = CITATION.sub(r"<span class='cb-cite'>[\1]</span>",
                        html.escape(answer.text))
    sources = "".join(f"<li><b>{c.number}</b>{html.escape(c.label())} "
                      f"<code>{c.passage_id}</code></li>"
                      for c in answer.citations)
    st.html(f"<div class='cb-answer-meta'><span class='cb-pill{accent}'>"
            f"{answer.confidence.capitalize()} confidence</span>"
            f"<span class='cb-pill'>{html.escape(method)}</span></div>"
            f"<div class='cb-answer'>{text}</div>"
            + (f"<ul class='cb-sources'>{sources}</ul>" if sources else ""))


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
