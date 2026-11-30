"""Statistics and charts about the document collection.

The functions in the first half return pandas DataFrames (easy to test and
to show as tables); the functions in the second half turn those tables into
Altair (Vega-Lite) charts for the "Insights" page. The charts take their
colours from the app's theme, so they match light and dark mode, and they
keep only what carries information: no frames, few grid lines, direct
labels.
"""

from collections import Counter

import altair as alt
import pandas as pd

from brainlite.text_utils import tokenize


AXIS = {"domain": False, "ticks": False, "labelPadding": 6,
        "titleFontWeight": 500, "titlePadding": 10}
BAR_HEIGHT = 26


# ------------------------------------------------------------------ tables
def overview_numbers(passages, report):
    """Return headline numbers about the collection as a dict."""
    return {"files indexed": len(report.loaded),
            "files skipped": len(report.skipped),
            "passages": len(passages),
            "words": int(passages["n_words"].sum()) if len(passages) else 0,
            "pages": int(passages[["file_name", "page"]]
                         .drop_duplicates().shape[0])}


def files_by_type(passages):
    """Count distinct files per file type (pdf, md, txt...)."""
    files = passages[["file_name", "file_type"]].drop_duplicates()
    counts = files["file_type"].value_counts().rename_axis("file_type")
    return counts.reset_index(name="files")


def passages_per_file(passages):
    """Return passages and words per file, largest first."""
    table = passages.groupby("file_name").agg(
        passages=("passage_id", "count"), words=("n_words", "sum"),
        pages=("page", "max"))
    return table.sort_values("words", ascending=False).reset_index()


def top_terms(passages, count=20, stem=False):
    """Return the most frequent meaningful words in the collection."""
    counter = Counter()
    for text in passages["text"]:
        counter.update(tokenize(text, stem=stem))
    return pd.DataFrame(counter.most_common(count), columns=["term", "count"])


def term_by_file(passages, terms):
    """Return a file x term matrix of how often each term occurs."""
    rows = {}
    for file_name, group in passages.groupby("file_name"):
        tokens = Counter(token for text in group["text"]
                         for token in tokenize(text, stem=False))
        rows[file_name] = [tokens.get(term, 0) for term in terms]
    return pd.DataFrame.from_dict(rows, orient="index", columns=terms)


# ------------------------------------------------------------------ charts
def finish(chart, height):
    """Apply the shared, minimal look to a chart."""
    return chart.properties(height=height).configure_view(
        strokeWidth=0).configure_axis(**AXIS)


def ranked_bars(data, label, value, title):
    """Horizontal bars, largest first, with the value printed at the end."""
    base = alt.Chart(data).encode(
        y=alt.Y(f"{label}:N", sort="-x", title=None,
                axis=alt.Axis(labelLimit=260, labelOverlap=False)),
        x=alt.X(f"{value}:Q", title=title,
                axis=alt.Axis(grid=True, tickCount=4)))
    bars = base.mark_bar(cornerRadiusEnd=2, height=BAR_HEIGHT * 0.42)
    labels = base.mark_text(align="left", dx=5, fontSize=11,
                            opacity=0.7).encode(text=f"{value}:Q")
    return finish(alt.layer(bars, labels),
                  max(120, BAR_HEIGHT * len(data)))


def plot_files_by_type(passages):
    """Bar chart: number of files of each type."""
    data = files_by_type(passages)
    data["file_type"] = data["file_type"].str.upper()
    return ranked_bars(data, "file_type", "files", "Files")


def plot_passage_lengths(passages):
    """Histogram of passage lengths in words."""
    chart = alt.Chart(passages).mark_bar(
        cornerRadiusTopLeft=2, cornerRadiusTopRight=2, opacity=0.85,
        binSpacing=3).encode(
        x=alt.X("n_words:Q", bin=alt.Bin(maxbins=20),
                title="Words per passage"),
        y=alt.Y("count():Q", title="Passages",
                axis=alt.Axis(grid=True, tickCount=4)))
    return finish(chart, 240)


def plot_top_terms(passages, count=20):
    """Horizontal bar chart of the most common words."""
    return ranked_bars(top_terms(passages, count), "term", "count",
                       "Occurrences")


def plot_words_per_file(passages, count=15):
    """Horizontal bar chart of the largest files by word count."""
    data = passages_per_file(passages).head(count)
    return ranked_bars(data, "file_name", "words", "Words")


def plot_term_heatmap(passages, count=12):
    """Heatmap: which of the top words appear in which file."""
    terms = top_terms(passages, count)["term"].tolist()
    matrix = term_by_file(passages, terms).rename_axis("file").reset_index()
    data = matrix.melt(id_vars="file", var_name="term", value_name="count")
    base = alt.Chart(data).encode(
        x=alt.X("term:N", sort=terms, title=None,
                axis=alt.Axis(labelAngle=-40, orient="top",
                              labelOverlap=False)),
        y=alt.Y("file:N", title=None,
                axis=alt.Axis(labelLimit=260, labelOverlap=False)))
    cells = base.mark_rect(cornerRadius=2, stroke=None).encode(
        color=alt.Color("count:Q", legend=None))
    text = base.mark_text(fontSize=10).encode(
        text=alt.condition("datum.count > 0", "count:Q", alt.value("")),
        color=alt.condition("datum.count > 4", alt.value("white"),
                            alt.value("#86868b")))
    return finish(alt.layer(cells, text), 28 * len(matrix) + 20)
