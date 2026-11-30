"""Statistics and charts about the document collection.

The functions in the first half return pandas DataFrames (easy to test and
to show as tables); the functions in the second half turn those tables into
matplotlib/seaborn figures for the "Collection Insights" page.
"""

from collections import Counter

import matplotlib

matplotlib.use("Agg")  # draw off-screen; Streamlit displays the figures

import matplotlib.pyplot as plt  # noqa: E402  (must follow matplotlib.use)
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from brainlite.text_utils import tokenize  # noqa: E402


PALETTE = "crest"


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


# ----------------------------------------------------------------- figures
def new_figure(width=7.0, height=3.6):
    """Create a figure and axes with the app's common style."""
    sns.set_theme(style="whitegrid", context="notebook")
    figure, axes = plt.subplots(figsize=(width, height))
    return figure, axes


def plot_files_by_type(passages):
    """Bar chart: number of files of each type."""
    figure, axes = new_figure(5, 4.5)
    data = files_by_type(passages)
    sns.barplot(data=data, x="file_type", y="files", hue="file_type",
                palette=PALETTE, legend=False, ax=axes)
    axes.set(xlabel="File type", ylabel="Files", title="Files by type")
    figure.tight_layout()
    return figure


def plot_passage_lengths(passages):
    """Histogram of passage lengths in words."""
    figure, axes = new_figure()
    sns.histplot(passages["n_words"], bins=25, color="#2a788e", ax=axes)
    axes.set(xlabel="Words per passage", ylabel="Passages",
             title="Passage length distribution")
    figure.tight_layout()
    return figure


def plot_top_terms(passages, count=20):
    """Horizontal bar chart of the most common words."""
    figure, axes = new_figure(7, 5)
    data = top_terms(passages, count)
    sns.barplot(data=data, y="term", x="count", hue="term",
                palette=PALETTE, legend=False, ax=axes)
    axes.set(xlabel="Occurrences", ylabel="", title="Most common words")
    figure.tight_layout()
    return figure


def plot_words_per_file(passages, count=15):
    """Horizontal bar chart of the largest files by word count."""
    figure, axes = new_figure(7, 4.5)
    data = passages_per_file(passages).head(count)
    sns.barplot(data=data, y="file_name", x="words", hue="file_name",
                palette=PALETTE, legend=False, ax=axes)
    axes.set(xlabel="Words", ylabel="", title="Largest documents")
    figure.tight_layout()
    return figure


def plot_term_heatmap(passages, count=12):
    """Heatmap: which of the top words appear in which file."""
    terms = top_terms(passages, count)["term"].tolist()
    matrix = term_by_file(passages, terms)
    figure, axes = new_figure(8, max(3, 0.38 * len(matrix) + 1.5))
    sns.heatmap(matrix, cmap="YlGnBu", annot=True, fmt="d", cbar=False,
                linewidths=0.5, ax=axes)
    axes.set(title="Where the most common words appear")
    figure.tight_layout()
    return figure
