"""Measure search quality with questions whose answer location is known.

A question file is a CSV with the columns::

    question, expected_file, expected_page

``expected_page`` may be left empty for text/Markdown files. A search is a
*hit at k* when a passage from the expected file (and page) appears in the
top ``k`` results. Two standard metrics summarise a run:

* **Recall@k** - the share of questions that are hits at k;
* **MRR** (Mean Reciprocal Rank) - the average of ``1 / rank`` of the first
  correct passage (0 when it is not found in the top 10). An MRR of 1.0
  means the right passage was always first.
"""

import pandas as pd

from brainlite.chunker import build_passages
from brainlite.search_engine import RANKER_NAMES, SearchEngine


MAX_RANK = 10
REQUIRED_COLUMNS = ("question", "expected_file")


def load_questions(csv_path):
    """Read and validate a question CSV.

    Raises:
        ValueError: If a required column is missing.
    """
    questions = pd.read_csv(csv_path, comment="#")
    missing = [c for c in REQUIRED_COLUMNS if c not in questions.columns]
    if missing:
        raise ValueError(f"Question file is missing columns: {missing}")
    if "expected_page" not in questions.columns:
        questions["expected_page"] = pd.NA
    questions["expected_page"] = questions["expected_page"].astype("Int64")
    return questions


def is_match(result_row, expected_file, expected_page):
    """Return True if a result row is the expected source."""
    if result_row["file_name"] != expected_file:
        return False
    return pd.isna(expected_page) or int(result_row["page"]) == \
        int(expected_page)


def first_correct_rank(results, expected_file, expected_page):
    """Return the 1-based rank of the first correct result, or None."""
    for _, row in results.iterrows():
        if is_match(row, expected_file, expected_page):
            return int(row["rank"])
    return None


def evaluate(engine, questions, rankers=RANKER_NAMES):
    """Run every question and record where the right passage was found.

    Returns:
        A DataFrame with one row per question and the columns
        ``question, expected_file, expected_page, found_rank, top_result``.
    """
    rows = []
    for item in questions.itertuples():
        results = engine.search(item.question, MAX_RANK, rankers=rankers)
        rank = first_correct_rank(results, item.expected_file,
                                  item.expected_page)
        top = (f"{results.iloc[0]['file_name']} p.{results.iloc[0]['page']}"
               if len(results) else "(no results)")
        rows.append({"question": item.question,
                     "expected_file": item.expected_file,
                     "expected_page": item.expected_page,
                     "found_rank": rank, "top_result": top})
    return pd.DataFrame(rows)


def summarise(per_question, ks=(1, 3, 5)):
    """Compute Recall@k for each k and MRR from :func:`evaluate` output."""
    ranks = per_question["found_rank"]
    summary = {f"recall@{k}": float((ranks <= k).mean()) for k in ks}
    summary["mrr"] = float(ranks.fillna(0).map(
        lambda r: 1.0 / r if r else 0.0).mean())
    summary["questions"] = int(len(per_question))
    return summary


def compare_rankers(engine, questions):
    """Evaluate each ranker alone and all of them fused (an ablation)."""
    configurations = {name: (name,) for name in RANKER_NAMES}
    configurations["hybrid (RRF)"] = RANKER_NAMES
    rows = []
    for label, rankers in configurations.items():
        summary = summarise(evaluate(engine, questions, rankers))
        rows.append({"method": label, **summary})
    return pd.DataFrame(rows)


def sweep_chunk_sizes(pages, questions, settings, sizes=(60, 120, 200, 300)):
    """Re-index with several passage sizes and evaluate each one.

    This is the experiment from the proposal: too short a passage loses
    context, too long a passage becomes vague. The overlap is kept at a
    quarter of the passage size.
    """
    rows = []
    for size in sizes:
        trial = settings.with_changes(chunk_words=size,
                                      overlap_words=size // 4)
        passages = build_passages(pages, trial.chunk_words,
                                  trial.overlap_words)
        engine = SearchEngine(passages, trial)
        summary = summarise(evaluate(engine, questions))
        rows.append({"chunk_words": size, "passages": len(passages),
                     **summary})
    return pd.DataFrame(rows)
