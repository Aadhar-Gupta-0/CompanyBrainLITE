"""Split page texts into short, overlapping passages.

Why passages instead of whole files? A 30-page handbook mentions almost every
word somewhere, so ranking whole files is vague. Ranking passages of roughly
one paragraph lets us show the user *exactly* where the answer is.

Passages are built from whole sentences: sentences are added until the
target length is reached, and the last few sentences are repeated at the
start of the next passage (the overlap) so that no answer is lost at a
boundary. Sentences are joined with line breaks, so headings and bullet
points stay separate from the text around them.
"""

import pandas as pd

from brainlite.text_utils import split_sentences


PASSAGE_COLUMNS = ["passage_id", "file_name", "file_type", "page",
                   "section", "text", "n_words"]


def split_long_sentence(sentence, max_words):
    """Cut a sentence that alone exceeds ``max_words`` into word windows."""
    words = sentence.split()
    return [" ".join(words[start:start + max_words])
            for start in range(0, len(words), max_words)]


def sentence_units(text, max_words):
    """Return the sentences of ``text``, none longer than ``max_words``."""
    units = []
    for sentence in split_sentences(text):
        if len(sentence.split()) > max_words:
            units.extend(split_long_sentence(sentence, max_words))
        else:
            units.append(sentence)
    return units


def overlap_tail(sentences, overlap_words):
    """Return the last sentences whose total length fits ``overlap_words``."""
    tail, total = [], 0
    for sentence in reversed(sentences):
        total += len(sentence.split())
        if total > overlap_words:
            break
        tail.insert(0, sentence)
    return tail


def chunk_text(text, chunk_words=120, overlap_words=30):
    """Split one text into overlapping passages of about ``chunk_words``.

    Args:
        text: The text of one page or section.
        chunk_words: Target passage length in words.
        overlap_words: Maximum number of words repeated between passages.

    Returns:
        A list of passage strings (empty if the text is empty).
    """
    passages, current, current_words = [], [], 0
    for sentence in sentence_units(text, chunk_words):
        length = len(sentence.split())
        if current and current_words + length > chunk_words:
            passages.append("\n".join(current))
            current = overlap_tail(current, overlap_words)
            current_words = sum(len(s.split()) for s in current)
        current.append(sentence)
        current_words += length
    if current and (not passages or current_words > overlap_words):
        passages.append("\n".join(current))
    return passages


def build_passages(pages, chunk_words=120, overlap_words=30):
    """Turn a list of :class:`~brainlite.loaders.PageText` into a table.

    Returns:
        A pandas DataFrame with one row per passage and the columns in
        :data:`PASSAGE_COLUMNS`. ``passage_id`` is a short id such as
        ``P0042`` that the agent and the CLI use to refer to a passage.
    """
    rows = []
    for page in pages:
        for chunk in chunk_text(page.text, chunk_words, overlap_words):
            rows.append({
                "passage_id": f"P{len(rows) + 1:04d}",
                "file_name": page.file_name, "file_type": page.file_type,
                "page": page.page, "section": page.section,
                "text": chunk, "n_words": len(chunk.split()),
            })
    return pd.DataFrame(rows, columns=PASSAGE_COLUMNS)
