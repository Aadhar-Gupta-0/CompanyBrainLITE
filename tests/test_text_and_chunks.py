"""Tests for tokenising, sentence splitting, highlighting and chunking."""

from brainlite.chunker import build_passages, chunk_text
from brainlite.loaders import PageText
from brainlite.text_utils import (highlight_terms, light_stem, shorten,
                                  split_sentences, strip_question_phrases,
                                  tokenize)


def test_stemmer_maps_word_forms_to_one_stem():
    """Plurals and verb forms of the same word share a stem."""
    assert light_stem("meetings") == light_stem("meeting") == "meet"
    assert light_stem("policies") == light_stem("policy")
    assert light_stem("approved") == light_stem("approve")
    assert light_stem("status") == "status"
    assert light_stem("2026") == "2026"


def test_tokenize_drops_stopwords_and_short_words():
    """Stopwords and single letters are removed, the rest is stemmed."""
    assert tokenize("What is the leave policy?") == ["leav", "policy"]
    assert tokenize("e-mail a B", stem=False) == ["e-mail"]


def test_split_sentences_handles_lines_and_abbreviations():
    """Line breaks split sentences, but "Dr." does not."""
    text = "Contact Dr. Ines Moreau. She helps.\n- first bullet\n# Heading"
    assert split_sentences(text) == ["Contact Dr. Ines Moreau.",
                                     "She helps.", "first bullet",
                                     "Heading"]


def test_question_phrases_are_removed():
    """ "How long" should not search for the word "long"."""
    assert "long" not in tokenize(strip_question_phrases(
        "How long was the API down?"))


def test_highlight_marks_word_variants_and_escapes_html():
    """Highlighting matches stems and never lets HTML through."""
    html = highlight_terms("Our policies <b>matter</b>", "policy")
    assert "<mark>policies</mark>" in html
    assert "&lt;b&gt;" in html


def test_shorten_cuts_at_word_boundary():
    """Long text is cut at a space and gets an ellipsis."""
    assert shorten("one two three four", 9) == "one two…"
    assert shorten("short", 50) == "short"


def test_chunk_text_respects_size_and_overlap():
    """Passages stay near the target size and share overlapping text."""
    text = " ".join(f"Sentence number {i} is here." for i in range(40))
    passages = chunk_text(text, chunk_words=25, overlap_words=10)
    assert len(passages) > 3
    assert all(len(p.split()) <= 25 for p in passages)
    first_lines = passages[0].splitlines()
    assert passages[1].startswith("\n".join(first_lines[-2:]))


def test_chunk_text_of_empty_text_is_empty():
    """No text gives no passages."""
    assert chunk_text("") == []


def test_build_passages_gives_unique_ids_and_sources():
    """Every passage gets a unique id and keeps its file and page."""
    pages = [PageText("a.pdf", "pdf", 1, "", "Alpha beta gamma. " * 50),
             PageText("b.md", "md", 1, "Intro", "Delta epsilon.")]
    table = build_passages(pages, chunk_words=40, overlap_words=10)
    assert table["passage_id"].is_unique
    assert set(table["file_name"]) == {"a.pdf", "b.md"}
    assert table.loc[table["file_name"] == "b.md", "section"].iloc[0] == \
        "Intro"
