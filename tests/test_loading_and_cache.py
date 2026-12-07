"""Tests for file loading, PDF cleaning and the passage cache."""

import os

from brainlite import CompanyBrain, Settings
from brainlite.loaders import (clean_pdf_pages, find_repeated_lines,
                               join_wrapped_lines, load_folder,
                               split_markdown_sections)
from brainlite.storage import PassageCache, folder_fingerprint

from conftest import SAMPLE_DOCS


def test_repeated_headers_and_page_numbers_are_removed():
    """A header on every page and "Page N of 3" footers disappear, but a
    sentence that only differs by a number between pages is kept."""
    body = "We sold {} bikes in the month covered by this page."
    pages = [f"ACME internal\n{body.format(n)}\nPage {n} of 3"
             for n in range(1, 4)]
    assert "ACME internal" in find_repeated_lines(pages)
    cleaned = clean_pdf_pages(pages)
    assert cleaned == [body.format(n) for n in range(1, 4)]


def test_body_words_on_one_word_lines_are_kept():
    """PDFs that put one word per line must not lose common words.

    Regression test: words such as "AI" and "in" occur on every page of
    such a PDF, but they are part of sentences, not headers, so only the
    real header at the top of each page may be removed.
    """
    words = "Doctors in clinics use AI in safety critical work".split()
    pages = ["Journal header\n" + "\n".join(words + [str(n)]) + "\nend"
             for n in range(1, 4)]
    cleaned = [" ".join(page.split()) for page in clean_pdf_pages(pages)]
    assert all("Journal header" not in page for page in cleaned)
    assert all("use AI in safety critical" in page for page in cleaned)


def test_wrapped_pdf_lines_are_joined_but_headings_kept():
    """Soft line breaks are joined; a short heading stays on its own."""
    lines = ["Overview",
             "Leave days that were carried over from last year expire on 1",
             "July of the following year."]
    assert join_wrapped_lines(lines) == (
        "Overview\nLeave days that were carried over from last year expire "
        "on 1 July of the following year.")


def test_markdown_is_split_into_sections():
    """Each heading starts a new section that keeps its title."""
    sections = split_markdown_sections("intro\n# A\none\n## B\ntwo")
    assert [title for title, _ in sections] == ["", "A", "B"]


def test_load_folder_reports_unreadable_files():
    """The empty file and the scanned PDF are skipped with a reason."""
    pages, report = load_folder(SAMPLE_DOCS)
    assert "scanned_receipt.pdf" in report.skipped
    assert "drafts_empty_note.txt" in report.skipped
    assert "employee_handbook.pdf" in report.loaded
    handbook = [p for p in pages if p.file_name == "employee_handbook.pdf"]
    assert len(handbook) == 5
    assert all("Employee Handbook - version" not in p.text for p in handbook)


def test_cache_is_reused_and_invalidated(tiny_folder, tmp_path_factory):
    """Unchanged folder -> cache hit; edited file -> cache miss."""
    cache = PassageCache(tmp_path_factory.mktemp("cache"))
    settings = Settings(cache_dir=cache.cache_dir)
    brain = CompanyBrain.open(tiny_folder, settings)
    assert cache.load(tiny_folder, settings.index_signature()) is not None
    notes = tiny_folder / "notes.md"
    notes.write_text("# Changed\nCompletely new text here.", "utf-8")
    os.utime(notes, (1, 1))
    assert cache.load(tiny_folder, settings.index_signature()) is None
    assert len(brain.passages) >= 2
    assert cache.clear() == 2


def test_fingerprint_changes_when_a_file_is_added(tiny_folder):
    """Adding a document changes the folder fingerprint."""
    before = folder_fingerprint(tiny_folder)
    (tiny_folder / "new.txt").write_text("Fresh notes.", encoding="utf-8")
    assert folder_fingerprint(tiny_folder) != before
