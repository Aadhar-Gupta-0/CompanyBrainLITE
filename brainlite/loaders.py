"""Read PDF, plain-text and Markdown files into clean page records.

PDFs are the messy part of the project. Extracted text often contains

* the same header or footer on every page ("Company - Confidential"),
* bare page numbers,
* words broken over two lines with a hyphen ("infor-\\nmation"),
* nothing at all, when a page is a scanned image.

:func:`clean_pdf_pages` repairs the first three problems. The fourth cannot
be repaired without OCR, so such files are reported back to the user in a
:class:`LoadReport` instead of disappearing silently.
"""

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

from brainlite.config import SUPPORTED_EXTENSIONS
from brainlite.text_utils import normalise_whitespace


MIN_CHARS_PER_FILE = 20
MIN_WRAPPED_LINE = 60
MAX_FOOTER_WORDS = 6
EDGE_LINES = 3
HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
PAGE_NUMBER_LINE = re.compile(
    r"^\s*(page\s*)?\d+(\s*(/|of)\s*\d+)?\s*$", re.IGNORECASE)


@dataclass
class PageText:
    """The text of one page (PDF) or one section (Markdown / text file).

    Attributes:
        file_name: File name relative to the indexed folder, e.g.
            ``notes/week1.md``.
        file_type: Lowercase extension without the dot (``pdf``, ``md``...).
        page: 1-based page number for PDFs; 1 for other files.
        section: Nearest Markdown heading, or an empty string.
        text: The cleaned text content.
    """

    file_name: str
    file_type: str
    page: int
    section: str
    text: str


@dataclass
class LoadReport:
    """What happened while reading a folder.

    Attributes:
        loaded: Names of files that produced text.
        skipped: Mapping of file name to the reason it was skipped.
    """

    loaded: list = field(default_factory=list)
    skipped: dict = field(default_factory=dict)


def discover_files(folder):
    """Return every supported file below ``folder``, sorted by path.

    Hidden files and folders (starting with a dot, e.g. the cache folder)
    are ignored.

    Raises:
        FileNotFoundError: If the folder does not exist.
    """
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"Folder not found: {root.resolve()}")
    files = []
    for path in root.rglob("*"):
        hidden = any(part.startswith(".") for part in
                     path.relative_to(root).parts)
        if path.is_file() and not hidden and \
                path.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(path)
    return sorted(files)


def read_text_file(path):
    """Read a text file, trying UTF-8 first and Windows-1252 as fallback."""
    raw_bytes = Path(path).read_bytes()
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("latin-1")


def read_pdf_pages(path):
    """Return the raw text of every page of a PDF (empty string if none)."""
    reader = PdfReader(str(path))
    return [page.extract_text() or "" for page in reader.pages]


def edge_positions(lines):
    """Return the indexes of the first and last few non-empty lines.

    Headers and footers only ever sit at the top or bottom of a page. Some
    PDFs (slide decks, Canva or Word exports) come out of pypdf with one
    word per line; without this limit, common words such as "and" or "AI"
    would repeat on every page and be deleted from the middle of sentences.
    """
    filled = [index for index, line in enumerate(lines) if line.strip()]
    return set(filled[:EDGE_LINES] + filled[-EDGE_LINES:])


def find_repeated_lines(pages, min_share=0.5):
    """Find lines that appear on many pages: those are headers/footers.

    A line counts as repeated if it occurs at the top or bottom (see
    :func:`edge_positions`) of at least ``min_share`` of the pages, and of
    at least two pages. See :func:`line_signature` for how "Page 3 of 9"
    and "Page 4 of 9" are recognised as the same line.
    """
    if len(pages) < 2:
        return set()
    counts = Counter()
    for page in pages:
        lines = page.splitlines()
        counts.update({line_signature(lines[index])
                       for index in edge_positions(lines)})
    threshold = max(2, min_share * len(pages))
    return {line for line, count in counts.items() if count >= threshold}


def line_signature(line):
    """Return the form of a line used to detect repeated headers/footers.

    In short lines (footers such as "Page 3 of 9") numbers are replaced by
    ``#``, so they match across pages. Longer lines must match exactly, so
    that real sentences that only differ in a number are never removed.
    """
    line = line.strip()
    if len(line.split()) <= MAX_FOOTER_WORDS:
        return re.sub(r"\d+", "#", line)
    return line


def clean_pdf_page(page_text, repeated_lines):
    """Remove headers, footers and page numbers, and re-join broken lines.

    A repeated line is only removed at the top or bottom of the page, so the
    same words inside the body text are always kept.
    """
    lines = page_text.splitlines()
    edges = edge_positions(lines)
    kept_lines = []
    for index, line in enumerate(lines):
        is_page_number = PAGE_NUMBER_LINE.match(line)
        is_header = index in edges and line_signature(line) in repeated_lines
        if is_page_number or is_header:
            continue
        kept_lines.append(line.rstrip())
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", "\n".join(kept_lines))
    return normalise_whitespace(join_wrapped_lines(text.split("\n")))


def is_wrapped(line, next_line):
    """Guess whether ``line`` continues on ``next_line`` (a soft break).

    PDF text has a line break wherever the original page wrapped. A break is
    treated as soft when the next line starts in lowercase, or when the line
    is long (so not a heading) and does not end a sentence.
    """
    if not line.strip() or not next_line.strip():
        return False
    ends_sentence = line.rstrip().endswith((".", ":", "!", "?"))
    return next_line.lstrip()[0].islower() or \
        (len(line) >= MIN_WRAPPED_LINE and not ends_sentence)


def join_wrapped_lines(lines):
    """Re-join lines that were only split by the PDF's page layout."""
    joined = []
    for line in lines:
        if joined and is_wrapped(joined[-1], line):
            joined[-1] = f"{joined[-1].rstrip()} {line.lstrip()}"
        else:
            joined.append(line)
    return "\n".join(joined)


def clean_pdf_pages(pages):
    """Clean every page of one PDF using the headers found across pages."""
    repeated_lines = find_repeated_lines(pages)
    return [clean_pdf_page(page, repeated_lines) for page in pages]


def split_markdown_sections(text):
    """Split Markdown into ``(heading, body)`` pairs, one per section.

    Text before the first heading gets an empty heading. Headings are kept
    inside the body as well, so the words of a heading are searchable.
    """
    sections = []
    heading, body_lines = "", []
    for line in text.splitlines():
        match = HEADING_PATTERN.match(line)
        if match and body_lines:
            sections.append((heading, "\n".join(body_lines)))
            body_lines = []
        if match:
            heading = match.group(2).strip()
        body_lines.append(line)
    sections.append((heading, "\n".join(body_lines)))
    return [(title, body) for title, body in sections if body.strip()]


def load_pdf(path, relative_name):
    """Turn one PDF into a list of :class:`PageText`, one per page."""
    cleaned_pages = clean_pdf_pages(read_pdf_pages(path))
    return [PageText(relative_name, "pdf", number, "", text)
            for number, text in enumerate(cleaned_pages, start=1)
            if text.strip()]


def load_text_like(path, relative_name):
    """Turn a ``.txt`` or ``.md`` file into one record per section."""
    file_type = path.suffix.lower().lstrip(".")
    text = read_text_file(path)
    if file_type in ("md", "markdown"):
        sections = split_markdown_sections(text)
    else:
        sections = [("", text)]
    return [PageText(relative_name, file_type, 1, heading,
                     normalise_whitespace(body))
            for heading, body in sections]


def load_file(path, root):
    """Load any supported file; the right reader is chosen by extension."""
    relative_name = path.relative_to(root).as_posix()
    if path.suffix.lower() == ".pdf":
        return load_pdf(path, relative_name)
    return load_text_like(path, relative_name)


def skip_reason(records):
    """Return why a file's records are unusable, or ``None`` if they are ok."""
    total_chars = sum(len(record.text.strip()) for record in records)
    if total_chars >= MIN_CHARS_PER_FILE:
        return None
    if total_chars == 0:
        return "no extractable text (empty file or scanned image?)"
    return f"only {total_chars} characters of text"


def load_folder(folder):
    """Read every supported file in a folder.

    Returns:
        A tuple ``(pages, report)``: a list of :class:`PageText` for all
        readable files and a :class:`LoadReport` explaining skipped files.
        A broken file never stops the whole run; it is only reported.
    """
    root = Path(folder)
    pages, report = [], LoadReport()
    for path in discover_files(root):
        name = path.relative_to(root).as_posix()
        try:
            records = load_file(path, root)
        except Exception as error:  # pypdf raises many different errors
            report.skipped[name] = f"could not be read ({error})"
            continue
        reason = skip_reason(records)
        if reason:
            report.skipped[name] = reason
        else:
            report.loaded.append(name)
            pages.extend(records)
    return pages, report
