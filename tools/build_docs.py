"""Build ``overview.pdf`` (the user manual) and ``AI_statement.pdf``.

The evaluation numbers in the manual are computed while building, from the
real search engine and the sample questions, so the document always matches
the code. Requires ``reportlab`` (see ``requirements-dev.txt``)::

    python tools/build_docs.py
"""

import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                Preformatted, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from brainlite import CompanyBrain, Settings  # noqa: E402
from docs_content import AI_STATEMENT, MANUAL_SECTIONS  # noqa: E402


SCREENSHOTS = PROJECT_ROOT / "docs" / "screenshots"
QUESTIONS = PROJECT_ROOT / "eval" / "sample_questions.csv"
ACCENT = colors.HexColor("#3b5bdb")
CONTENT_WIDTH = A4[0] - 4 * cm
COLUMN_SHARES = {2: [0.3, 0.7], 3: [0.13, 0.27, 0.6]}
BODY_CELL = ParagraphStyle("Cell", fontName="Helvetica", fontSize=8.5,
                           leading=11)
HEADER_CELL = ParagraphStyle("HeaderCell", parent=BODY_CELL,
                             fontName="Helvetica-Bold",
                             textColor=colors.white)


def make_styles():
    """Return the paragraph styles used by both documents."""
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("Cover", parent=styles["Title"], fontSize=26,
                              leading=32, textColor=ACCENT))
    styles.add(ParagraphStyle("Sub", parent=styles["Normal"], fontSize=12,
                              leading=16, alignment=TA_CENTER,
                              textColor=colors.HexColor("#555555")))
    styles.add(ParagraphStyle("H1", parent=styles["Heading1"],
                              textColor=ACCENT, spaceBefore=10,
                              keepWithNext=1))
    styles.add(ParagraphStyle("H2", parent=styles["Heading2"],
                              spaceBefore=6, keepWithNext=1))
    styles.add(ParagraphStyle("Body", parent=styles["BodyText"],
                              fontSize=10, leading=14.5, spaceAfter=5))
    styles.add(ParagraphStyle("Caption", parent=styles["Italic"],
                              fontSize=8.5, alignment=TA_CENTER,
                              textColor=colors.HexColor("#666666")))
    styles.add(ParagraphStyle("CodeBlock", parent=styles["Code"],
                              fontSize=8.5, leading=11, leftIndent=8,
                              backColor=colors.HexColor("#f3f4f8"),
                              borderPadding=6, spaceBefore=4,
                              spaceAfter=8))
    return styles


def screenshot(name, caption, styles, width=CONTENT_WIDTH):
    """Return an image of the app scaled to ``width`` with a caption."""
    path = SCREENSHOTS / f"{name}.png"
    image = Image(str(path))
    image.drawHeight = width * image.imageHeight / image.imageWidth
    image.drawWidth = width
    return KeepTogether([image, Spacer(1, 3),
                         Paragraph(caption, styles["Caption"]),
                         Spacer(1, 8)])


def data_table(rows, column_widths=None):
    """Return a styled table; the first row is the header.

    Cells are wrapped in paragraphs so long text wraps inside its column.
    Without explicit widths, wide tables split the page by
    :data:`COLUMN_SHARES`; narrow (numeric) tables share it equally.
    """
    shares = COLUMN_SHARES.get(len(rows[0]),
                               [1 / len(rows[0])] * len(rows[0]))
    column_widths = column_widths or [CONTENT_WIDTH * s for s in shares]
    cells = [[Paragraph(str(cell), HEADER_CELL if number == 0 else BODY_CELL)
              for cell in row] for number, row in enumerate(rows)]
    table = Table(cells, colWidths=column_widths, repeatRows=1,
                  hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#f3f4f8")]),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#c8cbd6")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return table


def evaluation_tables(styles):
    """Compute the evaluation on the sample collection; return flowables."""
    settings = Settings(cache_dir=PROJECT_ROOT / ".brainlite_cache")
    brain = CompanyBrain.open(PROJECT_ROOT / "sample_docs", settings)
    comparison = brain.compare_rankers(QUESTIONS).round(3)
    sweep = brain.sweep_chunk_sizes(QUESTIONS).round(3)
    columns = ["recall@1", "recall@3", "recall@5", "mrr"]
    ranker_rows = [["Method"] + columns] + [
        [row["method"]] + [f"{row[c]:.3f}" for c in columns]
        for _, row in comparison.iterrows()]
    sweep_rows = [["Passage size", "Passages"] + columns] + [
        [f"{int(row['chunk_words'])} words", str(int(row["passages"]))] +
        [f"{row[c]:.3f}" for c in columns] for _, row in sweep.iterrows()]
    return [KeepTogether([Paragraph("Each ranker alone and fused "
                                    "(28 questions)", styles["H2"]),
                          data_table(ranker_rows)]),
            KeepTogether([Paragraph("Passage size experiment",
                                    styles["H2"]), data_table(sweep_rows)])]


def render_block(block, styles):
    """Turn one ``(kind, content)`` item of the manual into flowables."""
    kind, content = block
    if kind == "h1":
        return [Paragraph(content, styles["H1"])]
    if kind == "h2":
        return [Paragraph(content, styles["H2"])]
    if kind == "p":
        return [Paragraph(content, styles["Body"])]
    if kind == "bullets":
        return [Paragraph(f"•&nbsp;&nbsp;{item}", styles["Body"])
                for item in content]
    if kind == "code":
        return [Preformatted(content, styles["CodeBlock"])]
    if kind == "table":
        return [KeepTogether([data_table(content), Spacer(1, 8)])]
    if kind == "shot":
        name, caption, *fraction = content
        width = CONTENT_WIDTH * (fraction[0] if fraction else 1.0)
        return [screenshot(name, caption, styles, width)]
    if kind == "evaluation":
        return evaluation_tables(styles)
    if kind == "pagebreak":
        return [PageBreak()]
    raise ValueError(f"Unknown block kind: {kind}")


def cover(styles):
    """Return the flowables of the manual's title block."""
    return [Spacer(1, 1.2 * cm),
            Paragraph("Company Brain Lite", styles["Cover"]),
            Paragraph("Ask questions to your own folder of notes and get "
                      "the exact source back", styles["Sub"]),
            Spacer(1, 4),
            Paragraph("User manual &amp; project overview · "
                      "Aadhar Gupta", styles["Sub"]),
            Spacer(1, 0.6 * cm)]


def footer(canvas, document):
    """Draw the page number at the bottom of every page."""
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#888888"))
    canvas.drawCentredString(A4[0] / 2, 1.1 * cm,
                             f"Company Brain Lite — {document.page}")
    canvas.restoreState()


def build(file_name, title, flowables):
    """Write a PDF in the project root and return its path."""
    target = PROJECT_ROOT / file_name
    document = SimpleDocTemplate(str(target), pagesize=A4, title=title,
                                 author="Aadhar Gupta",
                                 leftMargin=2 * cm, rightMargin=2 * cm,
                                 topMargin=1.8 * cm, bottomMargin=1.8 * cm)
    document.build(flowables, onFirstPage=footer, onLaterPages=footer)
    return target


def main():
    """Build both PDFs."""
    styles = make_styles()
    manual = cover(styles)
    for block in MANUAL_SECTIONS:
        manual.extend(render_block(block, styles))
    print("wrote", build("overview.pdf", "Company Brain Lite - overview",
                         manual))
    statement = [Paragraph("AI statement", styles["Cover"]), Spacer(1, 6)]
    for block in AI_STATEMENT:
        statement.extend(render_block(block, styles))
    print("wrote", build("AI_statement.pdf", "AI statement", statement))
    return 0


if __name__ == "__main__":
    sys.exit(main())
