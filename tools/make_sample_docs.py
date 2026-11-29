"""Generate the PDF files of the sample collection in ``sample_docs/``.

The Markdown and text files of the sample collection are stored as normal
files; only the PDFs are generated, so that they deliberately contain the
problems real PDFs have: a repeated header, a "Page X of Y" footer, and one
scanned page without any text layer.

Everything in the sample collection is fictional. Requires ``reportlab``
(a development dependency, see ``requirements-dev.txt``)::

    python tools/make_sample_docs.py
"""

import json
import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer


SOURCE_FILE = Path(__file__).with_name("sample_pdf_content.json")
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "sample_docs"


def draw_header_and_footer(header_text):
    """Return a reportlab page callback that draws header and footer."""
    def draw(pdf_canvas, document):
        """Draw the repeated header and the page number on one page."""
        pdf_canvas.saveState()
        pdf_canvas.setFont("Helvetica", 8)
        pdf_canvas.drawString(2 * cm, A4[1] - 1.2 * cm, header_text)
        pdf_canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm,
                                   f"Page {document.page}")
        pdf_canvas.restoreState()
    return draw


def page_flowables(page, styles):
    """Turn one page description ``[[style, text], ...]`` into flowables."""
    flowables = []
    for style_name, text in page:
        flowables.append(Paragraph(text, styles[style_name]))
        flowables.append(Spacer(1, 0.25 * cm))
    return flowables


def build_pdf(file_name, document_spec):
    """Write one multi-page PDF described by ``document_spec``."""
    styles = getSampleStyleSheet()
    story = []
    for number, page in enumerate(document_spec["pages"]):
        if number:
            story.append(PageBreak())
        story.extend(page_flowables(page, styles))
    target = OUTPUT_DIR / file_name
    template = SimpleDocTemplate(str(target), pagesize=A4,
                                 title=document_spec["title"],
                                 topMargin=2.2 * cm, bottomMargin=2.2 * cm)
    callback = draw_header_and_footer(document_spec["header"])
    template.build(story, onFirstPage=callback, onLaterPages=callback)
    return target


def build_scanned_pdf(file_name):
    """Write a PDF that only contains drawings, like a scanned receipt."""
    target = OUTPUT_DIR / file_name
    pdf = canvas.Canvas(str(target), pagesize=A4)
    pdf.setFillGray(0.85)
    pdf.rect(4 * cm, 10 * cm, 13 * cm, 14 * cm, fill=1, stroke=0)
    pdf.setFillGray(0.55)
    for row in range(12):
        pdf.rect(5 * cm, (22 - row) * cm, (6 + row % 4) * cm, 0.35 * cm,
                 fill=1, stroke=0)
    pdf.showPage()
    pdf.save()
    return target


def main():
    """Generate every sample PDF and print where they were written."""
    specification = json.loads(SOURCE_FILE.read_text(encoding="utf-8"))
    OUTPUT_DIR.mkdir(exist_ok=True)
    for file_name, document_spec in specification.items():
        print("wrote", build_pdf(file_name, document_spec))
    print("wrote", build_scanned_pdf("scanned_receipt.pdf"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
