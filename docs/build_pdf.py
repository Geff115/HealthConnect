#!/usr/bin/env python3
"""
Build the Week 4 PDF deliverables from their markdown sources.

Markdown is the source of truth. The PDFs are generated artefacts and can be
rebuilt at any time with:

    python3 docs/build_pdf.py

Requires: pandoc, wkhtmltopdf, pypdf, reportlab.
"""

import io
import subprocess
import sys
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

DOCS = Path(__file__).resolve().parent

HTML_SHELL = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<link rel="stylesheet" href="print.css">
</head>
<body>
{body}
</body>
</html>
"""

DOCUMENTS = [
    ("ML_System_Design_Document.md", "ML System Design Document"),
    ("Week4_Project_Summary.md", "Week 4 Project Summary"),
]


def markdown_to_html(md_path: Path, title: str) -> Path:
    """Convert markdown to an HTML fragment and wrap it in our own shell.

    We deliberately do not use pandoc's standalone mode. It injects its own
    title heading, which duplicates the H1 already present in the source.
    """
    body = subprocess.run(
        ["pandoc", str(md_path), "-f", "gfm", "-t", "html5"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    html_path = md_path.with_suffix(".html")
    html_path.write_text(HTML_SHELL.format(title=title, body=body), encoding="utf-8")
    return html_path


def html_to_pdf(html_path: Path, pdf_path: Path) -> None:
    subprocess.run(
        [
            "wkhtmltopdf",
            "--enable-local-file-access",
            "--margin-top", "16mm",
            "--margin-bottom", "18mm",
            "--margin-left", "14mm",
            "--margin-right", "14mm",
            "--quiet",
            str(html_path),
            str(pdf_path),
        ],
        check=True,
    )


def stamp_page_numbers(pdf_path: Path, label: str) -> None:
    """Add a footer to every page.

    wkhtmltopdf's own footer flags are ignored on an unpatched Qt build, so the
    footer is stamped on afterwards instead of being set at render time.
    """
    reader = PdfReader(str(pdf_path))
    total = len(reader.pages)
    writer = PdfWriter()

    for index, page in enumerate(reader.pages, start=1):
        width = float(page.mediabox.width)
        height = float(page.mediabox.height)

        buffer = io.BytesIO()
        c = canvas.Canvas(buffer, pagesize=(width, height))
        c.setFont("Helvetica", 7.5)
        c.setFillColorRGB(0.35, 0.40, 0.45)
        c.drawString(40, 24, label)
        c.drawRightString(width - 40, 24, f"Page {index} of {total}")
        c.setStrokeColorRGB(0.80, 0.84, 0.88)
        c.setLineWidth(0.4)
        c.line(40, 34, width - 40, 34)
        c.save()

        buffer.seek(0)
        page.merge_page(PdfReader(buffer).pages[0])
        writer.add_page(page)

    with open(pdf_path, "wb") as handle:
        writer.write(handle)


def main() -> int:
    for filename, title in DOCUMENTS:
        md_path = DOCS / filename
        if not md_path.exists():
            print(f"skipped (not found): {filename}")
            continue

        pdf_path = md_path.with_suffix(".pdf")
        html_path = markdown_to_html(md_path, title)
        html_to_pdf(html_path, pdf_path)
        stamp_page_numbers(pdf_path, "HealthConnect Clinic | AnalystLab Africa Week 4 | Gabriel Effangha")
        html_path.unlink()

        pages = len(PdfReader(str(pdf_path)).pages)
        print(f"built {pdf_path.name} ({pages} pages)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
