"""PDF loading utilities based on PyMuPDF."""

from dataclasses import dataclass

import fitz


@dataclass(frozen=True)
class PageText:
    """Text extracted from one PDF page."""

    page_number: int
    text: str


def load_pdf_pages(pdf_bytes: bytes) -> list[PageText]:
    """Extract text from a PDF byte stream while preserving page numbers."""
    pages: list[PageText] = []

    with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
        for page_index, page in enumerate(document):
            text = page.get_text("text").strip()
            if text:
                pages.append(PageText(page_number=page_index + 1, text=text))

    return pages

