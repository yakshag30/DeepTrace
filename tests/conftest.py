"""Shared fixtures for the DeepTrace test suite.

PDFs are built in memory with PyMuPDF so the tests need no sample files.
"""

from __future__ import annotations

import pymupdf
import pytest

from modules.text_processor import TextChunk

SAMPLE_PAGES = (
    "DeepTrace sample annual report. Revenue grew by 12 percent. "
    "Risk factors include supply chain delays and currency swings.",
    "Page two of the sample report. Operating costs fell by 4 percent in the "
    "second half. Customer retention remained stable.",
)


def build_pdf(pages: tuple[str, ...], password: str | None = None) -> bytes:
    """Return a PDF with one page per string, optionally encrypted."""
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(72, 72, 523, 770), text, fontsize=11)

    if password:
        data = document.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner-secret",
            user_pw=password,
        )
    else:
        data = document.tobytes()
    document.close()
    return data


@pytest.fixture
def make_pdf():
    """Expose :func:`build_pdf` as a fixture for PDF edge-case tests."""
    return build_pdf


@pytest.fixture
def sample_pdf_bytes() -> bytes:
    return build_pdf(SAMPLE_PAGES)


@pytest.fixture
def sample_chunks() -> list[TextChunk]:
    """Two page-tagged chunks with enough text for TF-IDF to work."""
    return [
        TextChunk(
            index=0,
            page=1,
            text=(
                "DeepTrace sample annual report. Revenue grew by 12 percent. "
                "Risk factors include supply chain delays and currency swings."
            ),
        ),
        TextChunk(
            index=1,
            page=2,
            text=(
                "Page two of the sample report. Operating costs fell by 4 "
                "percent in the second half. Customer retention remained stable."
            ),
        ),
    ]
