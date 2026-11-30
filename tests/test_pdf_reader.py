"""PDF validation and page-aware extraction."""

from __future__ import annotations

import io

import pytest

from modules.pdf_reader import (
    MAX_FILE_SIZE_BYTES,
    EmptyPdfError,
    FileTooLargeError,
    InvalidPdfError,
    PasswordProtectedPdfError,
    ScannedPdfError,
    UnsupportedFileTypeError,
    read_pdf,
)


def _normalised(text: str) -> str:
    return " ".join(text.split())


def test_extracts_every_page_with_original_numbers(sample_pdf_bytes: bytes) -> None:
    document = read_pdf(sample_pdf_bytes, filename="report.pdf")

    assert document.name == "report.pdf"
    assert document.page_count == 2
    assert [page.number for page in document.pages] == [1, 2]
    assert "Revenue grew by 12 percent" in _normalised(document.page(1).text)
    assert "Operating costs fell by 4 percent" in _normalised(
        document.page(2).text
    )
    assert document.page(3) is None
    assert document.char_count > 100


def test_preview_and_full_text_use_the_first_readable_page(
    sample_pdf_bytes: bytes,
) -> None:
    document = read_pdf(sample_pdf_bytes, filename="report.pdf")

    assert document.first_text_page().number == 1
    assert document.preview().startswith("DeepTrace sample annual report")
    assert len(document.preview(max_chars=20)) <= 21
    assert "Page two of the sample report" in document.full_text()


def test_blank_leading_page_keeps_later_page_numbers(make_pdf) -> None:
    data = make_pdf(("", "Second page carries the readable content."))
    document = read_pdf(data, filename="two_pages.pdf")

    assert document.page_count == 2
    assert document.page(1).char_count == 0
    assert document.first_text_page().number == 2
    assert "readable content" in document.page(2).text


def test_accepts_file_like_objects(sample_pdf_bytes: bytes) -> None:
    document = read_pdf(io.BytesIO(sample_pdf_bytes))
    assert document.name == "document.pdf"
    assert document.page_count == 2


def test_rejects_non_pdf_extension() -> None:
    with pytest.raises(UnsupportedFileTypeError, match="not a PDF"):
        read_pdf(b"%PDF-1.7", filename="notes.txt")


def test_rejects_empty_file() -> None:
    with pytest.raises(EmptyPdfError, match="empty or has no pages"):
        read_pdf(b"", filename="empty.pdf")


def test_rejects_oversized_file() -> None:
    data = b"x" * (MAX_FILE_SIZE_BYTES + 1)
    with pytest.raises(FileTooLargeError, match="10 MB"):
        read_pdf(data, filename="huge.pdf")


def test_rejects_corrupted_pdf() -> None:
    with pytest.raises(InvalidPdfError, match="could not be read as a PDF"):
        read_pdf(b"this is definitely not a pdf", filename="broken.pdf")


def test_rejects_scanned_pdf_without_text(make_pdf) -> None:
    data = make_pdf(("", ""))
    with pytest.raises(ScannedPdfError, match="scanned document"):
        read_pdf(data, filename="scan.pdf")


def test_rejects_password_protected_pdf(make_pdf) -> None:
    data = make_pdf(("Locked content.",), password="secret")
    with pytest.raises(PasswordProtectedPdfError, match="password-protected"):
        read_pdf(data, filename="locked.pdf")
