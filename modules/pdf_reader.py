"""PDF validation and text extraction for DeepTrace.

Phase 2: uploaded PDFs are validated, opened with PyMuPDF (``fitz``) and their
text is extracted page by page. Every page keeps its original page number,
1-based, so later phases can cite the evidence accurately.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import pymupdf as fitz  # PyMuPDF

MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
ALLOWED_EXTENSIONS = (".pdf",)
PREVIEW_CHAR_LIMIT = 700


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class PdfError(Exception):
    """Base class for PDF problems that can be shown to the user."""


class UnsupportedFileTypeError(PdfError):
    def __init__(self, filename: str) -> None:
        super().__init__(f'"{filename}" is not a PDF. Supported format: PDF only.')


class FileTooLargeError(PdfError):
    def __init__(self, filename: str, size_bytes: int) -> None:
        super().__init__(
            f'"{filename}" is larger than the {MAX_FILE_SIZE_MB} MB limit. '
            "Please upload a smaller PDF."
        )


class EmptyPdfError(PdfError):
    def __init__(self, filename: str) -> None:
        super().__init__(
            f'"{filename}" is empty or has no pages. Please choose a PDF that '
            "contains content."
        )


class PasswordProtectedPdfError(PdfError):
    def __init__(self, filename: str) -> None:
        super().__init__(
            f'"{filename}" is password-protected, so its text cannot be read. '
            "Remove the password and upload it again."
        )


class ScannedPdfError(PdfError):
    def __init__(self, filename: str, page_count: int) -> None:
        super().__init__(
            f'No extractable text was found in "{filename}" '
            f"({page_count} page{'s' if page_count != 1 else ''} checked). "
            "It looks like a scanned document; DeepTrace needs a text-based PDF."
        )


class InvalidPdfError(PdfError):
    def __init__(self, filename: str) -> None:
        super().__init__(
            f'"{filename}" could not be read as a PDF. The file may be '
            "corrupted or not a real PDF."
        )


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PdfPage:
    """The extracted text of a single page, with its original page number."""

    number: int
    text: str

    @property
    def char_count(self) -> int:
        return len(self.text.strip())


@dataclass(frozen=True)
class ExtractedDocument:
    """A successfully processed PDF."""

    name: str
    size_bytes: int
    pages: tuple[PdfPage, ...]

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def char_count(self) -> int:
        return sum(page.char_count for page in self.pages)

    def page(self, number: int) -> PdfPage | None:
        """Return the page with the given 1-based number."""
        for page in self.pages:
            if page.number == number:
                return page
        return None

    def first_text_page(self) -> PdfPage | None:
        """Return the first page that contains extractable text."""
        return next((page for page in self.pages if page.char_count), None)

    def preview(self, max_chars: int = PREVIEW_CHAR_LIMIT) -> str:
        """Return a short, single-line snippet of the first readable page."""
        page = self.first_text_page()
        if page is None:
            return ""
        text = " ".join(page.text.split())
        if len(text) <= max_chars:
            return text
        return text[:max_chars].rstrip() + "…"

    def full_text(self) -> str:
        """Join all pages, keeping page breaks for later phases."""
        return "\n".join(page.text for page in self.pages)


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #
def is_supported_file(filename: str) -> bool:
    """Return True when the file name has a supported extension."""
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def format_file_size(size_bytes: int) -> str:
    """Format a byte count for display."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.0f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
def _read_bytes(source: str | Path | bytes | BinaryIO) -> bytes:
    if isinstance(source, bytes):
        return source
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()
    if hasattr(source, "getvalue"):
        return bytes(source.getvalue())
    data = source.read()
    return data.encode("utf-8") if isinstance(data, str) else bytes(data)


def _source_name(source: object, filename: str | None) -> str:
    if filename:
        return filename
    if isinstance(source, (str, Path)):
        return Path(source).name
    name = getattr(source, "name", None)
    return Path(str(name)).name if name else "document.pdf"


def _open_document(data: bytes, filename: str) -> fitz.Document:
    try:
        return fitz.open(stream=data, filetype="pdf")
    except (fitz.FileDataError, RuntimeError, ValueError) as exc:
        raise InvalidPdfError(filename) from exc


def read_pdf(
    source: str | Path | bytes | BinaryIO,
    filename: str | None = None,
) -> ExtractedDocument:
    """Validate and read a PDF, returning text for every page.

    ``source`` may be a path, raw bytes or a Streamlit upload object.
    Raises a :class:`PdfError` subclass for any invalid input.
    """
    name = _source_name(source, filename)

    if not is_supported_file(name):
        raise UnsupportedFileTypeError(name)

    data = _read_bytes(source)
    size_bytes = len(data)

    if size_bytes == 0:
        raise EmptyPdfError(name)
    if size_bytes > MAX_FILE_SIZE_BYTES:
        raise FileTooLargeError(name, size_bytes)

    document = _open_document(data, name)
    try:
        if document.needs_pass:
            raise PasswordProtectedPdfError(name)
        if document.page_count == 0:
            raise EmptyPdfError(name)

        pages: list[PdfPage] = []
        try:
            for index, page in enumerate(document):
                pages.append(PdfPage(number=index + 1, text=page.get_text("text")))
        except Exception as exc:  # broken page objects, damaged content streams
            raise InvalidPdfError(name) from exc
    finally:
        document.close()

    if not any(page.char_count for page in pages):
        raise ScannedPdfError(name, len(pages))

    return ExtractedDocument(name=name, size_bytes=size_bytes, pages=tuple(pages))


def extract_pages(
    source: str | Path | bytes | BinaryIO,
    filename: str | None = None,
) -> list[str]:
    """Return the extracted text of each page, in original order."""
    return [page.text for page in read_pdf(source, filename=filename).pages]
