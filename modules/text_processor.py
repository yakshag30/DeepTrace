"""Text cleaning and page-aware chunking for DeepTrace.

Phase 3: extracted page text is normalised and split into sentence-aligned
chunks of roughly 400 words with a small overlap. Every chunk keeps the page
number it came from, so retrieved passages can be cited.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

DEFAULT_CHUNK_SIZE = 400  # words per chunk
DEFAULT_CHUNK_OVERLAP = 60  # words repeated from the previous chunk

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
# "informa-\ntion" -> "information" (only between lowercase words)
_TRANSPORT_HYPHEN = re.compile(r"(?<=[a-z])-\s*\n\s*(?=[a-z])")
_WHITESPACE = re.compile(r"\s+")
_WORD = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class TextChunk:
    """A passage of document text with its source page."""

    index: int
    page: int
    text: str

    @property
    def word_count(self) -> int:
        return len(self.text.split())


def stem_plural(token: str) -> str:
    """Trim simple plurals so "risks" and "risk" share a term."""
    if token.endswith("'s"):
        token = token[:-2]
    if len(token) > 3 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith(("ses", "xes", "zes", "ches", "shes")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


STOP_WORDS = frozenset(ENGLISH_STOP_WORDS) | frozenset(
    stem_plural(word) for word in ENGLISH_STOP_WORDS
)


def tokenize(text: str) -> list[str]:
    """Lowercase, lightly singularise and drop English stop words."""
    cleaned = text.lower().replace("'", "").replace("\u2019", "")
    tokens = (stem_plural(token) for token in _WORD.findall(cleaned))
    return [token for token in tokens if token not in STOP_WORDS]


def clean_text(text: str) -> str:
    """Normalise whitespace and line-break artefacts without dropping words."""
    if not text:
        return ""
    text = _TRANSPORT_HYPHEN.sub("", text)
    text = _WHITESPACE.sub(" ", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, keeping terminal punctuation."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    return [part.strip() for part in _SENTENCE_BOUNDARY.split(cleaned) if part.strip()]


def _overlap_tail(sentences: Sequence[str], overlap_words: int) -> list[str]:
    """Return whole trailing sentences worth about ``overlap_words``."""
    if overlap_words <= 0:
        return []

    tail: list[str] = []
    words = 0
    for sentence in reversed(sentences):
        sentence_words = len(sentence.split())
        if not tail:
            # Never repeat a single sentence that alone exceeds the overlap.
            if sentence_words > overlap_words:
                return []
        elif words + sentence_words > overlap_words:
            break
        tail.insert(0, sentence)
        words += sentence_words
    return tail


def chunk_page(
    text: str,
    page: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    start_index: int = 0,
) -> list[TextChunk]:
    """Split one page's text into sentence-aligned chunks.

    A short page becomes a single chunk. Sentences are never cut in half; a
    sentence longer than ``chunk_size`` is kept whole in its own chunk.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    overlap = max(0, min(overlap, chunk_size // 2))
    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks: list[TextChunk] = []
    current: list[str] = []
    current_words = 0

    for sentence in sentences:
        sentence_words = len(sentence.split())

        if current and current_words + sentence_words > chunk_size:
            chunks.append(
                TextChunk(
                    index=start_index + len(chunks),
                    page=page,
                    text=" ".join(current),
                )
            )
            current = _overlap_tail(current, overlap)
            current_words = sum(len(item.split()) for item in current)
            if current_words + sentence_words > chunk_size:
                current = []
                current_words = 0

        current.append(sentence)
        current_words += sentence_words

    if current:
        chunks.append(
            TextChunk(
                index=start_index + len(chunks),
                page=page,
                text=" ".join(current),
            )
        )

    return chunks


def chunk_pages(
    pages: Sequence[tuple[int, str]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[TextChunk]:
    """Chunk ``(page_number, text)`` pairs, keeping every page reference.

    Chunks never span pages, so a chunk's page number is always exact.
    """
    chunks: list[TextChunk] = []
    for page_number, text in pages:
        chunks.extend(
            chunk_page(
                text,
                page=page_number,
                chunk_size=chunk_size,
                overlap=overlap,
                start_index=len(chunks),
            )
        )
    return chunks
