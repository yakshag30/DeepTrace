"""Evidence extraction and verification for DeepTrace.

Phase 5: supporting sentences are pulled from the retrieved passages, tied to
their exact page and source passage, and checked against that passage before
they are allowed to support an answer. Similarity alone is never accepted as
proof of support.

No generative service is involved: evidence text is always copied verbatim
from the extracted PDF text.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Collection, Sequence

from .text_processor import TextChunk, clean_text, split_sentences, tokenize

MIN_SENTENCE_WORDS = 4
MIN_QUERY_TERM_OVERLAP = 1


@dataclass(frozen=True)
class Evidence:
    """A supporting sentence with its page, passage and relevance score."""

    page: int
    text: str
    score: float | None = None
    passage: str = ""


@dataclass(frozen=True)
class CandidateSentence:
    """A sentence selected from a retrieved passage, before verification."""

    page: int
    text: str
    passage: str
    position: tuple[int, int]


@dataclass(frozen=True)
class Verification:
    """The outcome of checking evidence against the retrieved passages."""

    supported: bool
    evidence: tuple[Evidence, ...] = ()
    reason: str | None = None


def candidate_sentences(
    chunks: Sequence[TextChunk],
    min_words: int = MIN_SENTENCE_WORDS,
) -> list[CandidateSentence]:
    """Extract unique answer-sized sentences from ranked chunks.

    Sentences repeated by chunk overlap are kept once, attached to the
    highest-ranked chunk that contains them.
    """
    candidates: list[CandidateSentence] = []
    seen: set[str] = set()

    for chunk in chunks:
        for offset, sentence in enumerate(split_sentences(chunk.text)):
            key = " ".join(sentence.lower().split())
            if key in seen or len(sentence.split()) < min_words:
                continue
            seen.add(key)
            candidates.append(
                CandidateSentence(
                    page=chunk.page,
                    text=sentence,
                    passage=chunk.text,
                    position=(chunk.page, offset),
                )
            )

    return candidates


def verify_evidence(
    evidence: Sequence[Evidence],
    chunks: Sequence[TextChunk],
    question_terms: Collection[str],
    min_term_overlap: int = MIN_QUERY_TERM_OVERLAP,
    document_terms: Collection[str] | None = None,
) -> Verification:
    """Keep only evidence that is grounded and relevant to the question.

    An item is accepted only when:

    1. its sentence occurs verbatim in its recorded source passage, and that
       passage is one of the retrieved chunks for the recorded page — so a
       mismatched page or invented passage is rejected;
    2. it shares at least ``min_term_overlap`` question terms, so a high
       similarity score alone cannot support an answer.

    When ``document_terms`` is supplied, a question that mostly asks about
    wording absent from the document is refused before its evidence can be
    accepted, so unrelated questions are not answered from incidental word
    matches.

    If nothing survives, the result is unsupported and the caller must refuse
    to answer.
    """
    if not evidence:
        return Verification(False, reason="no supporting sentences were selected")

    terms = {term for term in question_terms if term}
    if document_terms is not None and terms:
        known = terms & set(document_terms)
        unknown = terms - set(document_terms)
        if len(unknown) >= 2 and len(unknown) > len(known):
            return Verification(
                False,
                reason=(
                    "the question asks about terms that do not appear in the "
                    "document"
                ),
            )

    sources = {
        (chunk.page, clean_text(chunk.text)) for chunk in chunks if chunk.text.strip()
    }
    verified: list[Evidence] = []

    for item in evidence:
        passage = clean_text(item.passage)
        sentence = clean_text(item.text)
        if not passage or not sentence or sentence not in passage:
            continue
        if (item.page, passage) not in sources:
            continue
        if terms and len(set(tokenize(item.text)) & terms) < min_term_overlap:
            continue
        verified.append(item)

    if not verified:
        return Verification(
            False,
            reason=(
                "the selected sentences are not sufficiently supported by the "
                "retrieved passages"
            ),
        )

    return Verification(True, tuple(verified))


def format_evidence(evidence: Sequence[Evidence]) -> str:
    """Render evidence as compact, readable citation lines."""
    lines: list[str] = []
    for item in evidence:
        score = "" if item.score is None else f" (relevance {item.score:.2f})"
        lines.append(f"Page {item.page}{score}: {item.text}")
    return "\n".join(lines)
