"""Evidence extraction and verification rules."""

from __future__ import annotations

from modules.evidence import (
    Evidence,
    candidate_sentences,
    format_evidence,
    verify_evidence,
)
from modules.text_processor import TextChunk, tokenize


def test_grounded_evidence_is_accepted(sample_chunks) -> None:
    item = Evidence(
        page=1,
        text="Risk factors include supply chain delays and currency swings.",
        score=0.6,
        passage=sample_chunks[0].text,
    )
    verification = verify_evidence(
        [item], sample_chunks, tokenize("What were the main risks?")
    )

    assert verification.supported
    assert verification.evidence == (item,)


def test_sentence_not_in_its_passage_is_rejected(sample_chunks) -> None:
    forged = Evidence(
        page=1,
        text="Revenue grew by 30 percent this year.",
        passage=sample_chunks[0].text,
    )
    verification = verify_evidence(
        [forged], sample_chunks, tokenize("revenue growth")
    )

    assert not verification.supported
    assert "not sufficiently supported" in verification.reason


def test_wrong_page_is_rejected(sample_chunks) -> None:
    misplaced = Evidence(
        page=2,
        text="Risk factors include supply chain delays and currency swings.",
        passage=sample_chunks[0].text,
    )
    verification = verify_evidence(
        [misplaced], sample_chunks, tokenize("supply chain risk")
    )

    assert not verification.supported


def test_sentence_without_question_terms_is_rejected(sample_chunks) -> None:
    off_topic = Evidence(
        page=2,
        text="Customer retention remained stable.",
        passage=sample_chunks[1].text,
    )
    verification = verify_evidence(
        [off_topic], sample_chunks, tokenize("supply chain risk")
    )

    assert not verification.supported


def test_question_about_missing_terms_is_rejected(sample_chunks) -> None:
    item = Evidence(
        page=1,
        text="Risk factors include supply chain delays and currency swings.",
        passage=sample_chunks[0].text,
    )
    document_terms = set().union(*(tokenize(chunk.text) for chunk in sample_chunks))

    verification = verify_evidence(
        [item],
        sample_chunks,
        tokenize("quantum blockchain salary"),
        document_terms=document_terms,
    )

    assert not verification.supported
    assert "do not appear in the document" in verification.reason


def test_missing_evidence_is_unsupported(sample_chunks) -> None:
    verification = verify_evidence([], sample_chunks, [])

    assert not verification.supported
    assert "no supporting sentences" in verification.reason


def test_candidates_skip_short_sentences_and_duplicates() -> None:
    first = TextChunk(
        index=0,
        page=1,
        text=(
            "Risk factors include delays. Tiny. "
            "Risk factors include delays."
        ),
    )
    second = TextChunk(index=1, page=1, text="Risk factors include delays.")

    candidates = candidate_sentences([first, second])

    assert [candidate.text for candidate in candidates] == [
        "Risk factors include delays."
    ]
    assert candidates[0].page == 1
    assert candidates[0].passage == first.text


def test_format_evidence_shows_page_and_score() -> None:
    rendered = format_evidence(
        [Evidence(page=2, text="Operating costs fell.", score=0.75)]
    )

    assert rendered == "Page 2 (relevance 0.75): Operating costs fell."
