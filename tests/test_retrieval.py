"""TF-IDF retrieval of the most relevant document passages."""

from __future__ import annotations

from modules.qa_engine import search_chunks
from modules.text_processor import TextChunk


def test_retrieval_ranks_the_matching_page_first(sample_chunks) -> None:
    response = search_chunks("What happened to operating costs?", sample_chunks)

    assert response.has_results
    assert response.results[0].chunk.page == 2
    assert response.results[0].score > 0
    scores = [result.score for result in response.results]
    assert scores == sorted(scores, reverse=True)


def test_results_are_limited_to_top_k(sample_chunks) -> None:
    response = search_chunks("percent", sample_chunks, top_k=1)

    assert response.has_results
    assert len(response.results) == 1


def test_empty_question_returns_a_message(sample_chunks) -> None:
    response = search_chunks("   ", sample_chunks)

    assert not response.has_results
    assert response.message == "Type a question about the document first."


def test_too_little_document_text_is_reported() -> None:
    chunks = [TextChunk(index=0, page=1, text="Too short to search.")]
    response = search_chunks("anything", chunks)

    assert not response.has_results
    assert "enough text" in response.message


def test_unknown_wording_matches_nothing(sample_chunks) -> None:
    response = search_chunks("quantum blockchain zebra", sample_chunks)

    assert not response.has_results
    assert "None of the document's wording" in response.message


def test_blank_chunks_are_ignored(sample_chunks) -> None:
    chunks = [TextChunk(index=0, page=1, text="   "), *sample_chunks]
    response = search_chunks("operating costs", chunks)

    assert response.has_results
    assert response.results[0].chunk.page == 2
