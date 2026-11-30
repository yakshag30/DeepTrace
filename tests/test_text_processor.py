"""Page-aware chunking and text normalisation."""

from __future__ import annotations

import pytest

from modules.text_processor import (
    clean_text,
    chunk_page,
    chunk_pages,
    split_sentences,
    stem_plural,
)


def test_chunks_never_span_pages_and_keep_page_numbers() -> None:
    long_page = " ".join(
        f"Sentence number {index} about revenue growth." for index in range(1, 61)
    )
    short_page = "Short page about operating costs."

    chunks = chunk_pages([(1, long_page), (2, short_page)], chunk_size=120, overlap=20)

    assert len(chunks) > 2
    assert all(chunk.page == 1 for chunk in chunks[:-1])
    assert chunks[-1].page == 2
    assert chunks[-1].text == short_page
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))
    assert not any("operating" in chunk.text.lower() for chunk in chunks[:-1])


def test_short_page_becomes_one_chunk() -> None:
    chunks = chunk_page("A single short sentence.", page=4, start_index=7)

    assert len(chunks) == 1
    assert chunks[0].index == 7
    assert chunks[0].page == 4
    assert chunks[0].word_count == 4


def test_empty_page_produces_no_chunks() -> None:
    assert chunk_page("   \n\t ", page=1) == []
    assert chunk_pages([(1, ""), (2, "Real text here.")])[0].page == 2


def test_overlap_repeats_whole_sentences() -> None:
    text = "Alpha beta. Gamma delta. Epsilon zeta. Eta theta."
    chunks = chunk_page(text, page=1, chunk_size=6, overlap=3)

    assert len(chunks) == 2
    assert "Epsilon zeta." in chunks[1].text
    assert "Alpha beta." not in chunks[1].text
    assert all(chunk.text.endswith(".") for chunk in chunks)


def test_sentences_are_never_cut_in_half() -> None:
    text = "One two. Three four. Five six. Seven eight."
    chunks = chunk_page(text, page=1, chunk_size=4, overlap=0)

    assert chunks
    for chunk in chunks:
        assert chunk.text.endswith(".")
    assert " ".join(chunk.text for chunk in chunks).split() == text.split()


def test_invalid_chunk_size_is_rejected() -> None:
    with pytest.raises(ValueError):
        chunk_page("Some text.", page=1, chunk_size=0)


def test_clean_text_joins_hyphenated_line_breaks() -> None:
    assert clean_text("informa-\ntion  is\n here") == "information is here"


def test_split_sentences_keeps_punctuation() -> None:
    assert split_sentences("First one. Second one? Third one!") == [
        "First one.",
        "Second one?",
        "Third one!",
    ]


def test_stem_plural_normalises_simple_plurals() -> None:
    assert stem_plural("risks") == "risk"
    assert stem_plural("policies") == "policy"
    assert stem_plural("address") == "address"
    assert stem_plural("boss") == "boss"
