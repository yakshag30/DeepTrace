"""Extractive answers, evidence links and refusals."""

from __future__ import annotations

from modules.qa_engine import INSUFFICIENT_ANSWER, answer_question, format_answer


def test_direct_question_returns_a_verbatim_sentence(sample_chunks) -> None:
    answer = answer_question("What were the main risks?", sample_chunks)

    assert answer.found
    assert answer.text == (
        "Risk factors include supply chain delays and currency swings."
    )
    assert answer.text in sample_chunks[0].text
    assert [item.page for item in answer.evidence] == [1]
    assert answer.confidence and answer.confidence > 0


def test_evidence_panel_points_at_the_right_page(sample_chunks) -> None:
    answer = answer_question("What happened to operating costs?", sample_chunks)

    assert answer.found
    assert answer.text == "Operating costs fell by 4 percent in the second half."
    assert {item.page for item in answer.evidence} == {2}
    assert answer.text in answer.evidence[0].passage


def test_absent_information_is_refused(sample_chunks) -> None:
    answer = answer_question("Who is the chief executive officer?", sample_chunks)

    assert not answer.found
    assert answer.text == INSUFFICIENT_ANSWER


def test_unrelated_question_is_refused(sample_chunks) -> None:
    answer = answer_question("How do I bake sourdough bread?", sample_chunks)

    assert not answer.found
    assert answer.text == INSUFFICIENT_ANSWER


def test_empty_question_gets_a_prompt(sample_chunks) -> None:
    answer = answer_question("", sample_chunks)

    assert not answer.found
    assert answer.text == "Type a question about the document first."


def test_multiple_questions_are_independent(sample_chunks) -> None:
    first = answer_question("What were the main risks?", sample_chunks)
    second = answer_question("What happened to operating costs?", sample_chunks)

    assert first.found and second.found
    assert first.text != second.text
    assert first.evidence[0].page == 1
    assert second.evidence[0].page == 2


def test_formatted_answer_includes_the_source_page(sample_chunks) -> None:
    answer = answer_question("What were the main risks?", sample_chunks)

    assert format_answer(answer) == f"{answer.text} (Source: page 1)"
