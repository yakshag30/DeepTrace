"""Passage retrieval and extractive question answering for DeepTrace.

TF-IDF and cosine similarity rank the document chunks. The best-matching
sentences become a concise extractive answer, and every selected sentence is
verified against its source passage before it is shown (Phase 5). If the
evidence does not hold up, the answer is refused.

No model, paid API or external service is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .evidence import Evidence, candidate_sentences, verify_evidence
from .text_processor import TextChunk, tokenize

TOP_K = 3
# Absolute floor: chunks below this cosine similarity are not evidence.
MIN_SIMILARITY = 0.08
# Relative floor: ignore chunks far weaker than the best match for this query.
RELATIVE_SIMILARITY = 0.45
# Below this many words there is not enough text to search meaningfully.
MIN_DOCUMENT_WORDS = 20
# Sentence-level floors for extractive answers.
MIN_SENTENCE_SIMILARITY = 0.05
RELATIVE_SENTENCE_SIMILARITY = 0.5
MAX_ANSWER_SENTENCES = 2

INSUFFICIENT_ANSWER = (
    "I could not find sufficient supporting information in the uploaded "
    "document to answer this question."
)


@dataclass(frozen=True)
class SearchResult:
    """One retrieved passage."""

    chunk: TextChunk
    score: float


@dataclass(frozen=True)
class SearchResponse:
    """The outcome of one search, including why it may be empty."""

    question: str
    results: tuple[SearchResult, ...] = ()
    message: str | None = None

    @property
    def has_results(self) -> bool:
        return bool(self.results)


@dataclass(frozen=True)
class Answer:
    """An extractive answer made only of document sentences."""

    question: str
    text: str
    evidence: tuple[Evidence, ...] = ()
    confidence: float | None = None

    @property
    def found(self) -> bool:
        return bool(self.evidence)


def _build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        tokenizer=tokenize,
        token_pattern=None,
        stop_words=None,
        sublinear_tf=True,
        ngram_range=(1, 2),
    )


def search_chunks(
    question: str,
    chunks: Sequence[TextChunk],
    top_k: int = TOP_K,
    min_similarity: float = MIN_SIMILARITY,
) -> SearchResponse:
    """Return the ``top_k`` chunks most similar to ``question``.

    Empty questions, documents with too little text, unknown wording and weak
    matches all return an empty result set with a readable message instead of
    unrelated passages.
    """
    query = (question or "").strip()
    if not query:
        return SearchResponse(
            query, message="Type a question about the document first."
        )

    chunks = [chunk for chunk in chunks if chunk.text.strip()]
    if not chunks or sum(chunk.word_count for chunk in chunks) < MIN_DOCUMENT_WORDS:
        return SearchResponse(
            query,
            message=(
                "This document does not contain enough text to search. "
                "Try a longer, text-based PDF."
            ),
        )

    vectorizer = _build_vectorizer()
    try:
        matrix = vectorizer.fit_transform([chunk.text for chunk in chunks])
        query_vector = vectorizer.transform([query])
    except ValueError:
        return SearchResponse(
            query,
            message="This document does not contain enough searchable text.",
        )

    if query_vector.nnz == 0:
        return SearchResponse(
            query,
            message="None of the document's wording matches this question.",
        )

    scores = cosine_similarity(query_vector, matrix).ravel()
    ranked = np.argsort(scores)[::-1]

    best_score = float(scores[ranked[0]])
    if best_score < min_similarity:
        return SearchResponse(
            query,
            message="No relevant passages were found for this question.",
        )

    threshold = max(min_similarity, best_score * RELATIVE_SIMILARITY)
    results = tuple(
        SearchResult(chunk=chunks[index], score=round(float(scores[index]), 4))
        for index in ranked[: max(1, top_k)]
        if float(scores[index]) >= threshold
    )

    if not results:
        return SearchResponse(
            query,
            message="No relevant passages were found for this question.",
        )

    return SearchResponse(query, results=results)


def answer_question(
    question: str,
    chunks: Sequence[TextChunk],
    top_k: int = TOP_K,
    max_sentences: int = MAX_ANSWER_SENTENCES,
) -> Answer:
    """Answer ``question`` with verified sentences from the document.

    Retrieval ranks chunks, sentence scoring picks the supporting sentences and
    :func:`modules.evidence.verify_evidence` checks each one against its source
    passage. If verification fails, the standard refusal is returned instead of
    an answer supported only by a similarity score.
    """
    query = (question or "").strip()
    if not query:
        return Answer(question=query, text="Type a question about the document first.")

    search = search_chunks(query, chunks, top_k=top_k)
    if not search.results:
        return Answer(question=query, text=INSUFFICIENT_ANSWER)

    retrieved = [result.chunk for result in search.results]
    candidates = candidate_sentences(retrieved)
    if not candidates:
        return Answer(question=query, text=INSUFFICIENT_ANSWER)

    vectorizer = _build_vectorizer()
    try:
        matrix = vectorizer.fit_transform([item.text for item in candidates])
        query_vector = vectorizer.transform([query])
    except ValueError:
        return Answer(question=query, text=INSUFFICIENT_ANSWER)

    if query_vector.nnz == 0:
        return Answer(question=query, text=INSUFFICIENT_ANSWER)

    scores = cosine_similarity(query_vector, matrix).ravel()
    best_score = float(scores.max())
    if best_score < MIN_SENTENCE_SIMILARITY:
        return Answer(question=query, text=INSUFFICIENT_ANSWER)

    threshold = max(MIN_SENTENCE_SIMILARITY, best_score * RELATIVE_SENTENCE_SIMILARITY)
    ranked = [
        int(index)
        for index in np.argsort(scores)[::-1]
        if float(scores[index]) >= threshold
    ]
    # Read the chosen sentences in document order, not score order.
    selected = sorted(
        ranked[:max(1, max_sentences)], key=lambda index: candidates[index].position
    )

    proposed = tuple(
        Evidence(
            page=candidates[index].page,
            text=candidates[index].text,
            score=round(float(scores[index]), 4),
            passage=candidates[index].passage,
        )
        for index in selected
    )

    document_terms = set().union(*(tokenize(chunk.text) for chunk in chunks))
    verification = verify_evidence(
        proposed,
        retrieved,
        tokenize(query),
        document_terms=document_terms,
    )
    if not verification.supported:
        return Answer(question=query, text=INSUFFICIENT_ANSWER)

    confidence = max((item.score or 0.0) for item in verification.evidence)

    return Answer(
        question=query,
        text=" ".join(item.text for item in verification.evidence),
        evidence=verification.evidence,
        confidence=round(confidence, 4),
    )


def format_answer(answer: Answer) -> str:
    """Plain-text answer with its page references, ready for copying."""
    if not answer.found:
        return answer.text
    pages = ", ".join(
        f"page {page}" for page in sorted({item.page for item in answer.evidence})
    )
    return f"{answer.text} (Source: {pages})"
