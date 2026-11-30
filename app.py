"""DeepTrace – Smart Document Q&A System.

Phase 6: PDF upload and extraction (PyMuPDF), page-aware chunking, TF-IDF
retrieval, extractive answers and evidence verification. Supporting sentences
are checked against their source passages before an answer is shown, with page
numbers and relevance scores available under every answer.
"""

from __future__ import annotations

import hashlib
import html
from pathlib import Path

import streamlit as st

from modules.pdf_reader import (
    PREVIEW_CHAR_LIMIT,
    ExtractedDocument,
    PdfError,
    format_file_size,
    read_pdf,
)
from modules.qa_engine import Answer, answer_question
from modules.text_processor import TextChunk, chunk_pages

BASE_DIR = Path(__file__).resolve().parent
CSS_PATH = BASE_DIR / "assets" / "style.css"

NAV_ITEMS = ("Dashboard", "Upload Document", "About DeepTrace")

PROCESSING_ERROR = (
    "This PDF could not be processed. It may be damaged or use unsupported PDF "
    "features. Please try another file."
)
QUESTION_ERROR = (
    "Something went wrong while processing this question. Please try again."
)


# --------------------------------------------------------------------------- #
# Styling and small helpers
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_stylesheet() -> str:
    """Read the custom stylesheet once per session."""
    if not CSS_PATH.exists():
        return ""
    return CSS_PATH.read_text(encoding="utf-8")


def inject_styles() -> None:
    css = load_stylesheet()
    if css:
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def current_document() -> ExtractedDocument | None:
    """Return the extracted document held in session state, if any."""
    return st.session_state.get("document")


def current_chunks() -> list[TextChunk]:
    """Return the indexed chunks for the current document."""
    return st.session_state.get("chunks", [])


def process_upload(uploaded_file) -> None:
    """Validate the uploaded PDF, extract and index it once per file.

    Streamlit re-runs the script on every interaction, so a content hash
    prevents the same PDF being parsed again. Any failure surfaces as a short
    user-facing message instead of a traceback.
    """
    if uploaded_file is None:
        return

    try:
        data = uploaded_file.getvalue()
        signature = hashlib.sha256(data).hexdigest()
        if st.session_state.get("document_signature") == signature:
            return

        # A different file replaces the current document and its chat.
        st.session_state["document_signature"] = signature
        st.session_state.pop("document", None)
        st.session_state.pop("document_error", None)

        document = read_pdf(data, filename=uploaded_file.name)
        chunks = chunk_pages(
            [(page.number, page.text) for page in document.pages]
        )
    except PdfError as exc:
        # Validation errors already carry a readable message.
        st.session_state["document_error"] = str(exc)
        return
    except Exception:
        # Never show a raw traceback for an unexpected parsing failure.
        st.session_state["document_error"] = PROCESSING_ERROR
        return

    st.session_state["document"] = document
    st.session_state["document_error"] = None
    st.session_state["chunks"] = chunks
    st.session_state.pop("chat", None)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            '<div class="dt-brand">'
            '<span class="dt-brand-mark" aria-hidden="true">'
            '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" '
            'stroke="currentColor" stroke-width="1.6" stroke-linecap="round" '
            'stroke-linejoin="round">'
            '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/>'
            '<path d="M14 3v5h5"/><path d="M9 13h6"/><path d="M9 17h4"/>'
            "</svg></span>"
            '<span class="dt-brand-name">DeepTrace</span>'
            "</div>",
            unsafe_allow_html=True,
        )

        st.markdown('<p class="dt-sidebar-label">Navigation</p>', unsafe_allow_html=True)
        page = st.radio(
            "Navigation",
            NAV_ITEMS,
            label_visibility="collapsed",
            key="navigation",
        )

        st.markdown(
            '<div class="dt-sidebar-footer">'
            '<span class="dt-pill">Phase 6</span>'
            '<p class="dt-sidebar-note">Answers are verified against the document '
            "and shown with page-level evidence.</p>"
            "</div>",
            unsafe_allow_html=True,
        )

    return page


# --------------------------------------------------------------------------- #
# Page sections
# --------------------------------------------------------------------------- #
def render_header() -> None:
    st.markdown(
        '<div class="dt-header">'
        "<h1>DeepTrace</h1>"
        '<p class="dt-tagline">Ask questions. Discover answers. Verify the evidence.</p>'
        '<p class="dt-intro">DeepTrace is a lightweight document assistant. '
        "Upload a PDF, ask questions in plain language, and review answers that "
        "are backed by the passages they came from — page numbers and source "
        "text included.</p>"
        "</div>",
        unsafe_allow_html=True,
    )


def render_upload_section() -> None:
    with st.container(border=True):
        st.markdown(
            '<p class="dt-section-title">Upload document</p>'
            '<p class="dt-section-hint">Add a PDF to give DeepTrace something to read.</p>',
            unsafe_allow_html=True,
        )

        uploaded_file = st.file_uploader(
            "Upload PDF",
            type=["pdf"],
            key="pdf_upload",
            help="PDF only, up to 10 MB.",
        )
        process_upload(uploaded_file)

        document = current_document()
        error = st.session_state.get("document_error")

        st.markdown(
            '<p class="dt-meta">Supported format: PDF&nbsp;&nbsp;·&nbsp;&nbsp;'
            "Maximum file size: 10 MB</p>",
            unsafe_allow_html=True,
        )

        if error:
            st.error(error)
            st.markdown(
                '<p class="dt-empty-hint">Upload another PDF to continue.</p>',
                unsafe_allow_html=True,
            )
        elif document is None:
            st.markdown(
                '<p class="dt-empty-hint">Upload a document to get started.</p>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<p class="dt-accepted">'
                f'<span class="dt-dot dt-dot-ok"></span>{html.escape(document.name)} '
                f"({format_file_size(document.size_bytes)}) · "
                f"{document.page_count} page"
                f"{'s' if document.page_count != 1 else ''} extracted.</p>",
                unsafe_allow_html=True,
            )


def render_status_section() -> None:
    document = current_document()
    if document is None:
        name = "Not uploaded"
        pages = "0"
        status_class = "dt-dot dt-dot-idle"
        status_text = "Waiting for document"
    else:
        name = html.escape(document.name)
        pages = str(document.page_count)
        status_class = "dt-dot dt-dot-ok"
        status_text = "Completed"

    st.markdown(
        '<p class="dt-section-title dt-section-title--plain">Document status</p>'
        '<div class="dt-status">'
        '<div class="dt-status-item">'
        '<span class="dt-status-label">Document name</span>'
        f'<span class="dt-status-value" title="{name}">{name}</span>'
        "</div>"
        '<div class="dt-status-item">'
        '<span class="dt-status-label">Total pages</span>'
        f'<span class="dt-status-value">{pages}</span>'
        "</div>"
        '<div class="dt-status-item">'
        '<span class="dt-status-label">Processing status</span>'
        f'<span class="dt-status-value"><span class="{status_class}"></span>{status_text}</span>'
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def render_preview_section() -> None:
    document = current_document()
    if document is None:
        return

    page = document.first_text_page()
    if page is None:
        return

    with st.container(border=True):
        st.markdown(
            '<div class="dt-preview-head">'
            '<p class="dt-section-title">Text preview</p>'
            f'<span class="dt-preview-page">Page {page.number}</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<p class="dt-preview-body">{html.escape(document.preview())}</p>'
            f'<p class="dt-preview-note">First {PREVIEW_CHAR_LIMIT} characters · '
            f"{document.char_count:,} characters extracted across "
            f"{document.page_count} page"
            f"{'s' if document.page_count != 1 else ''}.</p>",
            unsafe_allow_html=True,
        )


def render_qa_section() -> None:
    document = current_document()
    chunks = current_chunks()
    chat: list[dict] = st.session_state.get("chat", [])

    with st.container(border=True):
        title_col, action_col = st.columns([4, 1], vertical_alignment="center")
        with title_col:
            st.markdown(
                '<p class="dt-section-title">Ask DeepTrace</p>'
                '<p class="dt-section-hint">Answers are extracted from the '
                "document — never from general knowledge.</p>",
                unsafe_allow_html=True,
            )
        with action_col:
            if chat and st.button(
                "Clear chat", key="clear_chat", use_container_width=True
            ):
                st.session_state["chat"] = []
                st.rerun()

        if document is None:
            state_class = "dt-empty-state"
            state_text = "Upload a document to start asking questions."
        elif not chunks:
            state_class = "dt-empty-state"
            state_text = (
                "No searchable text was indexed from this document. "
                "Try a different PDF."
            )
        else:
            state_class = "dt-empty-state dt-empty-state--ready"
            state_text = (
                f"Document ready — {len(chunks)} passage"
                f"{'s' if len(chunks) != 1 else ''} indexed from "
                f"{document.page_count} page"
                f"{'s' if document.page_count != 1 else ''}."
            )

        st.markdown(
            f'<div class="{state_class}">'
            '<span class="dt-empty-icon" aria-hidden="true">'
            '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" '
            'stroke="currentColor" stroke-width="1.6" stroke-linecap="round" '
            'stroke-linejoin="round">'
            '<path d="M21 11.5a8.4 8.4 0 0 1-9 8.4 8.8 8.8 0 0 1-3.8-.9L3 21l1.9-4.6'
            'a8.4 8.4 0 0 1-1-4A8.4 8.4 0 0 1 12 4h.5a8.4 8.4 0 0 1 8.5 7.5z"/>'
            "</svg></span>"
            f'<span class="dt-empty-text">{state_text}</span>'
            "</div>",
            unsafe_allow_html=True,
        )

        for exchange in chat:
            render_chat_exchange(exchange)

        with st.form("question_form", border=False, clear_on_submit=True):
            input_col, button_col = st.columns([5, 1], vertical_alignment="bottom")
            with input_col:
                question = st.text_input(
                    "Question",
                    placeholder="Ask a question about your document...",
                    label_visibility="collapsed",
                    key="question_input",
                    disabled=document is None,
                )
            with button_col:
                submitted = st.form_submit_button(
                    "Submit",
                    type="primary",
                    use_container_width=True,
                    disabled=document is None,
                )

        if submitted:
            if not question.strip():
                st.warning("Type a question about the document first.")
            else:
                try:
                    answer = answer_question(question, chunks)
                except Exception:
                    # Keep the chat usable even if search fails unexpectedly.
                    answer = Answer(question=question.strip(), text=QUESTION_ERROR)
                st.session_state.setdefault("chat", []).append(
                    {"question": question.strip(), "answer": answer}
                )
                st.rerun()

        st.markdown(
            '<p class="dt-caption">Answers are extractive and verified against '
            "the retrieved passages. Open the evidence under each answer to check "
            "the page and relevance score.</p>",
            unsafe_allow_html=True,
        )


def render_chat_exchange(exchange: dict) -> None:
    """Render one question and its extractive answer with evidence."""
    answer: Answer = exchange["answer"]
    question = exchange["question"]

    with st.chat_message("user"):
        st.markdown(
            f'<div class="dt-chat-question">{html.escape(question)}</div>',
            unsafe_allow_html=True,
        )

    with st.chat_message("assistant"):
        st.markdown(
            f'<div class="dt-chat-answer">{html.escape(answer.text)}</div>',
            unsafe_allow_html=True,
        )
        if answer.evidence:
            with st.expander("View Supporting Evidence"):
                for item in answer.evidence:
                    score = 0.0 if item.score is None else item.score
                    st.markdown(
                        '<div class="dt-evidence">'
                        '<div class="dt-evidence-head">'
                        f'<span class="dt-evidence-page">Page {item.page}</span>'
                        '<span class="dt-evidence-score">'
                        f"Relevance {score:.2f}</span>"
                        "</div>"
                        f'<p class="dt-evidence-text">{html.escape(item.text)}</p>'
                        "</div>",
                        unsafe_allow_html=True,
                    )


def render_about() -> None:
    st.markdown(
        '<div class="dt-header">'
        "<h1>About DeepTrace</h1>"
        '<p class="dt-tagline">Document question answering with visible evidence.</p>'
        '<p class="dt-intro">DeepTrace is a small, self-contained Python application '
        "built to make reading long PDFs faster. Instead of guessing, every answer is "
        "tied to the passages of the uploaded document, so you can check the source "
        "yourself.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown(
            '<p class="dt-section-title">How it is built</p>'
            '<ul class="dt-list">'
            "<li><strong>Streamlit</strong> for the interface and navigation.</li>"
            "<li><strong>PyMuPDF</strong> for reading PDF pages and extracting text.</li>"
            "<li><strong>modules/pdf_reader.py</strong> for validation and extraction.</li>"
            "<li><strong>scikit-learn</strong> for TF-IDF vectors and cosine similarity.</li>"
            "<li><strong>modules/text_processor.py</strong> for cleaning and chunking text.</li>"
            "<li><strong>modules/qa_engine.py</strong> for retrieval and extractive answers.</li>"
            "<li><strong>modules/evidence.py</strong> for evidence extraction and verification.</li>"
            "</ul>",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p class="dt-meta">Phase 6 · PDF extraction, retrieval, extractive '
            "answers and verified evidence with page numbers and relevance scores.</p>",
            unsafe_allow_html=True,
        )


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def render_dashboard() -> None:
    render_header()

    upload_col, status_col = st.columns([1.7, 1], gap="large")
    with upload_col:
        render_upload_section()
    with status_col:
        render_status_section()

    render_preview_section()
    render_qa_section()


def render_upload_page() -> None:
    st.markdown(
        '<div class="dt-header">'
        "<h1>Upload Document</h1>"
        '<p class="dt-tagline">One PDF at a time, up to 10 MB.</p>'
        "</div>",
        unsafe_allow_html=True,
    )
    render_upload_section()
    render_status_section()
    render_preview_section()


def main() -> None:
    st.set_page_config(
        page_title="DeepTrace",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()

    page = render_sidebar()

    if page == "Upload Document":
        render_upload_page()
    elif page == "About DeepTrace":
        render_about()
    else:
        render_dashboard()


main()
