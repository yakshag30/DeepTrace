# DeepTrace — Smart Document Q&A System

**Ask questions. Discover answers. Verify the evidence.**

[![Deploy on Streamlit](https://img.shields.io/badge/Deploy%20on-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://share.streamlit.io/deploy?repository=yakshag30/DeepTrace&branch=main&mainModule=app.py)
[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/yakshag30/DeepTrace)
[![GitHub repo](https://img.shields.io/badge/GitHub-yakshag30%2FDeepTrace-181717?logo=github&logoColor=white)](https://github.com/yakshag30/DeepTrace)

Source code: [github.com/yakshag30/DeepTrace](https://github.com/yakshag30/DeepTrace)

DeepTrace is a lightweight Python and Streamlit application that turns a PDF
into a small, searchable knowledge base. Upload a document, ask a question in
plain language, and DeepTrace returns a concise answer built from sentences in
that document, together with the exact page and passage it came from.

> **Not a generative LLM.** DeepTrace does not call OpenAI, ChatGPT or any other
> generative AI service. The current version uses **TF-IDF retrieval** with
> **cosine similarity** and **extractive answering**: every answer is made of
> sentences copied verbatim from the uploaded PDF and verified against their
> source passage. If the document does not support an answer, DeepTrace refuses
> instead of guessing.

---

## Overview

Reading long reports to find a single figure or sentence is slow, and generic
chatbots happily answer from general knowledge without showing where the answer
came from. DeepTrace is intentionally different: it stays inside the uploaded
document and makes every claim checkable.

The result is a small, transparent document assistant:

- one PDF at a time, up to 10 MB;
- page-by-page text extraction with PyMuPDF;
- sentence-aware chunking that preserves page numbers;
- TF-IDF retrieval of the most relevant passages;
- extractive answers with a collapsible evidence panel;
- a chat history for the current session, with a Clear chat action.

---

## Problem statement

Important information is buried in long PDFs, and readers need to trust the
answer they get. Existing AI assistants often paraphrase or invent details and
provide no traceable source. DeepTrace addresses this by answering only from the
uploaded document, showing the supporting sentence, its page number and a
relevance score, and refusing questions the document cannot support.

---

## Objectives

- Make document questions answerable in seconds without leaving the browser.
- Keep every answer grounded in the uploaded PDF, with visible evidence.
- Extract text page by page so citations always reference the real page.
- Refuse questions unrelated to the document instead of using general knowledge.
- Remain lightweight: no paid APIs, databases, authentication or GPU models.
- Keep the interface simple, readable and responsive.

---

## Features

- **PDF upload** with validation for file type, size (10 MB), empty files,
  password protection, damaged files and scanned documents without text.
- **Page-by-page extraction** with PyMuPDF; original 1-based page numbers are
  preserved through chunking, retrieval and answers.
- **Document status** showing file name, total pages and processing status.
- **Text preview** of the first readable page.
- **TF-IDF retrieval** with cosine similarity; the top three passages are ranked.
- **Extractive answers** assembled from the best-matching document sentences.
- **Evidence verification** before an answer is shown:
  - each sentence must occur verbatim in its recorded passage;
  - the passage must belong to the recorded page;
  - the sentence must share terms with the question;
  - questions mostly about wording absent from the document are refused.
- **Evidence panel** ("View Supporting Evidence") with page number, passage and
  relevance score.
- **Refusal message** when the document cannot support an answer.
- **Chat history** for multiple questions on one document, plus **Clear chat**.
- **Session persistence**: the document and chat survive navigation during the
  active Streamlit session; the same PDF is not re-processed on every rerun.

---

## Technology stack

| Layer | Technology |
| --- | --- |
| Interface | Streamlit 1.67 (Python) |
| Styling | Hand-written CSS (`assets/style.css`) |
| PDF parsing | PyMuPDF 1.28 (`pymupdf`) |
| Retrieval | scikit-learn 1.9 TF-IDF + cosine similarity |
| Numerics | NumPy 2.5 |
| Text processing | Python standard library, regex-based sentences and chunking |

No database, no external API, no model download.

---

## System workflow

```text
Upload PDF
    │
    ▼
Validate (type · size · empty · password · readable · text present)
    │  invalid ──► readable error, no document is stored
    ▼
Extract text page by page (PyMuPDF)
    │
    ▼
Clean text and split into ~400-word, sentence-aligned chunks (60-word overlap)
    │  each chunk keeps its original page number
    ▼
User asks a question
    │
    ▼
TF-IDF + cosine similarity ranks chunks ──► top 3 passages
    │
    ▼
Score sentences inside those passages
    │
    ▼
Verify evidence (grounded in passage · correct page · query-term overlap)
    │  fails ──► "I could not find sufficient supporting information…"
    ▼
Extractive answer + collapsible evidence (page · passage · relevance)
    │
    ▼
Chat history (current session) · Clear chat
```

---

## Project structure

```text
DeepTrace/
├── app.py                  # Streamlit UI, navigation and session flow
├── requirements.txt        # Pinned runtime dependencies
├── requirements-dev.txt    # Test-only dependencies (pytest)
├── render.yaml             # Render Blueprint (native Python service)
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml         # 10 MB upload limit
├── modules/
│   ├── __init__.py
│   ├── pdf_reader.py       # Validation and page-by-page extraction
│   ├── text_processor.py   # Cleaning, tokenising and page-aware chunking
│   ├── qa_engine.py        # TF-IDF retrieval and extractive answering
│   └── evidence.py         # Evidence extraction, verification and formatting
├── assets/
│   └── style.css           # Dashboard theme
├── tests/                  # pytest suite (PDF, chunking, retrieval, evidence)
└── sample_data/            # Local PDFs for testing (ignored by Git)
```

---

## Requirements

- Python 3.10 or newer (tested with Python 3.12)
- pip
- The packages in `requirements.txt`

---

## Installation

```bash
git clone https://github.com/<your-username>/DeepTrace.git
cd DeepTrace

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Windows (Git Bash):
source .venv/Scripts/activate
# macOS / Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## Run locally

```bash
python -m streamlit run app.py
```

The app opens at <http://localhost:8501>.

To run headless on a specific port:

```bash
python -m streamlit run app.py --server.headless true --server.port 8501
```

### Using the app

1. Upload a **text-based PDF** (not a scan), up to 10 MB.
2. Check the document status and text preview.
3. Ask a question about the document and press **Submit**.
4. Read the answer and open **View Supporting Evidence** to check the page,
   passage and relevance score.
5. Ask more questions, or use **Clear chat** to start a fresh thread.

---

## Screenshots

Add these after the first deployment (place the files under
`docs/screenshots/`). The image tags are commented out so the README shows no
broken images until the files exist.

| Dashboard | Answers and evidence |
| --- | --- |
| `docs/screenshots/dashboard.png` *(placeholder)* | `docs/screenshots/evidence.png` *(placeholder)* |

```html
<!--
![DeepTrace dashboard](docs/screenshots/dashboard.png)
![DeepTrace answers with supporting evidence](docs/screenshots/evidence.png)
-->
```

---

## Live demo

> **Deployment links:** _Not deployed yet._ These entries stay explicit
> placeholders until each deploy is live **and** tested; do not fill them in on
> the strength of a green build alone.
>
> - **Streamlit Community Cloud:** _pending_ — replace with
>   `https://<app-name>.streamlit.app` after verifying the live app.
> - **Render:** _pending_ — replace with `https://<service-name>.onrender.com`
>   after verifying the live app.
>
> Deploy buttons for both platforms are linked at the top of this README.

---

## Deploy on Streamlit Community Cloud

DeepTrace needs no secrets, database or external service, which makes it a good
fit for Streamlit Community Cloud's free tier.

1. Push the repository to GitHub (see below) and make it **public**.
2. Sign in at <https://share.streamlit.io> with the GitHub account that owns the
   repository.
3. Choose **Create app** (or **New app**) and select **Deploy a public app from
   GitHub**.
4. Set:
   - **Repository:** `<your-username>/DeepTrace`
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Open **Advanced settings** and choose **Python 3.12** (the version this
   release was tested with). No secrets are required.
6. Click **Deploy** and wait for the build to finish.
7. Verify the live app: upload a text PDF, ask a question that the document
   answers, expand **View Supporting Evidence**, ask an unrelated question to
   confirm the refusal message, and use **Clear chat**.
8. Copy the live URL into the **Live demo** section above.

Notes:

- Streamlit Cloud installs `requirements.txt`; the pinned versions keep the build
  reproducible.
- `.streamlit/config.toml` keeps the 10 MB application upload limit.
- The app processes files in memory and stores nothing on disk, so no storage or
  secrets are needed.
- If the build fails, open the app's logs in Streamlit Cloud and check the Python
  version and dependency installation first.

---

## Deploy on Render

The repository includes `render.yaml`, a Render Blueprint that runs DeepTrace
as a native Python web service (no Dockerfile needed):

- **Build command:** `pip install -r requirements.txt`
- **Start command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
- **Health check:** `/_stcore/health`
- **Python:** `3.12.9` via the `PYTHON_VERSION` environment variable

Steps:

1. Push the project to GitHub (see below).
2. In the [Render Dashboard](https://dashboard.render.com), choose **New →
   Blueprint**.
3. Connect GitHub and select the DeepTrace repository. Render finds
   `render.yaml` and shows the `deeptrace` web service.
4. Click **Apply** (or **Deploy**). The first build installs the pinned
   requirements and starts Streamlit on Render's port.
5. When the service is live, open its `onrender.com` URL and test it: upload a
   text PDF, ask a supported question, open **View Supporting Evidence**, ask an
   unrelated question to confirm the refusal, and use **Clear chat**.

Manual alternative without the Blueprint: create a **Web Service**, set the
runtime to **Python 3**, use the build and start commands above, and set the
health check path to `/_stcore/health`. The start command must bind `0.0.0.0`
and `$PORT`; Streamlit's default `localhost:8501` is not reachable on Render.

Notes: Render's free web services sleep after inactivity and wake on the next
request, so the first visit may take several seconds. Uploads are processed in
memory, so no disk, database or secrets are required.

## Publish on GitHub

Create a **new empty repository** (no README, no license) to avoid conflicting
history. Then, from the `DeepTrace` folder:

```bash
git init
git add .
git commit -m "Initial commit: DeepTrace document Q&A"
git branch -M main

# Connect the new empty repository
git remote add origin https://github.com/<your-username>/DeepTrace.git
git push -u origin main
```

Optional, with the GitHub CLI:

```bash
gh repo create DeepTrace --public --source=. --remote=origin
git push -u origin main
```

If a repository already exists, do **not** force-push over it. Clone it, copy the
project files in, commit, and push normally. Never commit `.venv/`, `.env`,
`.streamlit/secrets.toml`, logs or local PDFs — all are covered by `.gitignore`.

---

## Quality checks

The release was verified locally with:

- PDF validation for invalid, empty, scanned, encrypted, oversized and non-PDF
  files;
- extraction and page-number checks across multi-page documents;
- chunking, TF-IDF ranking and extractive-answer regression tests;
- evidence-verification tests (forged passage, wrong page, score-only match);
- browser checks for upload, multiple questions, evidence display, refusal,
  Clear chat, navigation persistence and narrow-window layout;
- a dependency check (`pip check`) and a clean install from
  `requirements.txt`;
- an automated pytest suite: `python -m pytest` (40 tests covering PDF
  validation, page-aware chunking, retrieval, extractive answers and evidence
  verification).

---

## Limitations

- Retrieval is lexical (TF-IDF with light plural normalisation), not semantic;
  heavily paraphrased questions may be refused rather than guessed.
- Answers are quoted sentences, so a two-sentence answer can read as disjointed
  prose.
- Scanned PDFs are rejected because there is no OCR pipeline.
- Password-protected PDFs are rejected.
- One PDF at a time, maximum 10 MB.
- Chat history and the indexed document live only in the Streamlit session and
  are lost on reload or server restart.
- Complex, multi-column or table-heavy PDFs may extract text in an imperfect
  reading order.
- English stop-word handling; other languages are not specifically tuned.

---

## Future enhancements

- Semantic retrieval with local embeddings, still with page-level evidence.
- Optional answer synthesis using a self-hosted model, with citations required.
- OCR for scanned documents.
- Multi-document workspaces and cross-document answers.
- Export chat history or evidence as Markdown/JSON.
- Table and figure extraction.
- Persistent storage and user accounts (only if the deployment requires them).
- Automated tests and a CI workflow on GitHub.

---

## License

DeepTrace is released under the [MIT License](LICENSE).

You may use, modify and redistribute it, including commercially, as long as
the copyright and permission notice are retained. The software is provided
"as is", without warranty of any kind.
