# Architecture

This document describes the current source code. Supported models are listed in the
[README](../README.md#language-models), and deployment steps in [DEPLOYMENT_COLAB.md](DEPLOYMENT_COLAB.md).

## Components

| Component | Responsibility | Main files |
| --- | --- | --- |
| Frontend | Single-page interface without a framework or bundler. `server.js` serves the files and tells the browser where the API is. | `frontend/index.html`, `app.js`, `js/`, `server.js` |
| API | HTTP routes, input validation and authentication. Every request is resolved to one owner. | `backend/main.py`, `backend/api/` |
| Services | Business logic per feature. | `backend/*_service.py`, `study_*.py`, `quiz_*.py` |
| Stores | Relational data, on SQLite or PostgreSQL. | `backend/*_store.py`, `db.py` |
| Vector store | Document chunks and embeddings, on ChromaDB or pgvector. | `backend/vector_store.py` |
| Model access | Public model IDs mapped to Ollama references; models are pulled on first use. | `backend/model_registry.py`, `llm_backend.py` |
| Prompts | Prompt templates, separate from the code. | `prompts/`, `backend/prompt_loader.py` |

Routes call services, and services call stores. Stores never call a language model. The backend runs
as **one** Uvicorn worker because indexing uses an in-process lock.

## LLM-based and rule-based parts

| Function | Method |
| --- | --- |
| Chat answers, summaries, flashcards, multiple-choice questions, quiz explanations | Language model |
| Descriptions of PDF figures (optional) | Vision model |
| Chunk retrieval | Embedding similarity (`bge-m3`) |
| Validation of generated content, fill-in-the-blank and matching activities, quiz scoring | Rules |
| Study scheduling, adaptation and progress | Rules |

The study planner never calls a language model. The same input always produces the same schedule.

## Main workflows

**Document upload** (`api/documents.py`, `ingest.py`). The text is extracted, with OCR for scanned pages
(`pdf_ocr.py`), then split into chunks of 800 characters with an overlap of 150, embedded and stored. Figures
are processed in the background (`visual_enrichment.py`); the resulting chunks are used only by chat.

**Chat** (`api/conversations.py`, `rag_service.py`). A conversation belongs to one document and one model.
The four most similar chunks and a shortened recent history form the prompt. The answer is streamed and
saved with its citations. If no chunk is found, a fixed "I don't know" answer is returned without a model call.

**Summary** (`summary_jobs.py`, `summary_service.py`). A background job reads the whole document in source
order, in as few model calls as possible. Statements that clearly contradict the document are removed
(`summary_accuracy.py`).

**Flashcards** (`flashcard_service.py`). Cards are generated from the whole document. Each card is checked for
form, duplicates and support in the text before it is saved.

**Quiz** (`quiz_service.py`, `quiz_units.py`, `flashcard_quiz_service.py`). A quiz requires flashcards
created by the same model. The model writes the multiple-choice questions in at most three calls, and each
question is validated against the document. Fill-in-the-blank and matching activities are built from the
flashcards without a model call. A quiz can contain fewer questions than requested when too few pass.
`quiz_attempt_service.py` handles saving, scoring and history.

**Study planner** (`api/planner_v2.py`, `study_plan_api_service.py`):

1. `study_scheduler.py` turns each document's study state into ordered activities and places them in the
   learner's free time before the deadline. Time that does not fit is reported as a shortfall.
2. The learner previews the schedule. Confirming it recalculates the schedule on the server and saves it.
3. `study_adaptation.py` proposes changes after a quiz, a missed session or a changed deadline. A score below
   60% adds one review and one quiz retry; a higher score changes nothing.

`google_calendar_sync.py` optionally removes busy times from the available time and exports sessions. A
calendar error never undoes a planner action. `api/planner_legacy.py` keeps the earlier task-based planner;
the interface uses only its availability routes.

## Storage

One profile is used per run, selected at startup by `DATABASE_URL`:

| Data | SQLite mode (default, used on Colab) | Durable mode (`DATABASE_URL` set) |
| --- | --- | --- |
| Accounts, chats, generated content, plans | SQLite, `data/conversations.db` | PostgreSQL (Supabase) |
| Chunks and embeddings | ChromaDB, `vectorstore/` | pgvector, table `document_chunks` |
| Original files | `data/users/<owner_id>/` | Private Supabase Storage bucket |

Passwords are hashed with Argon2, session tokens are stored as hashes, and Google refresh tokens are encrypted.

## Diagrams and reports

- [System architecture diagram](simple-flows/system-architecture/index.html) used for the thesis
- [Runtime components and deployment profiles](system-architecture/README.md)
- [Sequence diagrams](simple-flows/) for each feature
- Inspection reports: [Chapter 3](chapter3-inspection-report.md),
  [study planner](study-planner-pipeline-audit.md)

The diagrams and reports are kept as written for the thesis and can differ from the current code. In
particular, topic extraction and topic mastery (`topic_extractor.py`, `mastery_service.py`) have been removed
but still appear in the document upload, quiz submission, study session and progress diagrams, which are
marked as historical.
