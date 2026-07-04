# UniMind

UniMind is an AI-powered university lecture assistant for students. It turns YouTube lectures or uploaded audio recordings into searchable study content, then uses Retrieval-Augmented Generation (RAG) to answer questions, create summaries, generate quizzes and flashcards, and build study guides in English or German.

The project is presentation-ready for a school final: it includes a Streamlit web app, real transcript ingestion, ChromaDB persistence, LangChain tools and agent routing, conversation memory, LangSmith tracing/evaluation, interactive quiz scoring, Markdown exports, and cost controls for student credits.

## Project Overview

Students often have long lecture videos, audio recordings, or voice memos but no fast way to turn them into useful study material. UniMind solves this by:

- extracting or transcribing lecture text,
- storing the transcript locally,
- splitting it into searchable chunks,
- indexing chunks in ChromaDB,
- retrieving relevant chunks for questions and study tools,
- generating answers and materials with low-cost OpenAI models,
- showing source previews and timestamps when available.

## Features

- Streamlit web app with YouTube and Audio Upload tabs
- YouTube transcript extraction with `youtube-transcript-api`
- Optional audio/speech-to-text fallback with Whisper
- iPhone Voice Memos support through `.m4a` upload
- Local transcript cache in `data/transcripts/`
- Timestamp preservation for YouTube transcripts
- Estimated timestamps for uploaded audio transcripts when duration is available
- ChromaDB vector database persistence in `data/chroma/`
- RAG question answering with source previews
- Conversation memory for follow-up questions
- English and German answer/study-tool language support
- LangChain agent layer for QA, summaries, quiz, flashcards, and study guide tools
- Lecture summary button
- Working quiz generator with 5 multiple-choice questions
- Interactive quiz answering with radio buttons, final score, correct answers, user answers, and explanations
- Flashcard generator with grounded, source-aware front/back cards
- Study guide generator with concepts, definitions, exam notes, and possible exam questions
- Markdown export for generated quiz, flashcards, and study guide
- Session Results panel for latest summary and study materials
- Real System Check for local transcript, Chroma, retrieval, and model-policy diagnostics
- LangSmith tracing and evaluation script
- Demo mode that uses cached transcript and Chroma data without automatic new API work

## Architecture

High-level flow:

```text
YouTube URL or audio upload
        |
        v
Transcript ingestion
  - YouTube transcript API
  - Optional Whisper fallback/upload transcription
        |
        v
Transcript storage
  data/transcripts/VIDEO_ID.txt
        |
        v
RAG indexing
  split transcript -> OpenAI embeddings -> ChromaDB
        |
        v
Retrieval
  relevant chunks + metadata + timestamps
        |
        v
LangChain tools and agent routing
  QA | Summary | Quiz | Flashcards | Study Guide
        |
        v
Streamlit UI
  answers, sources, memory, exports, interactive quiz
```

Main modules:

- `streamlit_app.py`: web UI and workflow orchestration
- `app/services/youtube_service.py`: YouTube URL parsing and transcript download
- `app/services/audio_service.py`: YouTube/audio upload transcription fallback
- `app/services/storage_service.py`: transcript and metadata storage
- `app/services/rag_service.py`: chunking, embeddings, ChromaDB, retrieval, QA
- `app/services/memory_service.py`: Streamlit conversation memory
- `app/services/quiz_service.py`: quiz parsing and scoring
- `app/services/export_service.py`: Markdown export generation
- `app/agents/lecture_agent.py`: simple LangChain agent routing and fallback
- `app/tools/lecture_tools.py`: LangChain tool definitions
- `evaluate.py`: LangSmith dataset and evaluation runner

See [docs/architecture.md](docs/architecture.md) for a Mermaid diagram and detailed component notes.

## Tech Stack

- Python
- Streamlit
- LangChain
- LangChain OpenAI
- LangChain Chroma
- ChromaDB
- OpenAI API
- `youtube-transcript-api`
- `yt-dlp`
- Optional local Whisper or OpenAI Whisper API
- LangSmith
- `python-dotenv`
- `unittest`

## Environment Variables

Runtime configuration is loaded only from `.env`. `.env.example` is a template and is never used as a runtime source.

Create `.env`:

```powershell
Copy-Item .env.example .env
```

Required for RAG/QA:

```env
OPENAI_API_KEY=
OPENAI_CHAT_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

LangSmith:

```env
LANGCHAIN_API_KEY=
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=UniMind
```

Audio fallback:

```env
ENABLE_AUDIO_FALLBACK=false
MAX_AUDIO_TRANSCRIPTION_MINUTES=20
WHISPER_MODE=local
```

`.env.example` includes all current runtime variables. `.env` is ignored by Git.

## How To Run

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Start the app:

```powershell
streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit.

## Demo Flow

Recommended 5-minute presentation flow:

1. Start the app with `streamlit run streamlit_app.py`.
2. Turn on `Demo mode: use cached lecture data only`.
3. Load a cached transcript from the dropdown.
4. Show Project Status and Real System Check.
5. Ask a lecture question.
6. Click Lecture Summary.
7. Generate Quiz, answer it, and submit for a score.
8. Generate Flashcards or Study Guide.
9. Download generated study material as Markdown.
10. Open the sidebar diagnostics and mention LangSmith tracing.

For first-time setup, process one lecture once with demo mode off so UniMind can create the cached transcript and Chroma chunks.

## Cost Control

UniMind is designed for limited student credits:

- Default chat model: `gpt-4o-mini`
- Default embedding model: `text-embedding-3-small`
- Unsupported or expensive model overrides are rejected by `app/utils/model_policy.py`
- Existing Chroma chunks are reused; transcripts are not re-embedded when already indexed
- Demo mode avoids YouTube fetching, audio transcription, and new embedding creation
- QA and study tools only call the chat model when the user clicks the relevant button
- Audio fallback is disabled by default
- Audio transcription requires user confirmation
- Long audio is blocked by `MAX_AUDIO_TRANSCRIPTION_MINUTES`
- OpenAI call sites are logged without printing API keys
- Real System Check does not call OpenAI

## How UniMind Reduces Hallucinations

UniMind is designed to answer from lecture evidence first, not from general model knowledge:

- Normal QA retrieves original transcript chunks from ChromaDB before generating an answer.
- QA memory is limited to previous user questions and assistant QA answers. Generated summaries, quizzes, flashcards, study guides, and quiz results are stored separately and excluded from QA context.
- Answers show retrieved source chunks, video IDs, chunk numbers, and timestamps when available.
- The QA prompt tells the model to refuse when the retrieved lecture context is empty or does not support the requested fact.
- Unsupported questions, such as asking for unrelated world facts, should return a "lecture context does not contain enough information" style answer instead of using general knowledge.
- `evaluate.py` includes checks for retrieval relevance, answer groundedness, answer quality, hallucination risk, and latency.
- LangSmith can trace ingestion, retrieval, agent routing, and study tool calls so weak answers can be inspected.

## LangSmith Usage

LangSmith is optional but supported for tracing and evaluation.

The app traces:

- transcript ingestion
- embedding generation
- retrieval
- RAG answering
- agent routing
- quiz generation
- flashcards generation
- study guide generation
- audio fallback ingestion

Run local metrics only:

```powershell
python evaluate.py --local-only
```

Create/update the LangSmith dataset:

```powershell
python evaluate.py --dataset-only
```

Run the LangSmith evaluation:

```powershell
python evaluate.py
```

If LangSmith returns `403 Forbidden`, verify that `LANGCHAIN_API_KEY` belongs to the workspace where the `UniMind` project should be created and has tracing/evaluation access.

## Validation

Run the final validation commands:

```powershell
python -m unittest discover -s tests
python -m compileall app streamlit_app.py evaluate.py
```

Optional import check:

```powershell
python -c "from app.services.youtube_service import extract_video_id; print(extract_video_id('https://youtu.be/dQw4w9WgXcQ'))"
```

## Deployment Readiness

- The app runs with `streamlit run streamlit_app.py`
- `.env` is ignored by Git
- `.env.example` documents all required runtime settings
- `requirements.txt` includes app, RAG, Chroma, OpenAI, LangSmith, and transcript dependencies
- `data/chroma/`, `data/audio/`, `.venv/`, `.vscode/`, logs, and Python caches are ignored
- No real API keys should be committed
- Secrets are never printed in diagnostics

For Streamlit Community Cloud or another host, configure environment variables in the host's secret manager instead of committing `.env`.

## Folder Structure

```text
UniMind/
|-- app/
|   |-- pages/          # Future Streamlit pages
|   |-- components/     # Reusable UI components
|   |-- services/       # YouTube, storage, RAG, audio, memory, quiz, export services
|   |-- agents/         # Simple lecture and study agent routing layer
|   |-- tools/          # LangChain lecture and study tools
|   |-- database/       # Future database/vector store integrations
|   `-- utils/          # Config, model policy, and logging utilities
|-- assets/             # Logo and favicon assets
|-- data/
|   |-- audio/          # Temporary audio files for Whisper transcription
|   |-- transcripts/    # Cached transcript text files
|   |-- embeddings/     # Future embedding artifacts
|   `-- chroma/         # ChromaDB persistence
|-- docs/               # Project documentation and presentation notes
|-- logs/               # Runtime logs
|-- tests/              # Unit tests
|-- .env.example
|-- .gitignore
|-- requirements.txt
|-- README.md
|-- evaluate.py
`-- streamlit_app.py
```

## Future Improvements

- Richer LangSmith evaluation datasets and grading rubrics
- Better structured JSON output for quizzes and flashcards
- Optional PDF export for study guides
- Potential future UI: Chainlit for a chat-focused interface
- Multi-lecture workspaces
- User accounts and persistent learning history
- More precise timestamp retrieval for audio uploads
- More robust local Whisper setup instructions per operating system
- Deployment-specific configuration examples
