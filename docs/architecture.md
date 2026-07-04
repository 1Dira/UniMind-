# UniMind Architecture

## Mermaid Diagram

```mermaid
flowchart TD
    A[Student input] --> B{Input type}
    B -->|YouTube URL| C[YouTube transcript service]
    B -->|Uploaded audio| D[Audio upload service]
    C -->|Transcript found| E[Transcript storage]
    C -->|No transcript| F[Optional Whisper fallback]
    D --> F
    F --> E
    E --> G[Transcript metadata and timestamps]
    E --> H[RAG indexing]
    H --> I[Text splitter]
    I --> J[OpenAI embeddings<br/>text-embedding-3-small]
    J --> K[ChromaDB<br/>data/chroma]
    K --> L[Retriever]
    L --> M[Retrieved chunks<br/>text + metadata + timestamps]
    M --> N[LangChain agent router]
    N --> O[Lecture QA Tool]
    N --> P[Lecture Summary Tool]
    N --> Q[Quiz Tool]
    N --> R[Flashcard Tool]
    N --> S[Study Guide Tool]
    O --> T[OpenAI chat<br/>gpt-4o-mini]
    P --> T
    Q --> T
    R --> T
    S --> T
    T --> U[Streamlit UI]
    U --> V[Conversation memory<br/>session_state]
    U --> W[Interactive quiz scoring]
    U --> X[Markdown exports]
    U --> Y[Source citations and timestamps]
    N --> Z[LangSmith traces]
    H --> Z
    L --> Z
    T --> Z
```

## Component Responsibilities

### Streamlit UI

`streamlit_app.py` coordinates the user workflow:

- YouTube lecture processing
- audio upload processing
- demo mode
- transcript stats
- RAG status
- conversation memory display
- QA and study tool buttons
- interactive quiz UI
- Markdown downloads
- diagnostics and admin/debug panels

### Transcript Ingestion

`app/services/youtube_service.py` extracts video IDs and downloads YouTube transcripts with timestamp metadata.

`app/services/audio_service.py` handles optional audio transcription from YouTube audio or uploaded files. It enforces duration limits and requires user confirmation.

### Storage

`app/services/storage_service.py` saves transcript text and metadata under `data/transcripts/`.

### RAG

`app/services/rag_service.py` splits transcripts into chunks, creates embeddings with `text-embedding-3-small`, stores chunks in ChromaDB, retrieves relevant chunks, and answers questions with `gpt-4o-mini`.

### Vector Database

ChromaDB persists data in `data/chroma/` with the collection name `unimind_transcripts`. Chunks include:

- `video_id`
- `chunk_number`
- `start_time`
- `end_time`
- `transcript_source`
- transcript text

### Agents and Tools

`app/tools/lecture_tools.py` defines the LangChain tools:

- Lecture QA Tool
- Lecture Summary Tool
- Quiz Tool
- Flashcard Tool
- Study Guide Tool

`app/agents/lecture_agent.py` routes requests to the correct tool and falls back to direct RAG when needed.

### Memory

`app/services/memory_service.py` stores current-session chat history in Streamlit `session_state`. It builds memory-aware retrieval queries for follow-up questions.

### Quiz Interaction

`app/services/quiz_service.py` parses generated multiple-choice quiz Markdown and scores user answers locally. This does not call OpenAI.

### Exports

`app/services/export_service.py` creates Markdown exports for quiz, flashcards, and study guide outputs.

### LangSmith

LangSmith tracing is added with `@traceable` decorators around ingestion, embeddings, retrieval, agent routing, and study tool generation. `evaluate.py` creates evaluation examples and computes lightweight metrics.

## Deployment Notes

- Runtime config comes from `.env` locally or host secrets in deployment.
- `.env` is ignored by Git.
- Use `requirements.txt` for dependency installation.
- Start command: `streamlit run streamlit_app.py`.
- Keep `data/chroma/` out of Git unless the deployment intentionally ships a demo vector store.
