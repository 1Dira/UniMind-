# UniMind Presentation Notes

## 5-Minute Demo Script

1. Open UniMind in Streamlit and show the hero section.
2. Turn on demo mode and load a cached lecture.
3. Show the Project Status panel: transcript source, chunks indexed, RAG active, memory active, agent tools active, LangSmith active.
4. Click Real System Check to prove the transcript, Chroma collection, retrieval, and model configuration are real.
5. Ask a question such as "What is this lecture about?"
6. Ask a follow-up such as "Explain that more simply" to show memory.
7. Click Lecture Summary.
8. Generate Quiz, answer the radio-button questions, and submit the quiz to show the score and explanations.
9. Generate Flashcards or Study Guide.
10. Download one generated result as Markdown.
11. Briefly show LangSmith/evaluation support and close with next steps.

## Problem UniMind Solves

Students often have lecture videos or voice recordings but limited time to review them. Raw lecture recordings are hard to search, summarize, and convert into exam preparation material. UniMind turns those recordings into an AI study workspace.

## How RAG Works

1. A transcript is created from a YouTube transcript or audio transcription.
2. UniMind saves the transcript locally in `data/transcripts/`.
3. The transcript is split into chunks.
4. Chunks are embedded with `text-embedding-3-small`.
5. Chunks are stored in persistent ChromaDB at `data/chroma/`.
6. When the student asks a question, UniMind retrieves relevant chunks.
7. The chat model answers using only retrieved lecture context and cites source chunks/timestamps.

## How Agents and Tools Are Used

UniMind keeps the agent layer simple and reliable:

- Lecture QA Tool answers specific and follow-up questions.
- Lecture Summary Tool handles broad summary questions.
- Quiz Tool generates multiple-choice quizzes.
- Flashcard Tool generates front/back study cards.
- Study Guide Tool creates exam-focused notes.

The agent routes the user request to the right tool. If a tool fails, UniMind falls back to direct RAG answering.

## How Memory Works

Conversation memory is stored in Streamlit `session_state`. Each user question and assistant answer is saved for the current session. Follow-up questions such as "Explain that more simply" are rewritten with recent context so retrieval can find the right lecture chunks. Memory is session-only and can be cleared with the Clear conversation button.

## How LangSmith Is Used

LangSmith tracing is enabled through `.env`:

```env
LANGCHAIN_API_KEY=
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=UniMind
```

UniMind traces ingestion, embeddings, retrieval, RAG answering, agent routing, quiz generation, flashcards, and study guide generation. The `evaluate.py` script includes example evaluation cases for lecture summaries, fact retrieval, follow-up memory, unsupported questions, German answers, and study tool generation. Metrics include retrieval relevance, answer groundedness, answer quality, hallucination risk, and latency.

## How UniMind Reduces Hallucinations

UniMind retrieves transcript chunks from ChromaDB before answering, shows source chunks and timestamps, and refuses unsupported questions when the lecture context does not contain enough information. QA memory uses only previous QA turns; generated summaries, quizzes, flashcards, and study guides are stored separately and excluded from normal QA context.

## Challenges

- Keeping costs low while still using real OpenAI models.
- Handling YouTube videos with no transcript.
- Preserving timestamps through chunking and retrieval.
- Making generated quiz Markdown parseable enough for interactive scoring.
- Keeping the agent simple instead of overengineering it.
- Avoiding accidental `.env.example` runtime usage.

## Next Steps

- Add structured JSON output for quizzes and flashcards.
- Add optional PDF export.
- Add multi-lecture workspaces.
- Improve timestamp retrieval for audio uploads.
- Add larger LangSmith evaluation sets.
- Prepare cloud deployment settings for Streamlit Community Cloud or another host.
