"""Basic RAG service for transcript question answering."""

from dataclasses import dataclass
import os

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import traceable

from app.services.storage_service import TranscriptSegment
from app.utils.config import CHROMA_DIR, Settings, get_settings
from app.utils.logging_config import get_logger


COLLECTION_NAME = "unimind_transcripts"
DEFAULT_CHUNK_SIZE = 1_200
DEFAULT_CHUNK_OVERLAP = 180
DEFAULT_TOP_K = 8

SUMMARY_QUESTION_PHRASES = (
    "what is this lecture about",
    "what is the lecture about",
    "summarize",
    "summary",
    "key topics",
    "main topics",
    "main ideas",
    "overview",
    "lecture about",
    "multiple-choice",
    "quiz",
    "flashcard",
    "flashcards",
    "study guide",
    "exam preparation",
    "possible exam questions",
)

logger = get_logger(__name__)


def _trace_index_inputs(inputs: dict) -> dict:
    transcript_text = inputs.get("transcript_text", "")
    transcript_segments = inputs.get("transcript_segments") or []
    return {
        "video_id": inputs.get("video_id"),
        "transcript_chars": len(transcript_text or ""),
        "transcript_segments": len(transcript_segments),
        "transcript_source": inputs.get("transcript_source"),
    }


def _trace_index_outputs(output) -> dict:
    return {
        "video_id": getattr(output, "video_id", None),
        "chunk_count": getattr(output, "chunk_count", None),
        "created": getattr(output, "created", None),
    }


def _trace_retrieval_inputs(inputs: dict) -> dict:
    return {
        "video_id": inputs.get("video_id"),
        "question": inputs.get("question"),
        "top_k": inputs.get("top_k"),
        "has_retrieval_query": bool(inputs.get("retrieval_query")),
    }


def _trace_documents_outputs(output) -> dict:
    return {
        "documents": [
            {
                "video_id": document.metadata.get("video_id"),
                "chunk_number": document.metadata.get("chunk_number"),
                "start_time": document.metadata.get("start_time"),
                "end_time": document.metadata.get("end_time"),
                "chars": len(document.page_content),
            }
            for document in output or []
        ]
    }


def _trace_answer_inputs(inputs: dict) -> dict:
    return {
        "video_id": inputs.get("video_id"),
        "question": inputs.get("question"),
        "language": inputs.get("language"),
        "top_k": inputs.get("top_k"),
        "has_chat_history": bool(inputs.get("chat_history")),
    }


def _trace_qa_outputs(output) -> dict:
    return {
        "answer_chars": len(getattr(output, "answer", "") or ""),
        "sources": [
            {
                "video_id": source.video_id,
                "chunk_number": source.chunk_number,
                "start_time": source.start_time,
                "end_time": source.end_time,
            }
            for source in getattr(output, "sources", []) or []
        ],
    }


class RAGError(Exception):
    """Raised when indexing, retrieval, or answering fails."""


@dataclass(frozen=True)
class IndexingResult:
    """Information about a transcript's vector index state."""

    video_id: str
    chunk_count: int
    created: bool
    persist_directory: str


@dataclass(frozen=True)
class RetrievedSource:
    """A retrieved transcript chunk used as answer context."""

    video_id: str
    chunk_number: int
    preview: str
    start_time: float | None = None
    end_time: float | None = None
    transcript_source: str | None = None
    estimated_timestamp: bool = False


@dataclass(frozen=True)
class QAResult:
    """RAG answer plus source previews."""

    answer: str
    sources: list[RetrievedSource]


def split_transcript(
    video_id: str,
    transcript_text: str,
    transcript_segments: list[TranscriptSegment] | None = None,
    transcript_source: str | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Split a transcript into numbered LangChain documents."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(transcript_text)
    segment_offsets = _segment_offsets(transcript_text, transcript_segments or [])
    search_cursor = 0
    documents = []

    for chunk_number, chunk in enumerate(chunks, start=1):
        chunk = chunk.strip()
        if not chunk:
            continue

        chunk_start = transcript_text.find(chunk, search_cursor)
        if chunk_start < 0:
            chunk_start = transcript_text.find(chunk)
        chunk_end = chunk_start + len(chunk) if chunk_start >= 0 else -1
        if chunk_start >= 0:
            search_cursor = chunk_end

        start_time, end_time, estimated_timestamp = _timestamp_for_chunk(
            segment_offsets,
            chunk_start,
            chunk_end,
        )
        metadata = {
            "video_id": video_id,
            "chunk_number": chunk_number,
            "source": f"{video_id}.txt",
        }
        if transcript_source:
            metadata["transcript_source"] = transcript_source
        if start_time is not None and end_time is not None:
            metadata["start_time"] = float(start_time)
            metadata["end_time"] = float(end_time)
            metadata["estimated_timestamp"] = bool(estimated_timestamp)

        documents.append(
            Document(
                page_content=chunk,
                metadata=metadata,
            )
        )

    return documents


@traceable(
    name="embedding_generation",
    run_type="chain",
    tags=["unimind", "embedding"],
    process_inputs=_trace_index_inputs,
    process_outputs=_trace_index_outputs,
)
def ensure_transcript_indexed(
    video_id: str,
    transcript_text: str,
    settings: Settings | None = None,
    vectorstore: Chroma | None = None,
    transcript_segments: list[TranscriptSegment] | None = None,
    transcript_source: str | None = None,
) -> IndexingResult:
    """Create Chroma embeddings for a transcript unless they already exist."""
    settings = settings or get_settings()
    vectorstore = vectorstore or get_vectorstore(settings)

    existing_count = get_indexed_chunk_count(vectorstore, video_id)
    if existing_count > 0:
        if transcript_segments and not indexed_chunks_have_timestamps(vectorstore, video_id):
            logger.info("Reindexing transcript with timestamp metadata video_id=%s", video_id)
            delete_indexed_chunks(vectorstore, video_id)
            existing_count = 0
        else:
            logger.info(
                "Transcript already indexed video_id=%s chunks=%s",
                video_id,
                existing_count,
            )
            return IndexingResult(
                video_id=video_id,
                chunk_count=existing_count,
                created=False,
                persist_directory=str(CHROMA_DIR),
            )

    if existing_count > 0:
        logger.info(
            "Transcript already indexed video_id=%s chunks=%s",
            video_id,
            existing_count,
        )
        return IndexingResult(
            video_id=video_id,
            chunk_count=existing_count,
            created=False,
            persist_directory=str(CHROMA_DIR),
        )

    documents = split_transcript(
        video_id,
        transcript_text,
        transcript_segments=transcript_segments,
        transcript_source=transcript_source,
    )
    if not documents:
        raise RAGError("Transcript is empty and cannot be indexed for question answering.")

    ids = [f"{video_id}:chunk:{document.metadata['chunk_number']}" for document in documents]

    try:
        logger.info(
            "OpenAI embedding call starting video_id=%s chunks=%s model=%s",
            video_id,
            len(documents),
            settings.openai_embedding_model,
        )
        vectorstore.add_documents(documents, ids=ids)
    except Exception as exc:
        logger.exception("Failed to index transcript video_id=%s", video_id)
        raise RAGError("Could not create embeddings for this transcript.") from exc

    logger.info("Transcript indexed video_id=%s chunks=%s", video_id, len(documents))
    return IndexingResult(
        video_id=video_id,
        chunk_count=len(documents),
        created=True,
        persist_directory=str(CHROMA_DIR),
    )


@traceable(
    name="rag_answer",
    run_type="chain",
    tags=["unimind", "rag"],
    process_inputs=_trace_answer_inputs,
    process_outputs=_trace_qa_outputs,
)
def answer_question(
    video_id: str,
    question: str,
    language: str,
    settings: Settings | None = None,
    top_k: int = DEFAULT_TOP_K,
    vectorstore: Chroma | None = None,
    llm: ChatOpenAI | None = None,
    chat_history: str | None = None,
    retrieval_query: str | None = None,
) -> QAResult:
    """Retrieve relevant transcript chunks and answer with a low-cost chat model."""
    settings = settings or get_settings()
    question = question.strip()
    if not question:
        raise RAGError("Please enter a question about the lecture.")

    language_instruction = _language_instruction(language)
    vectorstore = vectorstore or get_vectorstore(settings)
    retrieval_text = (retrieval_query or question).strip()

    try:
        retrieved_documents = retrieve_relevant_documents(
            vectorstore=vectorstore,
            video_id=video_id,
            question=question,
            retrieval_query=retrieval_text,
            top_k=top_k,
        )
    except Exception as exc:
        logger.exception("Failed to retrieve chunks video_id=%s", video_id)
        raise RAGError("Could not retrieve transcript chunks for this question.") from exc

    if not retrieved_documents:
        raise RAGError("No indexed transcript chunks were found for this video.")

    context = _format_context(retrieved_documents)
    memory_block = _format_memory_block(chat_history)
    prompt = (
        "You are UniMind, an AI university lecture assistant.\n"
        f"{language_instruction}\n"
        "Use only the retrieved transcript context below.\n"
        "Use the conversation memory only to interpret follow-up wording such as 'that', 'it', or 'the previous point'.\n"
        "Do not treat conversation memory as a factual source; factual claims must come from the transcript context.\n"
        "Never answer from general knowledge or generated study materials.\n"
        "If the retrieved transcript context does not support the requested fact, say exactly: "
        "\"The lecture does not contain enough information to answer this.\"\n"
        "The context is useful when it contains actual lecture content, even if the user asks a broad question.\n"
        "For broad or summarization questions, synthesize a concise lecture overview, key topics, or summary from the retrieved chunks.\n"
        "For quizzes, flashcards, and study guides, follow the requested structure exactly and base every item on the retrieved context.\n"
        "Do not refuse just because the question is high level.\n"
        "Only refuse when no relevant transcript context exists, the retrieved context is empty, or the requested fact is not supported by the context.\n"
        "Include short source citations using chunk numbers and timestamps when available, for example [chunk 2, 01:05-02:10].\n"
        "Keep the answer clear, concise, and useful for a student.\n\n"
        f"{memory_block}"
        f"Transcript context:\n{context}\n\n"
        f"Question: {question}"
    )

    try:
        llm = llm or ChatOpenAI(model=settings.openai_chat_model, temperature=0)
        logger.info(
            "OpenAI chat call starting video_id=%s model=%s prompt_chars=%s sources=%s",
            video_id,
            settings.openai_chat_model,
            len(prompt),
            len(retrieved_documents),
        )
        response = llm.invoke(prompt)
    except Exception as exc:
        logger.exception("Failed to answer question video_id=%s", video_id)
        raise RAGError("Could not generate an answer. Check your OpenAI API key and quota.") from exc

    answer = getattr(response, "content", str(response)).strip()
    sources = [_source_from_document(document) for document in retrieved_documents]

    logger.info(
        "Question answered video_id=%s sources=%s model=%s",
        video_id,
        len(sources),
        settings.openai_chat_model,
    )
    return QAResult(answer=answer, sources=sources)


@traceable(
    name="retrieval",
    run_type="retriever",
    tags=["unimind", "retrieval"],
    process_inputs=_trace_retrieval_inputs,
    process_outputs=_trace_documents_outputs,
)
def retrieve_relevant_documents(
    vectorstore: Chroma,
    video_id: str,
    question: str,
    top_k: int = DEFAULT_TOP_K,
    retrieval_query: str | None = None,
) -> list[Document]:
    """Retrieve chunks for a question, using broad coverage for summary prompts."""
    top_k = max(1, top_k)
    if is_summary_question(question):
        logger.info(
            "Local Chroma broad retrieval starting video_id=%s top_k=%s",
            video_id,
            top_k,
        )
        return get_broad_context_documents(vectorstore, video_id, top_k)

    logger.info(
        "OpenAI embedding retrieval call starting video_id=%s top_k=%s",
        video_id,
        top_k,
    )
    return vectorstore.similarity_search(
        retrieval_query or question,
        k=top_k,
        filter={"video_id": video_id},
    )


def is_summary_question(question: str) -> bool:
    """Return whether a question asks for a lecture-level overview."""
    normalized_question = " ".join(question.lower().strip(" ?!.\n\t").split())
    return any(phrase in normalized_question for phrase in SUMMARY_QUESTION_PHRASES)


def get_broad_context_documents(
    vectorstore: Chroma,
    video_id: str,
    top_k: int = DEFAULT_TOP_K,
) -> list[Document]:
    """Return representative chunks across a transcript for summaries."""
    result = vectorstore.get(where={"video_id": video_id}, include=["documents", "metadatas"])
    documents = _documents_from_chroma_get(result)
    if not documents:
        return []

    documents.sort(key=lambda document: int(document.metadata.get("chunk_number", 0)))
    return _sample_evenly(documents, max(1, top_k))


def get_vectorstore(settings: Settings | None = None) -> Chroma:
    """Return the persistent Chroma vector store."""
    settings = settings or get_settings()
    _require_openai_api_key()
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    embeddings = OpenAIEmbeddings(model=settings.openai_embedding_model)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )


def get_indexed_chunk_count(vectorstore: Chroma, video_id: str) -> int:
    """Return the number of Chroma chunks already stored for a video."""
    result = vectorstore.get(where={"video_id": video_id}, include=["metadatas"])
    return len(result.get("ids", []))


def get_chroma_document_count() -> int:
    """Return the total number of Chroma documents without creating embeddings."""
    collection = _get_chroma_collection_without_embeddings()
    if collection is None:
        return 0
    try:
        return int(collection.count())
    except Exception:
        return 0


def get_indexed_chunk_count_without_embeddings(video_id: str) -> int:
    """Return stored chunk count for a video without creating OpenAI embeddings."""
    collection = _get_chroma_collection_without_embeddings()
    if collection is None:
        return 0

    try:
        result = collection.get(where={"video_id": video_id}, include=["metadatas"])
    except Exception:
        logger.exception("Could not read local Chroma chunk count video_id=%s", video_id)
        return 0
    return len(result.get("ids", []) or [])


def get_representative_indexed_documents(video_id: str, limit: int = 3) -> list[Document]:
    """Return stored transcript chunks directly from Chroma without OpenAI calls."""
    collection = _get_chroma_collection_without_embeddings()
    if collection is None:
        return []

    try:
        result = collection.get(
            where={"video_id": video_id},
            include=["documents", "metadatas"],
        )
    except Exception:
        logger.exception("Could not read local Chroma documents video_id=%s", video_id)
        return []

    documents = _documents_from_chroma_get(result)
    documents.sort(key=lambda document: int(document.metadata.get("chunk_number", 0)))
    return _sample_evenly(documents, max(1, limit))


def indexed_chunks_have_timestamps(vectorstore: Chroma, video_id: str) -> bool:
    """Return whether indexed chunks already include timestamp metadata."""
    result = vectorstore.get(where={"video_id": video_id}, include=["metadatas"])
    metadatas = result.get("metadatas") or []
    return any(
        isinstance(metadata, dict)
        and "start_time" in metadata
        and "end_time" in metadata
        for metadata in metadatas
    )


def delete_indexed_chunks(vectorstore: Chroma, video_id: str) -> None:
    """Delete indexed chunks for a transcript so they can be rebuilt."""
    result = vectorstore.get(where={"video_id": video_id}, include=["metadatas"])
    chunk_ids = result.get("ids") or []
    if chunk_ids:
        vectorstore.delete(ids=chunk_ids)


def _documents_from_chroma_get(result: dict) -> list[Document]:
    """Build LangChain documents from a Chroma get result."""
    document_texts = result.get("documents") or []
    metadatas = result.get("metadatas") or [{} for _ in document_texts]

    documents = []
    for document_text, metadata in zip(document_texts, metadatas):
        if not document_text:
            continue
        documents.append(
            Document(
                page_content=document_text,
                metadata=metadata or {},
            )
        )

    return documents


def _get_chroma_collection_without_embeddings():
    """Return the Chroma collection without constructing an embedding client."""
    if not CHROMA_DIR.exists():
        return None

    try:
        import chromadb

        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        return client.get_collection(COLLECTION_NAME)
    except Exception:
        return None


def _sample_evenly(documents: list[Document], limit: int) -> list[Document]:
    """Select representative documents across the whole lecture."""
    if len(documents) <= limit:
        return documents

    if limit == 1:
        return [documents[0]]

    last_index = len(documents) - 1
    sampled_indices = [
        round(index * last_index / (limit - 1))
        for index in range(limit)
    ]
    return [documents[index] for index in sampled_indices]


def _require_openai_api_key() -> None:
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    validate_openai_api_key(api_key)


def validate_openai_api_key(api_key: str | None) -> None:
    """Validate the .env-provided OpenAI key without consulting .env.example."""
    api_key = (api_key or "").strip()
    if not api_key:
        raise RAGError("OPENAI_API_KEY is missing. Add it to .env to use RAG.")

    template_key_values = {
        "sk-your-api-key-here",
        "your-openai-api-key",
        "replace-me",
    }
    if api_key.lower() in template_key_values:
        raise RAGError("OPENAI_API_KEY still looks like a template value. Add a real key to .env to use RAG.")

    if not api_key.startswith("sk-"):
        raise RAGError("OPENAI_API_KEY is present but does not look like an OpenAI API key.")


def _format_context(documents: list[Document]) -> str:
    context_blocks = []
    for document in documents:
        video_id = document.metadata.get("video_id", "unknown")
        chunk_number = document.metadata.get("chunk_number", "unknown")
        timestamp = format_timestamp_range(
            _optional_float(document.metadata.get("start_time")),
            _optional_float(document.metadata.get("end_time")),
        )
        context_blocks.append(
            f"[video_id={video_id} chunk={chunk_number} timestamp={timestamp}]\n{document.page_content}"
        )
    return "\n\n".join(context_blocks)


def _format_memory_block(chat_history: str | None) -> str:
    chat_history = (chat_history or "").strip()
    if not chat_history:
        return ""
    return f"Current conversation memory:\n{chat_history}\n\n"


def _source_from_document(document: Document) -> RetrievedSource:
    preview = " ".join(document.page_content.split())
    if len(preview) > 360:
        preview = f"{preview[:360]}..."

    return RetrievedSource(
        video_id=str(document.metadata.get("video_id", "unknown")),
        chunk_number=int(document.metadata.get("chunk_number", 0)),
        preview=preview,
        start_time=_optional_float(document.metadata.get("start_time")),
        end_time=_optional_float(document.metadata.get("end_time")),
        transcript_source=(
            str(document.metadata.get("transcript_source"))
            if document.metadata.get("transcript_source") is not None
            else None
        ),
        estimated_timestamp=bool(document.metadata.get("estimated_timestamp", False)),
    )


def _language_instruction(language: str) -> str:
    if language == "German":
        return "Answer in German."
    return "Answer in English."


def format_seconds(seconds: float | int | None) -> str:
    """Format seconds as mm:ss or h:mm:ss."""
    if seconds is None:
        return "unavailable"

    total_seconds = max(0, int(float(seconds)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def format_timestamp_range(start_time: float | None, end_time: float | None) -> str:
    """Format a timestamp range for source citations."""
    if start_time is None or end_time is None:
        return "unavailable"
    return f"{format_seconds(start_time)} - {format_seconds(end_time)}"


def youtube_timestamp_url(video_id: str, start_time: float | None) -> str | None:
    """Return a YouTube timestamp URL for valid video IDs."""
    if start_time is None:
        return None
    if not isinstance(video_id, str) or len(video_id) != 11 or video_id.startswith("aud"):
        return None
    return f"https://www.youtube.com/watch?v={video_id}&t={max(0, int(start_time))}"


def _segment_offsets(
    transcript_text: str,
    transcript_segments: list[TranscriptSegment],
) -> list[tuple[int, int, TranscriptSegment]]:
    offsets = []
    cursor = 0
    for segment in transcript_segments:
        segment_text = segment.text.strip()
        if not segment_text:
            continue
        start_index = transcript_text.find(segment_text, cursor)
        if start_index < 0:
            start_index = transcript_text.find(segment_text)
        if start_index < 0:
            continue
        end_index = start_index + len(segment_text)
        offsets.append((start_index, end_index, segment))
        cursor = end_index
    return offsets


def _timestamp_for_chunk(
    segment_offsets: list[tuple[int, int, TranscriptSegment]],
    chunk_start: int,
    chunk_end: int,
) -> tuple[float | None, float | None, bool]:
    if chunk_start < 0 or chunk_end < 0:
        return None, None, False

    overlapping_segments = [
        segment
        for segment_start, segment_end, segment in segment_offsets
        if segment_start < chunk_end and segment_end > chunk_start
    ]
    if not overlapping_segments:
        return None, None, False

    return (
        min(segment.start_time for segment in overlapping_segments),
        max(segment.end_time for segment in overlapping_segments),
        any(segment.estimated for segment in overlapping_segments),
    )


def _optional_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
