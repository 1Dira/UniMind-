"""Runtime diagnostics for checking UniMind uses real local data."""

from dataclasses import dataclass
from pathlib import Path

from app.services.rag_service import (
    get_chroma_document_count,
    get_indexed_chunk_count_without_embeddings,
    get_representative_indexed_documents,
)
from app.utils.config import Settings
from app.utils.logging_config import get_logger
from app.utils.model_policy import DEFAULT_CHAT_MODEL, DEFAULT_EMBEDDING_MODEL


logger = get_logger(__name__)


@dataclass(frozen=True)
class SystemCheck:
    """Single diagnostic check result."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class RealSystemCheckResult:
    """Aggregated lightweight diagnostics for the processed lecture."""

    checks: tuple[SystemCheck, ...]
    transcript_characters: int
    chroma_document_count: int
    stored_chunk_count: int
    retrieved_chunk_count: int

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)


def run_real_system_check(
    *,
    video_id: str,
    transcript_path: Path,
    settings: Settings,
) -> RealSystemCheckResult:
    """Check local transcript, Chroma, retrieval, and model policy without OpenAI calls."""
    transcript_text = _read_transcript_text(transcript_path)
    chroma_document_count = get_chroma_document_count()
    stored_chunk_count = get_indexed_chunk_count_without_embeddings(video_id)
    retrieved_documents = get_representative_indexed_documents(video_id, limit=3)
    retrieved_chunk_count = len(retrieved_documents)

    model_config_valid = (
        settings.openai_chat_model == DEFAULT_CHAT_MODEL
        and settings.openai_embedding_model == DEFAULT_EMBEDDING_MODEL
        and settings.openai_key_loaded
    )

    checks = (
        SystemCheck(
            name="Transcript exists",
            passed=bool(transcript_text.strip()),
            detail=(
                f"{len(transcript_text):,} characters at {transcript_path}"
                if transcript_text.strip()
                else f"No readable transcript found at {transcript_path}"
            ),
        ),
        SystemCheck(
            name="Chroma collection has documents",
            passed=chroma_document_count > 0,
            detail=f"{chroma_document_count:,} documents stored locally",
        ),
        SystemCheck(
            name="Stored chunks for this lecture",
            passed=stored_chunk_count > 0,
            detail=f"{stored_chunk_count:,} chunks found for video_id={video_id}",
        ),
        SystemCheck(
            name="Retrieval returns chunks",
            passed=retrieved_chunk_count > 0,
            detail=f"{retrieved_chunk_count:,} representative chunks returned without OpenAI calls",
        ),
        SystemCheck(
            name="Model configuration valid",
            passed=model_config_valid,
            detail=(
                f"chat={settings.openai_chat_model}, embedding={settings.openai_embedding_model}, "
                f"OpenAI key loaded={'Yes' if settings.openai_key_loaded else 'No'}"
            ),
        ),
    )

    logger.info(
        "Real system check completed video_id=%s passed=%s transcript_chars=%s chroma_docs=%s chunks=%s retrieved=%s",
        video_id,
        all(check.passed for check in checks),
        len(transcript_text),
        chroma_document_count,
        stored_chunk_count,
        retrieved_chunk_count,
    )
    return RealSystemCheckResult(
        checks=checks,
        transcript_characters=len(transcript_text),
        chroma_document_count=chroma_document_count,
        stored_chunk_count=stored_chunk_count,
        retrieved_chunk_count=retrieved_chunk_count,
    )


def _read_transcript_text(transcript_path: Path) -> str:
    try:
        return transcript_path.read_text(encoding="utf-8")
    except OSError:
        return ""
