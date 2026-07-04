"""Export helpers for UniMind study materials."""

from collections.abc import Iterable
from datetime import datetime
from html import unescape
import re

from app.services.rag_service import RetrievedSource, format_timestamp_range, youtube_timestamp_url


EXPORT_LABELS = {
    "summary": "Lecture Summary",
    "quiz": "Quiz",
    "flashcards": "Flashcards",
    "study_guide": "Study Guide",
}


def build_study_material_markdown(
    *,
    title: str,
    content: str,
    video_id: str,
    transcript_source: str,
    language: str,
    sources: Iterable[RetrievedSource] | None = None,
) -> str:
    """Return copy-friendly Markdown for generated study material."""
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"# {title}",
        "",
        f"- Video ID: `{video_id}`",
        f"- Transcript source: {transcript_source}",
        f"- Language: {language}",
        f"- Exported: {created_at}",
        "",
        "## Content",
        "",
        _normalize_markdown_text(content) or "_No content generated yet._",
    ]

    source_items = list(sources or [])
    if source_items:
        lines.extend(["", "## Sources", ""])
        for source in source_items:
            timestamp = format_timestamp_range(source.start_time, source.end_time)
            timestamp_url = youtube_timestamp_url(source.video_id, source.start_time)
            timestamp_text = f"[{timestamp}]({timestamp_url})" if timestamp_url else timestamp
            estimated = " estimated" if source.estimated_timestamp else ""
            preview = _normalize_markdown_text(source.preview)
            lines.append(
                f"- Video `{source.video_id}`, chunk {source.chunk_number}, "
                f"timestamp {timestamp_text}{estimated}: {preview}"
            )

    return "\n".join(lines).strip() + "\n"


def build_export_filename(video_id: str, material_key: str) -> str:
    """Return a safe Markdown filename for a generated material export."""
    safe_video_id = re.sub(r"[^A-Za-z0-9_-]+", "-", video_id).strip("-") or "lecture"
    safe_material = re.sub(r"[^a-z0-9_-]+", "-", material_key.lower()).strip("-") or "study-material"
    return f"unimind_{safe_video_id}_{safe_material}.md"


def _normalize_markdown_text(value: str) -> str:
    value = unescape(str(value or "")).replace("\r\n", "\n").replace("\r", "\n")
    return value.strip()
