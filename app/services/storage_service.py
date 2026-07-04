"""Transcript persistence helpers."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re

from app.utils.config import TRANSCRIPTS_DIR


VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")


class StorageError(Exception):
    """Raised when transcript storage fails."""


@dataclass(frozen=True)
class TranscriptSegment:
    """One timestamped transcript segment."""

    text: str
    start_time: float
    end_time: float
    estimated: bool = False


def get_transcript_path(video_id: str) -> Path:
    """Return the local transcript path for a YouTube video ID."""
    if not VIDEO_ID_PATTERN.fullmatch(video_id):
        raise StorageError("Invalid YouTube video ID for transcript storage.")

    return TRANSCRIPTS_DIR / f"{video_id}.txt"


def get_transcript_metadata_path(video_id: str) -> Path:
    """Return the local metadata path for a transcript."""
    if not VIDEO_ID_PATTERN.fullmatch(video_id):
        raise StorageError("Invalid YouTube video ID for transcript metadata storage.")

    return TRANSCRIPTS_DIR / f"{video_id}.json"


def save_transcript(
    video_id: str,
    transcript_text: str,
    source: str | None = None,
    segments: list[TranscriptSegment] | None = None,
) -> Path:
    """Save transcript text as data/transcripts/VIDEO_ID.txt."""
    TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    transcript_path = get_transcript_path(video_id)
    transcript_path.write_text(transcript_text, encoding="utf-8")
    if source or segments is not None:
        save_transcript_metadata(video_id, source=source, segments=segments)
    return transcript_path


def save_transcript_metadata(
    video_id: str,
    source: str | None = None,
    segments: list[TranscriptSegment] | None = None,
) -> Path:
    """Save transcript metadata such as extraction source."""
    TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    metadata_path = get_transcript_metadata_path(video_id)
    existing_metadata = _load_transcript_metadata(video_id) or {}
    metadata = dict(existing_metadata)
    if source is not None:
        metadata["source"] = source
    if segments is not None:
        metadata["segments"] = [asdict(segment) for segment in segments]

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return metadata_path


def load_cached_transcript(video_id: str) -> str | None:
    """Return a cached transcript when it exists locally."""
    transcript_path = get_transcript_path(video_id)
    if not transcript_path.exists():
        return None

    return transcript_path.read_text(encoding="utf-8")


def load_transcript_source(video_id: str) -> str | None:
    """Return the transcript source stored in metadata, when available."""
    metadata = _load_transcript_metadata(video_id)
    if not metadata:
        return None

    source = metadata.get("source")
    return str(source) if source else None


def load_transcript_segments(video_id: str) -> list[TranscriptSegment]:
    """Return timestamp segments stored for a transcript."""
    metadata = _load_transcript_metadata(video_id)
    raw_segments = metadata.get("segments") if metadata else None
    if not isinstance(raw_segments, list):
        return []

    segments = []
    for raw_segment in raw_segments:
        if not isinstance(raw_segment, dict):
            continue
        text = str(raw_segment.get("text", "")).strip()
        if not text:
            continue
        try:
            start_time = float(raw_segment.get("start_time", 0))
            end_time = float(raw_segment.get("end_time", start_time))
        except (TypeError, ValueError):
            continue
        segments.append(
            TranscriptSegment(
                text=text,
                start_time=max(0.0, start_time),
                end_time=max(start_time, end_time),
                estimated=bool(raw_segment.get("estimated", False)),
            )
        )

    return segments


def get_transcript_stats(transcript_text: str) -> dict[str, int]:
    """Return basic statistics for displaying transcript metadata."""
    words = transcript_text.split()
    lines = [line for line in transcript_text.splitlines() if line.strip()]
    return {
        "characters": len(transcript_text),
        "words": len(words),
        "lines": len(lines),
    }


def _load_transcript_metadata(video_id: str) -> dict | None:
    metadata_path = get_transcript_metadata_path(video_id)
    if not metadata_path.exists():
        return None

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None

    return metadata if isinstance(metadata, dict) else None
