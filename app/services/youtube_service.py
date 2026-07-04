"""YouTube transcript retrieval service."""

from collections.abc import Iterable
from dataclasses import dataclass
import re
from urllib.parse import parse_qs, urlparse

from youtube_transcript_api import YouTubeTranscriptApi
from langsmith import traceable

from app.services.storage_service import TranscriptSegment
from app.utils.logging_config import get_logger


logger = get_logger(__name__)

VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")


def _trace_transcript_inputs(inputs: dict) -> dict:
    return {
        "video_id": inputs.get("video_id"),
        "languages": list(inputs.get("languages") or []),
    }


def _trace_transcript_outputs(output) -> dict:
    return {
        "chars": len(getattr(output, "text", "") or ""),
        "segments": len(getattr(output, "segments", []) or []),
    }


class TranscriptError(Exception):
    """Raised when a YouTube transcript cannot be retrieved."""


class NoTranscriptAvailableError(TranscriptError):
    """Raised when the video exists but has no accessible transcript."""


class VideoUnavailableError(TranscriptError):
    """Raised when the video itself is unavailable."""


@dataclass(frozen=True)
class YouTubeTranscript:
    """A YouTube transcript with timestamp metadata."""

    text: str
    segments: list[TranscriptSegment]


def extract_video_id(youtube_url: str) -> str:
    """Extract an 11-character YouTube video ID from common URL formats."""
    value = youtube_url.strip()
    if not value:
        raise TranscriptError("Please enter a YouTube URL.")

    if VIDEO_ID_PATTERN.fullmatch(value):
        return value

    parsed_url = urlparse(value)
    hostname = (parsed_url.hostname or "").lower()

    if hostname in {"youtu.be", "www.youtu.be"}:
        video_id = parsed_url.path.strip("/").split("/")[0]
        if VIDEO_ID_PATTERN.fullmatch(video_id):
            return video_id

    if hostname.endswith("youtube.com") or hostname.endswith("youtube-nocookie.com"):
        query_video_id = parse_qs(parsed_url.query).get("v", [""])[0]
        if VIDEO_ID_PATTERN.fullmatch(query_video_id):
            return query_video_id

        path_parts = [part for part in parsed_url.path.split("/") if part]
        for prefix in ("embed", "shorts", "live"):
            if prefix in path_parts:
                candidate_index = path_parts.index(prefix) + 1
                if candidate_index < len(path_parts):
                    video_id = path_parts[candidate_index]
                    if VIDEO_ID_PATTERN.fullmatch(video_id):
                        return video_id

    raise TranscriptError("Could not extract a valid YouTube video ID from the URL.")


def fetch_transcript(video_id: str, languages: Iterable[str] = ("en", "en-US", "en-GB")) -> str:
    """Download and return a transcript as plain text."""
    return fetch_transcript_with_timestamps(video_id, languages=languages).text


@traceable(
    name="transcript_ingestion",
    run_type="chain",
    tags=["unimind", "ingestion", "youtube"],
    process_inputs=_trace_transcript_inputs,
    process_outputs=_trace_transcript_outputs,
)
def fetch_transcript_with_timestamps(
    video_id: str,
    languages: Iterable[str] = ("en", "en-US", "en-GB"),
) -> YouTubeTranscript:
    """Download and return a transcript with timestamp segments."""
    if not VIDEO_ID_PATTERN.fullmatch(video_id):
        raise TranscriptError("Invalid YouTube video ID.")

    try:
        transcript_items = _fetch_transcript_items(video_id, tuple(languages))
        segments = _format_transcript_segments(transcript_items)
        transcript_text = "\n".join(segment.text for segment in segments).strip()
    except TranscriptError:
        raise
    except Exception as exc:
        logger.exception("Transcript download failed for video_id=%s", video_id)
        error_name = exc.__class__.__name__
        if error_name in {"TranscriptsDisabled", "NoTranscriptAvailable", "NoTranscriptFound"}:
            raise NoTranscriptAvailableError(_friendly_error_message(exc)) from exc
        if error_name == "VideoUnavailable":
            raise VideoUnavailableError(_friendly_error_message(exc)) from exc
        raise TranscriptError(_friendly_error_message(exc)) from exc

    if not transcript_text:
        logger.error("Transcript was empty for video_id=%s", video_id)
        raise TranscriptError("Transcript was downloaded but contained no text.")

    logger.info("Transcript downloaded for video_id=%s length=%s", video_id, len(transcript_text))
    return YouTubeTranscript(text=transcript_text, segments=segments)


def _fetch_transcript_items(video_id: str, languages: tuple[str, ...]):
    """Support both older and newer youtube-transcript-api interfaces."""
    if hasattr(YouTubeTranscriptApi, "get_transcript"):
        return YouTubeTranscriptApi.get_transcript(video_id, languages=list(languages))

    api = YouTubeTranscriptApi()
    return api.fetch(video_id, languages=list(languages))


def _format_transcript(transcript_items) -> str:
    """Convert transcript snippets from dicts or objects into plain text."""
    return "\n".join(segment.text for segment in _format_transcript_segments(transcript_items)).strip()


def _format_transcript_segments(transcript_items) -> list[TranscriptSegment]:
    """Convert transcript snippets from dicts or objects into timestamp segments."""
    segments: list[TranscriptSegment] = []
    for item in transcript_items:
        if isinstance(item, dict):
            text = item.get("text", "")
            start = item.get("start", 0)
            duration = item.get("duration", 0)
        else:
            text = getattr(item, "text", "")
            start = getattr(item, "start", 0)
            duration = getattr(item, "duration", 0)

        text = " ".join(text.replace("\n", " ").split())
        if text:
            try:
                start_time = float(start)
                duration_seconds = float(duration)
            except (TypeError, ValueError):
                start_time = 0.0
                duration_seconds = 0.0
            segments.append(
                TranscriptSegment(
                    text=text,
                    start_time=max(0.0, start_time),
                    end_time=max(0.0, start_time + max(0.0, duration_seconds)),
                    estimated=False,
                )
            )

    return segments


def _friendly_error_message(error: Exception) -> str:
    """Map transcript library exceptions into UI-safe messages."""
    error_name = error.__class__.__name__

    if error_name in {"TranscriptsDisabled", "NoTranscriptAvailable"}:
        return "Transcripts are disabled or unavailable for this video."
    if error_name == "NoTranscriptFound":
        return "No English transcript was found for this video."
    if error_name == "VideoUnavailable":
        return "This video is unavailable or private."
    if error_name == "TooManyRequests":
        return "YouTube is rate-limiting transcript requests. Please try again later."

    return "Unable to download a transcript for this video."
