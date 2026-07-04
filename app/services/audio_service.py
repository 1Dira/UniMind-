"""Optional audio download/upload and Whisper transcription fallback."""

from dataclasses import dataclass
import hashlib
import importlib.util
from pathlib import Path
import re
import shutil
import subprocess
import wave

from openai import OpenAI
from langsmith import traceable

from app.services.storage_service import (
    TranscriptSegment,
    load_cached_transcript,
    load_transcript_source,
    save_transcript,
)
from app.utils.config import AUDIO_DIR, Settings
from app.utils.logging_config import get_logger


WHISPER_TRANSCRIPT_SOURCE = "Whisper audio transcription"
UPLOADED_AUDIO_TRANSCRIPT_SOURCE = "Uploaded audio transcription"
OPENAI_TRANSCRIPTION_MODEL = "whisper-1"
SUPPORTED_WHISPER_MODES = {"local", "openai"}
SUPPORTED_AUDIO_UPLOAD_EXTENSIONS = {".m4a", ".mp3", ".wav", ".mp4"}

logger = get_logger(__name__)


def _trace_youtube_audio_inputs(inputs: dict) -> dict:
    return {"youtube_url_present": bool(inputs.get("youtube_url"))}


def _trace_upload_audio_inputs(inputs: dict) -> dict:
    file_bytes = inputs.get("file_bytes") or b""
    return {
        "file_name": inputs.get("file_name"),
        "file_size_bytes": len(file_bytes),
    }


def _trace_audio_outputs(output) -> dict:
    return {
        "video_id": getattr(output, "video_id", None),
        "transcript_chars": len(getattr(output, "transcript_text", "") or ""),
        "source": getattr(output, "source", None),
    }


class AudioFallbackError(Exception):
    """Raised when audio fallback cannot complete."""


class AudioTooLongError(AudioFallbackError):
    """Raised when a video is too long for configured transcription limits."""


class MissingAudioDependencyError(AudioFallbackError):
    """Raised when optional audio dependencies are not installed."""


class MissingFFmpegError(AudioFallbackError):
    """Raised when local transcription cannot find ffmpeg."""


@dataclass(frozen=True)
class AudioInfo:
    """Basic YouTube audio metadata."""

    video_id: str
    title: str
    duration_seconds: int

    @property
    def duration_minutes(self) -> float:
        return self.duration_seconds / 60


@dataclass(frozen=True)
class AudioTranscriptionResult:
    """Result of an audio fallback transcription."""

    video_id: str
    transcript_text: str
    transcript_path: Path
    source: str = WHISPER_TRANSCRIPT_SOURCE


def audio_fallback_dependencies() -> dict[str, bool]:
    """Return availability of optional audio tools."""
    return {
        "yt_dlp": importlib.util.find_spec("yt_dlp") is not None,
        "openai_whisper": importlib.util.find_spec("whisper") is not None,
        "faster_whisper": importlib.util.find_spec("faster_whisper") is not None,
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "ffprobe": shutil.which("ffprobe") is not None,
    }


def get_audio_info(youtube_url: str) -> AudioInfo:
    """Read YouTube metadata without downloading audio."""
    ytdlp = _import_ytdlp()

    try:
        with ytdlp.YoutubeDL(_ytdlp_base_options()) as downloader:
            info = downloader.extract_info(youtube_url, download=False)
    except Exception as exc:
        logger.exception("Failed to read YouTube audio metadata")
        raise AudioFallbackError("Could not read video metadata for audio transcription.") from exc

    duration = info.get("duration")
    video_id = info.get("id")
    if not video_id:
        raise AudioFallbackError("Could not identify the YouTube video for audio transcription.")
    if not duration:
        raise AudioFallbackError("Could not determine video duration. Audio transcription was not started.")

    return AudioInfo(
        video_id=video_id,
        title=info.get("title") or video_id,
        duration_seconds=int(duration),
    )


def validate_audio_duration(audio_info: AudioInfo, max_minutes: int) -> None:
    """Ensure audio duration is within the configured student-credit limit."""
    max_seconds = max_minutes * 60
    if audio_info.duration_seconds > max_seconds:
        raise AudioTooLongError(
            "Audio transcription is limited to "
            f"{max_minutes} minutes. This audio is about {audio_info.duration_minutes:.1f} minutes."
        )


@traceable(
    name="transcript_ingestion_audio_fallback",
    run_type="chain",
    tags=["unimind", "ingestion", "audio", "youtube"],
    process_inputs=_trace_youtube_audio_inputs,
    process_outputs=_trace_audio_outputs,
)
def transcribe_youtube_audio(
    youtube_url: str,
    settings: Settings,
) -> AudioTranscriptionResult:
    """Download YouTube audio, transcribe it, and save the transcript."""
    if not settings.enable_audio_fallback:
        raise AudioFallbackError("Audio fallback is disabled. Set ENABLE_AUDIO_FALLBACK=true in .env.")

    audio_info = get_audio_info(youtube_url)
    validate_audio_duration(audio_info, settings.max_audio_transcription_minutes)

    audio_path = download_audio(youtube_url, audio_info.video_id)
    try:
        transcript_text = transcribe_audio(audio_path, settings)
        if not transcript_text.strip():
            raise AudioFallbackError("Whisper returned an empty transcript.")

        transcript_path = save_transcript(
            audio_info.video_id,
            transcript_text.strip(),
            source=WHISPER_TRANSCRIPT_SOURCE,
            segments=estimate_transcript_segments(
                transcript_text.strip(),
                duration_seconds=audio_info.duration_seconds,
            ),
        )
        logger.info(
            "Audio transcription saved video_id=%s chars=%s mode=%s",
            audio_info.video_id,
            len(transcript_text),
            settings.whisper_mode,
        )
        return AudioTranscriptionResult(
            video_id=audio_info.video_id,
            transcript_text=transcript_text.strip(),
            transcript_path=transcript_path,
        )
    finally:
        _cleanup_audio_file(audio_path)


@traceable(
    name="transcript_ingestion_audio_upload",
    run_type="chain",
    tags=["unimind", "ingestion", "audio", "upload"],
    process_inputs=_trace_upload_audio_inputs,
    process_outputs=_trace_audio_outputs,
)
def transcribe_uploaded_audio(
    file_name: str,
    file_bytes: bytes,
    settings: Settings,
) -> AudioTranscriptionResult:
    """Transcribe an uploaded lecture audio file and save the transcript."""
    if not settings.enable_audio_fallback:
        raise AudioFallbackError("Audio transcription is disabled. Set ENABLE_AUDIO_FALLBACK=true in .env.")

    _validated_upload_suffix(file_name)
    if not file_bytes:
        raise AudioFallbackError("Uploaded audio file is empty.")

    audio_id = build_uploaded_audio_id(file_name, file_bytes)
    cached_transcript = load_cached_transcript(audio_id)
    if cached_transcript is not None:
        logger.info("Uploaded audio transcript loaded from cache audio_id=%s", audio_id)
        return AudioTranscriptionResult(
            video_id=audio_id,
            transcript_text=cached_transcript,
            transcript_path=save_transcript(
                audio_id,
                cached_transcript,
                source=load_transcript_source(audio_id) or UPLOADED_AUDIO_TRANSCRIPT_SOURCE,
            ),
            source=load_transcript_source(audio_id) or UPLOADED_AUDIO_TRANSCRIPT_SOURCE,
        )

    audio_path = save_uploaded_audio(file_name, file_bytes, audio_id=audio_id)
    try:
        duration_seconds = get_audio_file_duration_seconds(audio_path)
        validate_audio_duration(
            AudioInfo(
                video_id=audio_id,
                title=file_name,
                duration_seconds=duration_seconds,
            ),
            settings.max_audio_transcription_minutes,
        )
        transcript_text = transcribe_audio(audio_path, settings)
        if not transcript_text.strip():
            raise AudioFallbackError("Whisper returned an empty transcript.")

        transcript_path = save_transcript(
            audio_id,
            transcript_text.strip(),
            source=UPLOADED_AUDIO_TRANSCRIPT_SOURCE,
            segments=estimate_transcript_segments(
                transcript_text.strip(),
                duration_seconds=duration_seconds,
            ),
        )
        logger.info(
            "Uploaded audio transcription saved audio_id=%s chars=%s mode=%s",
            audio_id,
            len(transcript_text),
            settings.whisper_mode,
        )
        return AudioTranscriptionResult(
            video_id=audio_id,
            transcript_text=transcript_text.strip(),
            transcript_path=transcript_path,
            source=UPLOADED_AUDIO_TRANSCRIPT_SOURCE,
        )
    finally:
        _cleanup_audio_file(audio_path)


def build_uploaded_audio_id(file_name: str, file_bytes: bytes) -> str:
    """Return a stable 11-character transcript ID for an uploaded audio file."""
    digest = hashlib.sha256()
    digest.update(file_name.strip().lower().encode("utf-8"))
    digest.update(b"\0")
    digest.update(file_bytes)
    return f"aud{digest.hexdigest()[:8]}"


def estimate_transcript_segments(
    transcript_text: str,
    duration_seconds: int | float,
) -> list[TranscriptSegment]:
    """Create estimated timestamp segments for transcripts without native timings."""
    transcript_text = transcript_text.strip()
    duration_seconds = max(0.0, float(duration_seconds or 0))
    if not transcript_text or duration_seconds <= 0:
        return []

    parts = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+|\n+", transcript_text)
        if part.strip()
    ]
    if not parts:
        parts = [transcript_text]

    total_chars = sum(len(part) for part in parts)
    if total_chars <= 0:
        return []

    segments = []
    elapsed = 0.0
    for index, part in enumerate(parts):
        if index == len(parts) - 1:
            end_time = duration_seconds
        else:
            end_time = elapsed + (len(part) / total_chars) * duration_seconds
        segments.append(
            TranscriptSegment(
                text=part,
                start_time=elapsed,
                end_time=max(elapsed, end_time),
                estimated=True,
            )
        )
        elapsed = end_time

    return segments


def save_uploaded_audio(
    file_name: str,
    file_bytes: bytes,
    audio_id: str | None = None,
) -> Path:
    """Save an uploaded audio file temporarily in data/audio/."""
    suffix = _validated_upload_suffix(file_name)
    if not file_bytes:
        raise AudioFallbackError("Uploaded audio file is empty.")

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    audio_id = audio_id or build_uploaded_audio_id(file_name, file_bytes)
    audio_path = AUDIO_DIR / f"{audio_id}{suffix}"
    audio_path.write_bytes(file_bytes)
    return audio_path


def get_audio_file_duration_seconds(audio_path: Path) -> int:
    """Return local audio duration in seconds for upload guardrails."""
    if audio_path.suffix.lower() == ".wav":
        wav_duration = _read_wav_duration_seconds(audio_path)
        if wav_duration is not None:
            return wav_duration

    ffprobe_path = shutil.which("ffprobe")
    if ffprobe_path is None:
        raise MissingFFmpegError(
            "Could not determine uploaded audio duration because ffprobe was not found. "
            "Install ffmpeg or upload a WAV file with readable metadata."
        )

    command = [
        ffprobe_path,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            check=True,
            text=True,
            timeout=30,
        )
    except Exception as exc:
        logger.exception("Could not read uploaded audio duration path=%s", audio_path)
        raise AudioFallbackError("Could not determine uploaded audio duration.") from exc

    try:
        duration = float(completed.stdout.strip())
    except ValueError as exc:
        raise AudioFallbackError("Could not determine uploaded audio duration.") from exc

    if duration <= 0:
        raise AudioFallbackError("Could not determine uploaded audio duration.")
    return max(1, round(duration))


def download_audio(youtube_url: str, video_id: str) -> Path:
    """Download best available audio into data/audio/."""
    ytdlp = _import_ytdlp()
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    output_template = str(AUDIO_DIR / "%(id)s.%(ext)s")
    options = _ytdlp_base_options()
    options.update(
        {
            "format": "bestaudio/best",
            "outtmpl": output_template,
        }
    )

    try:
        with ytdlp.YoutubeDL(options) as downloader:
            downloader.extract_info(youtube_url, download=True)
    except Exception as exc:
        logger.exception("Audio download failed video_id=%s", video_id)
        raise AudioFallbackError("Audio download failed. The video may be unavailable or restricted.") from exc

    candidates = sorted(AUDIO_DIR.glob(f"{video_id}.*"), key=lambda path: path.stat().st_mtime, reverse=True)
    if not candidates:
        raise AudioFallbackError("Audio download finished but no audio file was found.")

    return candidates[0]


def transcribe_audio(audio_path: Path, settings: Settings) -> str:
    """Transcribe audio with local Whisper or optional OpenAI Whisper API."""
    if settings.whisper_mode == "openai":
        return transcribe_with_openai_whisper(audio_path)

    if settings.whisper_mode != "local":
        raise AudioFallbackError(f"Unsupported WHISPER_MODE '{settings.whisper_mode}'.")

    return transcribe_with_local_whisper(audio_path)


def transcribe_with_local_whisper(audio_path: Path) -> str:
    """Transcribe with local openai-whisper when installed."""
    if shutil.which("ffmpeg") is None:
        raise MissingFFmpegError("Local Whisper requires ffmpeg. Install ffmpeg or set WHISPER_MODE=openai.")

    if importlib.util.find_spec("whisper") is None:
        raise MissingAudioDependencyError(
            "Local Whisper is not installed. Install openai-whisper or set WHISPER_MODE=openai."
        )

    import whisper

    model = whisper.load_model("base")
    result = model.transcribe(str(audio_path), fp16=False)
    return str(result.get("text", "")).strip()


def transcribe_with_openai_whisper(audio_path: Path) -> str:
    """Transcribe using OpenAI's Whisper API. This may incur API cost."""
    client = OpenAI()
    try:
        with audio_path.open("rb") as audio_file:
            logger.info(
                "OpenAI Whisper transcription call starting file=%s model=%s",
                audio_path.name,
                OPENAI_TRANSCRIPTION_MODEL,
            )
            transcription = client.audio.transcriptions.create(
                file=audio_file,
                model=OPENAI_TRANSCRIPTION_MODEL,
            )
    except Exception as exc:
        logger.exception("OpenAI Whisper transcription failed")
        raise AudioFallbackError("OpenAI Whisper transcription failed. Check your API key, quota, and file size.") from exc

    if isinstance(transcription, str):
        return transcription.strip()

    return str(getattr(transcription, "text", "")).strip()


def _import_ytdlp():
    if importlib.util.find_spec("yt_dlp") is None:
        raise MissingAudioDependencyError("yt-dlp is not installed. Install requirements to use audio fallback.")

    import yt_dlp

    return yt_dlp


def _ytdlp_base_options() -> dict:
    return {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }


def _cleanup_audio_file(audio_path: Path) -> None:
    try:
        audio_path.unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not remove temporary audio file path=%s", audio_path)


def _validated_upload_suffix(file_name: str) -> str:
    suffix = Path(file_name or "").suffix.lower()
    if suffix not in SUPPORTED_AUDIO_UPLOAD_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_AUDIO_UPLOAD_EXTENSIONS))
        raise AudioFallbackError(f"Unsupported audio format. Upload one of: {supported}.")
    return suffix


def _read_wav_duration_seconds(audio_path: Path) -> int | None:
    try:
        with wave.open(str(audio_path), "rb") as wav_file:
            frame_count = wav_file.getnframes()
            frame_rate = wav_file.getframerate()
            if frame_rate <= 0:
                return None
            return max(1, round(frame_count / frame_rate))
    except (wave.Error, OSError):
        return None
