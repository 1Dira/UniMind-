"""Application configuration loaded from environment variables."""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import dotenv_values

from app.utils.model_policy import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    sanitize_chat_model,
    sanitize_embedding_model,
)


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
CHROMA_DIR = DATA_DIR / "chroma"
AUDIO_DIR = DATA_DIR / "audio"
LOGS_DIR = BASE_DIR / "logs"
ENV_FILE = BASE_DIR / ".env"

RUNTIME_ENV_KEYS = {
    "OPENAI_API_KEY",
    "LANGCHAIN_API_KEY",
    "LANGSMITH_API_KEY",
    "LANGCHAIN_TRACING_V2",
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_PROJECT",
    "LANGSMITH_PROJECT",
    "OPENAI_CHAT_MODEL",
    "OPENAI_EMBEDDING_MODEL",
    "ENABLE_AUDIO_FALLBACK",
    "MAX_AUDIO_TRANSCRIPTION_MINUTES",
    "WHISPER_MODE",
}


def load_environment() -> bool:
    """Load runtime configuration from the project .env file only.

    .env.example is intentionally never read here. For known UniMind runtime
    variables, values absent from .env are removed from the current process so
    stale shell values cannot silently override project configuration.
    """
    if not ENV_FILE.exists():
        for key in RUNTIME_ENV_KEYS:
            os.environ.pop(key, None)
        return False

    env_values = dotenv_values(ENV_FILE)
    for key in RUNTIME_ENV_KEYS:
        value = env_values.get(key)
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value)

    _sync_langsmith_environment()
    return True


@dataclass(frozen=True)
class Settings:
    """Runtime settings used across the app.

    Model names are centralized and sanitized to keep student-credit usage low.
    """

    openai_chat_model: str = DEFAULT_CHAT_MODEL
    openai_embedding_model: str = DEFAULT_EMBEDDING_MODEL
    langchain_project: str = "UniMind"
    langchain_tracing_v2: str = "true"
    openai_key_loaded: bool = False
    langsmith_key_loaded: bool = False
    langsmith_enabled: bool = False
    env_file_loaded: bool = False
    enable_audio_fallback: bool = False
    max_audio_transcription_minutes: int = 20
    whisper_mode: str = "local"
    model_warnings: tuple[str, ...] = ()


def get_settings() -> Settings:
    """Return settings from environment variables with low-cost defaults."""
    env_file_loaded = load_environment()
    chat_model, chat_warning = sanitize_chat_model(
        os.getenv("OPENAI_CHAT_MODEL", DEFAULT_CHAT_MODEL)
    )
    embedding_model, embedding_warning = sanitize_embedding_model(
        os.getenv("OPENAI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    )
    enable_audio_fallback = _parse_bool(os.getenv("ENABLE_AUDIO_FALLBACK"), default=False)
    max_audio_minutes = _parse_positive_int(
        os.getenv("MAX_AUDIO_TRANSCRIPTION_MINUTES"),
        default=20,
    )
    whisper_mode, whisper_warning = _sanitize_whisper_mode(os.getenv("WHISPER_MODE", "local"))
    warnings = tuple(
        warning
        for warning in (chat_warning, embedding_warning, whisper_warning)
        if warning is not None
    )

    return Settings(
        openai_chat_model=chat_model,
        openai_embedding_model=embedding_model,
        langchain_project=os.getenv("LANGCHAIN_PROJECT", "UniMind"),
        langchain_tracing_v2=os.getenv("LANGCHAIN_TRACING_V2", "true"),
        openai_key_loaded=bool(os.getenv("OPENAI_API_KEY")),
        langsmith_key_loaded=bool(
            os.getenv("LANGCHAIN_API_KEY") or os.getenv("LANGSMITH_API_KEY")
        ),
        langsmith_enabled=_parse_bool(
            os.getenv("LANGCHAIN_TRACING_V2") or os.getenv("LANGSMITH_TRACING_V2"),
            default=False,
        )
        and bool(os.getenv("LANGCHAIN_API_KEY") or os.getenv("LANGSMITH_API_KEY")),
        env_file_loaded=env_file_loaded,
        enable_audio_fallback=enable_audio_fallback,
        max_audio_transcription_minutes=max_audio_minutes,
        whisper_mode=whisper_mode,
        model_warnings=warnings,
    )


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_positive_int(value: str | None, default: int) -> int:
    if value is None:
        return default
    try:
        parsed_value = int(value)
    except ValueError:
        return default
    return parsed_value if parsed_value > 0 else default


def _sanitize_whisper_mode(value: str | None) -> tuple[str, str | None]:
    whisper_mode = (value or "local").strip().lower()
    if whisper_mode in {"local", "openai"}:
        return whisper_mode, None

    return (
        "local",
        f"Unsupported WHISPER_MODE '{value}' ignored; using local.",
    )


def _sync_langsmith_environment() -> None:
    """Mirror existing LANGCHAIN_* config to LANGSMITH_* for tracing clients."""
    langchain_api_key = os.getenv("LANGCHAIN_API_KEY")
    langsmith_api_key = os.getenv("LANGSMITH_API_KEY")
    if langchain_api_key and not langsmith_api_key:
        os.environ["LANGSMITH_API_KEY"] = langchain_api_key

    tracing_value = os.getenv("LANGCHAIN_TRACING_V2") or os.getenv("LANGSMITH_TRACING_V2")
    if tracing_value is not None:
        os.environ["LANGSMITH_TRACING_V2"] = tracing_value
        os.environ["LANGSMITH_TRACING"] = tracing_value

    project_name = os.getenv("LANGCHAIN_PROJECT") or os.getenv("LANGSMITH_PROJECT")
    if project_name:
        os.environ["LANGSMITH_PROJECT"] = project_name
