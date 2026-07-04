"""Cost-safe model selection for UniMind."""

DEFAULT_CHAT_MODEL = "gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"

SAFE_CHAT_MODELS = {DEFAULT_CHAT_MODEL}
SAFE_EMBEDDING_MODELS = {DEFAULT_EMBEDDING_MODEL}

MODEL_ALIASES = {
    # Common typo from project notes. Keep runtime safe and functional.
    "text-embedding-10-small": DEFAULT_EMBEDDING_MODEL,
}


def sanitize_chat_model(model_name: str | None) -> tuple[str, str | None]:
    """Return a safe chat model and an optional warning."""
    raw_model = (model_name or DEFAULT_CHAT_MODEL).strip()

    if raw_model in SAFE_CHAT_MODELS:
        return raw_model, None

    return (
        DEFAULT_CHAT_MODEL,
        f"Unsupported or expensive chat model '{raw_model}' ignored; using {DEFAULT_CHAT_MODEL}.",
    )


def sanitize_embedding_model(model_name: str | None) -> tuple[str, str | None]:
    """Return a safe embedding model and an optional warning."""
    raw_model = (model_name or DEFAULT_EMBEDDING_MODEL).strip()
    normalized_model = MODEL_ALIASES.get(raw_model, raw_model)

    if normalized_model in SAFE_EMBEDDING_MODELS:
        warning = None
        if normalized_model != raw_model:
            warning = (
                f"Embedding model '{raw_model}' treated as a typo; "
                f"using {normalized_model}."
            )
        return normalized_model, warning

    return (
        DEFAULT_EMBEDDING_MODEL,
        f"Unsupported or expensive embedding model '{raw_model}' ignored; using {DEFAULT_EMBEDDING_MODEL}.",
    )
