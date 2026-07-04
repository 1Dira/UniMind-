"""Flashcard parsing, validation, grounding, and export helpers."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
import re

from app.services.rag_service import RetrievedSource, format_timestamp_range


CARD_START_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:(?:flashcard|card|karte)\s*\d+|\d+[\).]\s*(?:front|question|frage|vorderseite))",
    re.IGNORECASE,
)
FIELD_RE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\d+[\).]\s*)?(?:\*\*)?"
    r"(front|question|q|frage|vorderseite|back|answer|a|antwort|rueckseite|rückseite|"
    r"source|quelle|source chunk|source preview|preview|quellenauszug)"
    r"(?:\*\*)?\s*[:\-]\s*(.+?)\s*$",
    re.IGNORECASE,
)
CHUNK_RE = re.compile(r"(?:chunk|source chunk|quelle)\s*#?\s*(\d+)", re.IGNORECASE)
WORD_RE = re.compile(r"[A-Za-zÄÖÜäöüß0-9]{4,}")

FRONT_KEYS = {"front", "question", "q", "frage", "vorderseite"}
BACK_KEYS = {"back", "answer", "a", "antwort", "rueckseite", "rückseite"}
SOURCE_KEYS = {"source", "quelle", "source chunk"}
PREVIEW_KEYS = {"source preview", "preview", "quellenauszug"}
STOPWORDS = {
    "about",
    "also",
    "answer",
    "beim",
    "dass",
    "does",
    "eine",
    "einem",
    "einen",
    "einer",
    "from",
    "have",
    "lecture",
    "sein",
    "that",
    "this",
    "what",
    "when",
    "where",
    "which",
    "with",
    "wird",
}


@dataclass(frozen=True)
class Flashcard:
    """Validated flashcard with source grounding."""

    front: str
    back: str
    source_chunk_number: int | None = None
    source_timestamp: str = "unavailable"
    source_preview: str = ""
    supported_by_source: bool = False


@dataclass(frozen=True)
class FlashcardValidationResult:
    """Flashcard validation output and quality counters."""

    cards: tuple[Flashcard, ...]
    parsed_count: int
    empty_removed: int
    duplicates_removed: int
    unsupported_removed: int
    warnings: tuple[str, ...] = ()


def validate_flashcards(
    flashcard_markdown: str,
    sources: Iterable[RetrievedSource] | None = None,
    minimum_valid_cards: int = 8,
    maximum_cards: int = 10,
) -> FlashcardValidationResult:
    """Parse, deduplicate, source-ground, and validate generated flashcards."""
    source_items = list(sources or [])
    parsed_cards = _parse_flashcard_blocks(flashcard_markdown)
    empty_removed = 0
    duplicates_removed = 0
    unsupported_removed = 0
    seen = set()
    valid_cards: list[Flashcard] = []

    for raw_card in parsed_cards:
        front = _clean_text(raw_card.get("front", ""))
        back = _clean_text(raw_card.get("back", ""))
        if not front or not back:
            empty_removed += 1
            continue

        fingerprint = _card_fingerprint(front, back)
        if fingerprint in seen:
            duplicates_removed += 1
            continue
        seen.add(fingerprint)

        grounded_card = _ground_flashcard(front, back, raw_card, source_items)
        valid_cards.append(grounded_card)

    if source_items:
        supported_cards = [card for card in valid_cards if card.supported_by_source]
        unsupported_removed = len(valid_cards) - len(supported_cards)
        if len(supported_cards) >= minimum_valid_cards:
            final_cards = supported_cards
        else:
            final_cards = valid_cards
            unsupported_removed = 0
    else:
        final_cards = valid_cards

    warnings = []
    if len(final_cards) < minimum_valid_cards:
        warnings.append(
            f"Only {len(final_cards)} valid flashcards were available after quality checks; "
            f"{minimum_valid_cards} is the target minimum."
        )

    return FlashcardValidationResult(
        cards=tuple(final_cards[:maximum_cards]),
        parsed_count=len(parsed_cards),
        empty_removed=empty_removed,
        duplicates_removed=duplicates_removed,
        unsupported_removed=unsupported_removed,
        warnings=tuple(warnings),
    )


def build_flashcard_export_markdown(
    *,
    cards: Iterable[Flashcard],
    video_id: str,
    transcript_source: str,
    language: str,
) -> str:
    """Return Markdown export for validated flashcards with source metadata."""
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "# Flashcards",
        "",
        f"- Video ID: `{video_id}`",
        f"- Transcript source: {transcript_source}",
        f"- Language: {language}",
        f"- Exported: {created_at}",
        "",
    ]

    for index, card in enumerate(cards, start=1):
        lines.extend(
            [
                f"## Flashcard {index}",
                "",
                f"**Front:** {card.front}",
                "",
                f"**Back:** {card.back}",
                "",
                f"**Source chunk:** {card.source_chunk_number or 'unavailable'}",
                f"**Timestamp:** {card.source_timestamp}",
                f"**Source preview:** {card.source_preview or 'unavailable'}",
                "",
            ]
        )

    return "\n".join(lines).strip() + "\n"


def _parse_flashcard_blocks(markdown_text: str) -> list[dict[str, str]]:
    blocks = _split_flashcard_blocks(markdown_text)
    parsed = [_parse_flashcard_block(block) for block in blocks]
    return [card for card in parsed if card]


def _split_flashcard_blocks(markdown_text: str) -> list[list[str]]:
    blocks: list[list[str]] = []
    current: list[str] = []

    for raw_line in markdown_text.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            if current:
                current.append(line)
            continue

        if CARD_START_RE.match(line) and current:
            blocks.append(current)
            current = [line]
        else:
            current.append(line)

    if current:
        blocks.append(current)

    front_blocks: list[list[str]] = []
    for block in blocks:
        split_block: list[str] = []
        for line in block:
            key = _field_key(line)
            if key in FRONT_KEYS and _has_front_or_back_field(split_block):
                front_blocks.append(split_block)
                split_block = [line]
            else:
                split_block.append(line)
        if split_block:
            front_blocks.append(split_block)
    return front_blocks


def _parse_flashcard_block(lines: list[str]) -> dict[str, str]:
    card = {"front": "", "back": "", "source": "", "source_preview": ""}
    active_field: str | None = None

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        match = FIELD_RE.match(stripped)
        if match:
            key = match.group(1).strip().lower()
            value = _clean_text(match.group(2))
            if key in FRONT_KEYS:
                card["front"] = value
                active_field = "front"
            elif key in BACK_KEYS:
                card["back"] = value
                active_field = "back"
            elif key in SOURCE_KEYS:
                card["source"] = value
                active_field = "source"
            elif key in PREVIEW_KEYS:
                card["source_preview"] = value
                active_field = "source_preview"
            continue

        if active_field in {"front", "back", "source_preview"}:
            card[active_field] = f"{card[active_field]} {_clean_text(stripped)}".strip()

    return card


def _field_key(line: str) -> str | None:
    match = FIELD_RE.match(line.strip())
    return match.group(1).strip().lower() if match else None


def _has_front_or_back_field(lines: list[str]) -> bool:
    return any((_field_key(line) in FRONT_KEYS.union(BACK_KEYS)) for line in lines)


def _ground_flashcard(
    front: str,
    back: str,
    raw_card: dict[str, str],
    sources: list[RetrievedSource],
) -> Flashcard:
    explicit_chunk_number = _extract_chunk_number(raw_card.get("source", ""))
    selected_source = _source_by_chunk(sources, explicit_chunk_number)
    if selected_source is None:
        selected_source, score = _best_matching_source(front, back, sources)
    else:
        score = _source_support_score(front, back, selected_source)

    if selected_source is None:
        return Flashcard(
            front=front,
            back=back,
            source_chunk_number=explicit_chunk_number,
            source_preview=_clean_text(raw_card.get("source_preview", "")),
            supported_by_source=False,
        )

    preview = _clean_text(raw_card.get("source_preview", "")) or selected_source.preview
    timestamp = format_timestamp_range(selected_source.start_time, selected_source.end_time)
    return Flashcard(
        front=front,
        back=back,
        source_chunk_number=selected_source.chunk_number,
        source_timestamp=timestamp,
        source_preview=preview,
        supported_by_source=score > 0,
    )


def _extract_chunk_number(source_text: str) -> int | None:
    match = CHUNK_RE.search(source_text or "")
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _source_by_chunk(sources: list[RetrievedSource], chunk_number: int | None) -> RetrievedSource | None:
    if chunk_number is None:
        return None
    for source in sources:
        if source.chunk_number == chunk_number:
            return source
    return None


def _best_matching_source(
    front: str,
    back: str,
    sources: list[RetrievedSource],
) -> tuple[RetrievedSource | None, int]:
    if not sources:
        return None, 0

    card_words = _content_words(f"{front} {back}")
    best_source = sources[0]
    best_score = -1
    for source in sources:
        source_words = _content_words(source.preview)
        score = len(card_words.intersection(source_words))
        if score > best_score:
            best_source = source
            best_score = score
    return best_source, max(0, best_score)


def _source_support_score(front: str, back: str, source: RetrievedSource) -> int:
    card_words = _content_words(f"{front} {back}")
    source_words = _content_words(source.preview)
    return len(card_words.intersection(source_words))


def _content_words(text: str) -> set[str]:
    words = {word.lower() for word in WORD_RE.findall(text or "")}
    return {word for word in words if word not in STOPWORDS}


def _card_fingerprint(front: str, back: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", " ", f"{front} {back}".lower()).strip()
    return " ".join(normalized.split())


def _clean_text(text: str) -> str:
    text = str(text or "").replace("**", "").replace("__", "").replace("`", "")
    text = re.sub(r"^\s*#{1,6}\s*", "", text)
    return " ".join(text.strip().split())
