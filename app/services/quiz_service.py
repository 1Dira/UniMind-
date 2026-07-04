"""Parsing and scoring helpers for generated multiple-choice quizzes."""

from dataclasses import dataclass
import hashlib
import re


OPTION_RE = re.compile(r"^\s*(?:[-*]\s*)?(?:\*\*)?([A-D])(?:\*\*)?\s*[\).:-]\s*(.+?)\s*$", re.IGNORECASE)
QUESTION_START_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:(?:question|frage)\s*)?\d+\s*[\).:-]",
    re.IGNORECASE,
)
QUESTION_WORD_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:question|frage)\s+\d+",
    re.IGNORECASE,
)
CORRECT_RE = re.compile(
    r"(?:correct\s+answer|answer|richtige\s+antwort|korrekte\s+antwort|loesung|lösung)"
    r"\s*[:\-]?\s*(?:\*\*)?\s*([A-D])\b",
    re.IGNORECASE,
)
EXPLANATION_RE = re.compile(
    r"(?:explanation|erklaerung|erklärung|begruendung|begründung)\s*[:\-]?\s*(.*)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class QuizOption:
    """One multiple-choice answer option."""

    label: str
    text: str


@dataclass(frozen=True)
class QuizQuestion:
    """Parsed multiple-choice quiz question."""

    number: int
    prompt: str
    options: tuple[QuizOption, ...]
    correct_label: str
    explanation: str


@dataclass(frozen=True)
class QuizScoreItem:
    """Scored answer for one quiz question."""

    question_number: int
    prompt: str
    user_label: str | None
    user_text: str
    correct_label: str
    correct_text: str
    explanation: str
    is_correct: bool


@dataclass(frozen=True)
class QuizScoreResult:
    """Total score and per-question feedback."""

    correct_count: int
    total_questions: int
    items: tuple[QuizScoreItem, ...]


def quiz_source_id(quiz_markdown: str) -> str:
    """Return a stable short ID for a generated quiz."""
    return hashlib.sha256(quiz_markdown.encode("utf-8")).hexdigest()[:16]


def parse_generated_quiz(quiz_markdown: str) -> list[QuizQuestion]:
    """Parse UniMind's generated Markdown quiz into interactive questions."""
    blocks = _split_question_blocks(quiz_markdown)
    questions = []
    for fallback_number, block in enumerate(blocks, start=1):
        question = _parse_question_block(block, fallback_number)
        if question is not None:
            questions.append(question)
    return questions


def score_quiz(
    questions: list[QuizQuestion] | tuple[QuizQuestion, ...],
    user_answers: dict[int | str, str | None],
) -> QuizScoreResult:
    """Score user-selected quiz answers."""
    items = []
    correct_count = 0
    for question in questions:
        user_label = _answer_for_question(user_answers, question.number)
        option_texts = {option.label: option.text for option in question.options}
        is_correct = user_label == question.correct_label
        if is_correct:
            correct_count += 1

        items.append(
            QuizScoreItem(
                question_number=question.number,
                prompt=question.prompt,
                user_label=user_label,
                user_text=option_texts.get(user_label or "", "No answer selected"),
                correct_label=question.correct_label,
                correct_text=option_texts.get(question.correct_label, ""),
                explanation=question.explanation,
                is_correct=is_correct,
            )
        )

    return QuizScoreResult(
        correct_count=correct_count,
        total_questions=len(questions),
        items=tuple(items),
    )


def _split_question_blocks(quiz_markdown: str) -> list[list[str]]:
    blocks: list[list[str]] = []
    current: list[str] = []
    for raw_line in quiz_markdown.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            if current:
                current.append(line)
            continue

        if _is_question_start(line):
            if current:
                blocks.append(current)
            current = [line]
        elif current:
            current.append(line)

    if current:
        blocks.append(current)
    return blocks


def _parse_question_block(lines: list[str], fallback_number: int) -> QuizQuestion | None:
    prompt_lines: list[str] = []
    options: list[QuizOption] = []
    correct_label: str | None = None
    explanation_lines: list[str] = []
    collecting_explanation = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        option_match = OPTION_RE.match(stripped)
        if option_match:
            collecting_explanation = False
            options.append(
                QuizOption(
                    label=option_match.group(1).upper(),
                    text=_clean_inline_text(option_match.group(2)),
                )
            )
            continue

        correct_match = CORRECT_RE.search(stripped)
        if correct_match:
            collecting_explanation = False
            correct_label = correct_match.group(1).upper()
            continue

        explanation_match = EXPLANATION_RE.search(stripped)
        if explanation_match:
            collecting_explanation = True
            explanation_text = _clean_inline_text(explanation_match.group(1))
            if explanation_text:
                explanation_lines.append(explanation_text)
            continue

        if collecting_explanation:
            explanation_lines.append(_clean_inline_text(stripped))
        elif not options:
            prompt_lines.append(stripped)

    question_number = _extract_question_number(prompt_lines[0]) if prompt_lines else fallback_number
    prompt = _clean_question_prompt(" ".join(prompt_lines))
    option_labels = {option.label for option in options}
    if not prompt or len(options) < 2 or correct_label not in option_labels:
        return None

    return QuizQuestion(
        number=question_number or fallback_number,
        prompt=prompt,
        options=tuple(options),
        correct_label=correct_label or "",
        explanation=" ".join(explanation_lines).strip() or "No explanation provided.",
    )


def _is_question_start(line: str) -> bool:
    return bool(QUESTION_START_RE.match(line) or QUESTION_WORD_RE.match(line))


def _extract_question_number(line: str) -> int | None:
    match = re.search(r"\d+", line)
    if not match:
        return None
    try:
        return int(match.group(0))
    except ValueError:
        return None


def _clean_question_prompt(text: str) -> str:
    text = _clean_inline_text(text)
    text = re.sub(r"^(?:question|frage)?\s*\d+\s*[\).:-]\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^(?:question|frage)\s*[:\-]\s*", "", text, flags=re.IGNORECASE)
    return text.strip()


def _clean_inline_text(text: str) -> str:
    text = re.sub(r"^\s*#{1,6}\s*", "", text or "")
    text = text.replace("**", "").replace("__", "").replace("`", "")
    return " ".join(text.strip().split())


def _answer_for_question(user_answers: dict[int | str, str | None], question_number: int) -> str | None:
    raw_answer = (
        user_answers.get(question_number)
        or user_answers.get(str(question_number))
        or user_answers.get(f"question_{question_number}")
    )
    if raw_answer is None:
        return None
    match = re.search(r"\b([A-D])\b", str(raw_answer).upper())
    return match.group(1) if match else None
