"""LangChain tool wrappers for UniMind lecture workflows."""

from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.tools import StructuredTool

from app.services.rag_service import QAResult, answer_question
from app.utils.config import Settings


DEFAULT_SUMMARY_QUESTION = "Summarize the lecture and list the key topics."
DEFAULT_QUIZ_INSTRUCTION = (
    "Create exactly 5 multiple-choice quiz questions from the lecture context. "
    "Each question must have 4 options labeled A, B, C, and D, one correct answer, "
    "and a short explanation. Use copy-friendly Markdown."
)
DEFAULT_FLASHCARD_INSTRUCTION = (
    "Create exactly 10 flashcards from the retrieved lecture context only. "
    "Make them high-quality and useful for studying. "
    "Focus on important concepts, definitions, mechanisms, comparisons, and exam-relevant facts. "
    "Avoid vague cards, duplicate cards, and yes/no questions where possible. "
    "Each card must test one idea only. The front/question must be short and specific. "
    "The back/answer must be concise but complete and include important terminology from the lecture. "
    "Prefer question styles such as 'What is...?', 'Why does...?', 'How does...?', "
    "'Compare...', and 'Give an example of...'. "
    "Each card must be useful without seeing the full transcript. "
    "For every card, include this exact copy-friendly Markdown structure:\n"
    "### Flashcard N\n"
    "Front: <short, specific question>\n"
    "Back: <concise but complete answer>\n"
    "Source: chunk <chunk number>, timestamp <timestamp if available>\n"
    "Source preview: <short excerpt from the retrieved chunk supporting the answer>"
)
DEFAULT_STUDY_GUIDE_INSTRUCTION = (
    "Create a study guide from the lecture context with these sections: main topic, "
    "key concepts, important definitions, exam preparation notes, and 5 possible exam questions. "
    "Use copy-friendly Markdown."
)

Answerer = Callable[..., QAResult]


@dataclass(frozen=True)
class LectureToolContext:
    """Shared context injected into lecture tools."""

    video_id: str
    language: str
    settings: Settings | None = None
    chat_history: str | None = None
    retrieval_query: str | None = None


@dataclass(frozen=True)
class LectureTools:
    """Container for UniMind LangChain tools."""

    qa: StructuredTool
    summary: StructuredTool
    quiz: StructuredTool
    flashcards: StructuredTool
    study_guide: StructuredTool


def create_lecture_qa_tool(
    context: LectureToolContext,
    answerer: Answerer = answer_question,
) -> StructuredTool:
    """Create the lecture question-answering tool."""

    def lecture_qa(question: str) -> QAResult:
        """Answer a user question about the processed lecture transcript."""
        return answerer(
            video_id=context.video_id,
            question=question,
            language=context.language,
            settings=context.settings,
            chat_history=context.chat_history,
            retrieval_query=context.retrieval_query,
        )

    return StructuredTool.from_function(
        func=lecture_qa,
        name="lecture_qa",
        description=(
            "Answer specific or follow-up questions about the processed lecture "
            "using retrieved transcript chunks."
        ),
    )


def create_lecture_summary_tool(
    context: LectureToolContext,
    answerer: Answerer = answer_question,
) -> StructuredTool:
    """Create the lecture summary tool."""

    def lecture_summary(instruction: str = DEFAULT_SUMMARY_QUESTION) -> QAResult:
        """Summarize the processed lecture transcript and identify key topics."""
        summary_instruction = instruction.strip() or DEFAULT_SUMMARY_QUESTION
        return answerer(
            video_id=context.video_id,
            question=summary_instruction,
            language=context.language,
            settings=context.settings,
            chat_history=context.chat_history,
            retrieval_query=context.retrieval_query,
        )

    return StructuredTool.from_function(
        func=lecture_summary,
        name="lecture_summary",
        description="Create a concise lecture summary and list the key topics.",
    )


def create_quiz_tool(
    context: LectureToolContext,
    answerer: Answerer = answer_question,
) -> StructuredTool:
    """Create the lecture quiz generation tool."""

    def lecture_quiz(focus: str = "") -> QAResult:
        """Generate a multiple-choice quiz from retrieved lecture chunks."""
        return answerer(
            video_id=context.video_id,
            question=_combine_instruction(DEFAULT_QUIZ_INSTRUCTION, focus),
            language=context.language,
            settings=context.settings,
            chat_history=context.chat_history,
            retrieval_query=context.retrieval_query,
        )

    return StructuredTool.from_function(
        func=lecture_quiz,
        name="lecture_quiz",
        description=(
            "Generate 5 multiple-choice lecture quiz questions with 4 options, "
            "correct answers, and explanations."
        ),
    )


def create_flashcard_tool(
    context: LectureToolContext,
    answerer: Answerer = answer_question,
) -> StructuredTool:
    """Create the lecture flashcard generation tool."""

    def lecture_flashcards(focus: str = "") -> QAResult:
        """Generate flashcards from retrieved lecture chunks."""
        return answerer(
            video_id=context.video_id,
            question=_combine_instruction(DEFAULT_FLASHCARD_INSTRUCTION, focus),
            language=context.language,
            settings=context.settings,
            chat_history=context.chat_history,
            retrieval_query=context.retrieval_query,
        )

    return StructuredTool.from_function(
        func=lecture_flashcards,
        name="lecture_flashcards",
        description="Generate 10 question/answer flashcards from lecture content.",
    )


def create_study_guide_tool(
    context: LectureToolContext,
    answerer: Answerer = answer_question,
) -> StructuredTool:
    """Create the lecture study guide generation tool."""

    def lecture_study_guide(focus: str = "") -> QAResult:
        """Generate a structured study guide from retrieved lecture chunks."""
        return answerer(
            video_id=context.video_id,
            question=_combine_instruction(DEFAULT_STUDY_GUIDE_INSTRUCTION, focus),
            language=context.language,
            settings=context.settings,
            chat_history=context.chat_history,
            retrieval_query=context.retrieval_query,
        )

    return StructuredTool.from_function(
        func=lecture_study_guide,
        name="lecture_study_guide",
        description=(
            "Generate a study guide with main topic, concepts, definitions, "
            "exam preparation notes, and possible exam questions."
        ),
    )


def create_lecture_tools(
    context: LectureToolContext,
    answerer: Answerer = answer_question,
) -> LectureTools:
    """Create all current UniMind lecture tools."""
    return LectureTools(
        qa=create_lecture_qa_tool(context, answerer=answerer),
        summary=create_lecture_summary_tool(context, answerer=answerer),
        quiz=create_quiz_tool(context, answerer=answerer),
        flashcards=create_flashcard_tool(context, answerer=answerer),
        study_guide=create_study_guide_tool(context, answerer=answerer),
    )


def _combine_instruction(base_instruction: str, focus: str = "") -> str:
    focus = focus.strip()
    if not focus:
        return base_instruction
    return f"{base_instruction}\n\nFocus request: {focus}"
