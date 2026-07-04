"""Simple agent layer that routes lecture requests to LangChain tools."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.tools import StructuredTool
from langsmith import traceable

from app.services.memory_service import (
    build_memory_aware_query,
    format_chat_history_for_prompt,
)
from app.services.rag_service import (
    QAResult,
    RAGError,
    RetrievedSource,
    answer_question,
    is_summary_question,
)
from app.tools.lecture_tools import (
    DEFAULT_FLASHCARD_INSTRUCTION,
    DEFAULT_QUIZ_INSTRUCTION,
    DEFAULT_SUMMARY_QUESTION,
    DEFAULT_STUDY_GUIDE_INSTRUCTION,
    LectureToolContext,
    create_flashcard_tool,
    create_lecture_qa_tool,
    create_lecture_summary_tool,
    create_quiz_tool,
    create_study_guide_tool,
)
from app.utils.config import Settings, get_settings
from app.utils.logging_config import get_logger


logger = get_logger(__name__)


def _trace_agent_inputs(inputs: dict) -> dict:
    return {
        "video_id": inputs.get("video_id"),
        "user_input": inputs.get("user_input"),
        "language": inputs.get("language"),
        "chat_turns": len(inputs.get("chat_history") or []),
    }


def _trace_agent_outputs(output) -> dict:
    return {
        "answer_chars": len(getattr(output, "answer", "") or ""),
        "sources": len(getattr(output, "sources", []) or []),
        "tool_name": getattr(output, "tool_name", None),
        "used_fallback": getattr(output, "used_fallback", None),
    }


def _trace_study_inputs(inputs: dict) -> dict:
    return {
        "video_id": inputs.get("video_id"),
        "tool_name": inputs.get("tool_name"),
        "language": inputs.get("language"),
        "focus_present": bool(inputs.get("focus")),
        "chat_turns": len(inputs.get("chat_history") or []),
    }


def _trace_tool_invoke_inputs(inputs: dict) -> dict:
    return {"focus_present": bool(inputs.get("focus"))}


def _trace_qa_outputs(output) -> dict:
    return {
        "answer_chars": len(getattr(output, "answer", "") or ""),
        "sources": len(getattr(output, "sources", []) or []),
    }


@dataclass(frozen=True)
class LectureAgentResult:
    """Result returned by the UniMind lecture agent."""

    answer: str
    sources: list[RetrievedSource]
    tool_name: str
    used_fallback: bool = False


@traceable(
    name="agent_routing",
    run_type="chain",
    tags=["unimind", "agent"],
    process_inputs=_trace_agent_inputs,
    process_outputs=_trace_agent_outputs,
)
def answer_with_lecture_agent(
    video_id: str,
    user_input: str,
    language: str,
    settings: Settings | None = None,
    chat_history: Sequence[dict[str, Any]] | None = None,
    qa_tool: StructuredTool | None = None,
    summary_tool: StructuredTool | None = None,
    fallback_answerer=answer_question,
) -> LectureAgentResult:
    """Route a lecture request through simple LangChain tools with RAG fallback."""
    settings = settings or get_settings()
    chat_history = list(chat_history or [])
    question = user_input.strip()
    if not question:
        raise RAGError("Please enter a question about the lecture.")

    formatted_history = format_chat_history_for_prompt(chat_history)
    retrieval_query = build_memory_aware_query(question, chat_history)
    logger.info(
        "QA memory source: chat_history only; Study outputs excluded from QA memory video_id=%s",
        video_id,
    )
    context = LectureToolContext(
        video_id=video_id,
        language=language,
        settings=settings,
        chat_history=formatted_history,
        retrieval_query=retrieval_query,
    )

    use_summary_tool = is_summary_question(question)
    selected_tool = _select_tool(
        use_summary_tool=use_summary_tool,
        context=context,
        qa_tool=qa_tool,
        summary_tool=summary_tool,
    )
    tool_input = (
        {"instruction": question or DEFAULT_SUMMARY_QUESTION}
        if use_summary_tool
        else {"question": question}
    )

    try:
        tool_result = selected_tool.invoke(tool_input)
        qa_result = _coerce_tool_result(tool_result)
        logger.info(
            "Lecture agent answered video_id=%s tool=%s sources=%s",
            video_id,
            selected_tool.name,
            len(qa_result.sources),
        )
        return LectureAgentResult(
            answer=qa_result.answer,
            sources=qa_result.sources,
            tool_name=selected_tool.name,
            used_fallback=False,
        )
    except Exception as exc:
        logger.exception(
            "Lecture agent tool failed video_id=%s tool=%s",
            video_id,
            selected_tool.name,
        )
        return _fallback_to_direct_rag(
            video_id=video_id,
            question=question,
            language=language,
            settings=settings,
            chat_history=formatted_history,
            retrieval_query=retrieval_query,
            fallback_answerer=fallback_answerer,
            original_error=exc,
        )


@traceable(
    name="study_tool_routing",
    run_type="chain",
    tags=["unimind", "agent", "study-tools"],
    process_inputs=_trace_study_inputs,
    process_outputs=_trace_agent_outputs,
)
def generate_study_material_with_agent(
    video_id: str,
    tool_name: str,
    language: str,
    settings: Settings | None = None,
    chat_history: Sequence[dict[str, Any]] | None = None,
    focus: str = "",
    quiz_tool: StructuredTool | None = None,
    flashcard_tool: StructuredTool | None = None,
    study_guide_tool: StructuredTool | None = None,
    fallback_answerer=answer_question,
) -> LectureAgentResult:
    """Generate quiz, flashcards, or a study guide through lecture tools."""
    settings = settings or get_settings()
    chat_history = list(chat_history or [])
    study_tool_key = _normalize_study_tool_name(tool_name)
    study_prompt = _study_prompt(study_tool_key, focus)
    formatted_history = format_chat_history_for_prompt(chat_history)
    retrieval_query = build_memory_aware_query(study_prompt, chat_history)
    context = LectureToolContext(
        video_id=video_id,
        language=language,
        settings=settings,
        chat_history=formatted_history,
        retrieval_query=retrieval_query,
    )
    selected_tool = _select_study_tool(
        tool_name=study_tool_key,
        context=context,
        quiz_tool=quiz_tool,
        flashcard_tool=flashcard_tool,
        study_guide_tool=study_guide_tool,
    )

    try:
        if study_tool_key == "quiz":
            tool_result = _invoke_quiz_tool(selected_tool, focus)
        elif study_tool_key == "flashcards":
            tool_result = _invoke_flashcard_tool(selected_tool, focus)
        else:
            tool_result = _invoke_study_guide_tool(selected_tool, focus)
        qa_result = _coerce_tool_result(tool_result)
        logger.info(
            "Study tool generated video_id=%s tool=%s sources=%s",
            video_id,
            selected_tool.name,
            len(qa_result.sources),
        )
        return LectureAgentResult(
            answer=qa_result.answer,
            sources=qa_result.sources,
            tool_name=selected_tool.name,
            used_fallback=False,
        )
    except Exception as exc:
        logger.exception(
            "Study tool failed video_id=%s tool=%s",
            video_id,
            selected_tool.name,
        )
        return _fallback_to_direct_rag(
            video_id=video_id,
            question=study_prompt,
            language=language,
            settings=settings,
            chat_history=formatted_history,
            retrieval_query=retrieval_query,
            fallback_answerer=fallback_answerer,
            original_error=exc,
        )


def _select_tool(
    use_summary_tool: bool,
    context: LectureToolContext,
    qa_tool: StructuredTool | None,
    summary_tool: StructuredTool | None,
) -> StructuredTool:
    if use_summary_tool:
        return summary_tool or create_lecture_summary_tool(context)
    return qa_tool or create_lecture_qa_tool(context)


@traceable(
    name="quiz_generation",
    run_type="tool",
    tags=["unimind", "quiz"],
    process_inputs=_trace_tool_invoke_inputs,
    process_outputs=_trace_qa_outputs,
)
def _invoke_quiz_tool(tool: StructuredTool, focus: str):
    return tool.invoke({"focus": focus})


@traceable(
    name="flashcard_generation",
    run_type="tool",
    tags=["unimind", "flashcards"],
    process_inputs=_trace_tool_invoke_inputs,
    process_outputs=_trace_qa_outputs,
)
def _invoke_flashcard_tool(tool: StructuredTool, focus: str):
    return tool.invoke({"focus": focus})


@traceable(
    name="study_guide_generation",
    run_type="tool",
    tags=["unimind", "study-guide"],
    process_inputs=_trace_tool_invoke_inputs,
    process_outputs=_trace_qa_outputs,
)
def _invoke_study_guide_tool(tool: StructuredTool, focus: str):
    return tool.invoke({"focus": focus})


def _select_study_tool(
    tool_name: str,
    context: LectureToolContext,
    quiz_tool: StructuredTool | None,
    flashcard_tool: StructuredTool | None,
    study_guide_tool: StructuredTool | None,
) -> StructuredTool:
    if tool_name == "quiz":
        return quiz_tool or create_quiz_tool(context)
    if tool_name == "flashcards":
        return flashcard_tool or create_flashcard_tool(context)
    if tool_name == "study_guide":
        return study_guide_tool or create_study_guide_tool(context)
    raise RAGError(f"Unknown study tool: {tool_name}")


def _normalize_study_tool_name(tool_name: str) -> str:
    normalized = tool_name.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "quiz": "quiz",
        "lecture_quiz": "quiz",
        "flashcard": "flashcards",
        "flashcards": "flashcards",
        "lecture_flashcards": "flashcards",
        "studyguide": "study_guide",
        "study_guide": "study_guide",
        "lecture_study_guide": "study_guide",
    }
    try:
        return aliases[normalized]
    except KeyError as exc:
        raise RAGError(f"Unknown study tool: {tool_name}") from exc


def _study_prompt(tool_name: str, focus: str = "") -> str:
    prompts = {
        "quiz": DEFAULT_QUIZ_INSTRUCTION,
        "flashcards": DEFAULT_FLASHCARD_INSTRUCTION,
        "study_guide": DEFAULT_STUDY_GUIDE_INSTRUCTION,
    }
    prompt = prompts[tool_name]
    focus = focus.strip()
    if not focus:
        return prompt
    return f"{prompt}\n\nFocus request: {focus}"


def _fallback_to_direct_rag(
    video_id: str,
    question: str,
    language: str,
    settings: Settings,
    chat_history: str,
    retrieval_query: str,
    fallback_answerer,
    original_error: Exception,
) -> LectureAgentResult:
    try:
        qa_result = fallback_answerer(
            video_id=video_id,
            question=question,
            language=language,
            settings=settings,
            chat_history=chat_history,
            retrieval_query=retrieval_query,
        )
    except RAGError:
        raise
    except Exception as fallback_error:
        raise RAGError("Could not answer the lecture question.") from fallback_error

    logger.info(
        "Lecture agent used direct RAG fallback video_id=%s original_error=%s",
        video_id,
        original_error,
    )
    return LectureAgentResult(
        answer=qa_result.answer,
        sources=qa_result.sources,
        tool_name="direct_rag_fallback",
        used_fallback=True,
    )


def _coerce_tool_result(tool_result: Any) -> QAResult:
    if isinstance(tool_result, QAResult):
        return tool_result
    raise RAGError("Lecture tool returned an unsupported result.")
