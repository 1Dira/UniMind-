"""Conversation memory helpers for the Streamlit lecture assistant."""

from collections.abc import MutableMapping, Sequence
from typing import Any


CHAT_HISTORY_KEY = "chat_history"
STUDY_OUTPUTS_KEY = "study_outputs"
QUIZ_STATE_KEY = "quiz_state"
MAX_MEMORY_TURNS_FOR_PROMPT = 4
MAX_MEMORY_TEXT_CHARS = 900
QA_MEMORY_ACTIONS = {"lecture_qa", "direct_rag_fallback"}
STUDY_OUTPUT_ACTIONS = {
    "lecture_summary",
    "lecture_quiz",
    "lecture_flashcards",
    "lecture_study_guide",
}


def get_chat_history(session_state: MutableMapping[str, Any]) -> list[dict[str, Any]]:
    """Return the current chat history, initializing it when needed."""
    history = session_state.get(CHAT_HISTORY_KEY)
    if not isinstance(history, list):
        history = []
        session_state[CHAT_HISTORY_KEY] = history
    return history


def get_qa_chat_history(session_state: MutableMapping[str, Any]) -> list[dict[str, Any]]:
    """Return only QA turns that are allowed to influence QA memory."""
    return filter_qa_memory_turns(get_chat_history(session_state))


def append_chat_turn(
    session_state: MutableMapping[str, Any],
    user_question: str,
    assistant_answer: str,
    sources: Sequence[Any] | None = None,
    action: str = "lecture_qa",
) -> dict[str, Any]:
    """Append one user/assistant turn to Streamlit session memory."""
    if action in STUDY_OUTPUT_ACTIONS:
        raise ValueError("Study tool outputs must be stored separately from QA chat history.")

    history = get_chat_history(session_state)
    turn = {
        "user": user_question.strip(),
        "assistant": assistant_answer.strip(),
        "sources": [_source_to_dict(source) for source in sources or []],
        "action": action,
    }
    history.append(turn)
    session_state[CHAT_HISTORY_KEY] = history
    return turn


def clear_chat_history(session_state: MutableMapping[str, Any]) -> None:
    """Clear the current conversation memory."""
    session_state[CHAT_HISTORY_KEY] = []


def get_study_outputs(session_state: MutableMapping[str, Any]) -> dict[str, Any]:
    """Return generated study outputs, initializing separate storage when needed."""
    outputs = session_state.get(STUDY_OUTPUTS_KEY)
    if not isinstance(outputs, dict):
        legacy_outputs = session_state.get("session_results")
        outputs = legacy_outputs if isinstance(legacy_outputs, dict) else {}
        session_state[STUDY_OUTPUTS_KEY] = outputs
    return outputs


def clear_study_outputs(session_state: MutableMapping[str, Any]) -> None:
    """Clear generated summaries, quizzes, flashcards, study guides, and quiz state."""
    session_state[STUDY_OUTPUTS_KEY] = {}
    session_state["session_results"] = {}
    session_state[QUIZ_STATE_KEY] = None
    session_state["interactive_quiz"] = None


def filter_qa_memory_turns(history: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Exclude generated study materials and quiz results from QA memory."""
    qa_turns = []
    for turn in history:
        action = str(turn.get("action", "") or "")
        if action in STUDY_OUTPUT_ACTIONS:
            continue
        if action and action not in QA_MEMORY_ACTIONS:
            continue
        qa_turns.append(turn)
    return qa_turns


def format_chat_history_for_prompt(
    history: Sequence[dict[str, Any]],
    max_turns: int = MAX_MEMORY_TURNS_FOR_PROMPT,
) -> str:
    """Format recent chat turns so the model can resolve follow-up questions."""
    recent_turns = filter_qa_memory_turns(history)[-max(1, max_turns):]
    formatted_turns = []
    for turn in recent_turns:
        user_text = _compact_text(str(turn.get("user", "")))
        assistant_text = _compact_text(str(turn.get("assistant", "")))
        if not user_text and not assistant_text:
            continue
        formatted_turns.append(f"User: {user_text}\nAssistant: {assistant_text}")
    return "\n\n".join(formatted_turns)


def build_memory_aware_query(
    question: str,
    history: Sequence[dict[str, Any]],
    max_turns: int = 2,
) -> str:
    """Combine recent memory with the current question for better retrieval."""
    formatted_history = format_chat_history_for_prompt(
        filter_qa_memory_turns(history),
        max_turns=max_turns,
    )
    if not formatted_history:
        return question.strip()

    return (
        "Recent conversation:\n"
        f"{formatted_history}\n\n"
        f"Current question: {question.strip()}"
    )


def _source_to_dict(source: Any) -> dict[str, Any]:
    return {
        "video_id": str(getattr(source, "video_id", "")),
        "chunk_number": int(getattr(source, "chunk_number", 0) or 0),
        "preview": str(getattr(source, "preview", "")),
        "start_time": getattr(source, "start_time", None),
        "end_time": getattr(source, "end_time", None),
        "estimated_timestamp": bool(getattr(source, "estimated_timestamp", False)),
    }


def _compact_text(text: str, max_chars: int = MAX_MEMORY_TEXT_CHARS) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= max_chars:
        return normalized
    return f"{normalized[:max_chars].rstrip()}..."
