"""Streamlit entry point for the UniMind MVP."""

from html import escape
from pathlib import Path

import streamlit as st

from app.agents.lecture_agent import answer_with_lecture_agent, generate_study_material_with_agent
from app.services.audio_service import (
    AudioFallbackError,
    AudioTooLongError,
    MissingFFmpegError,
    SUPPORTED_AUDIO_UPLOAD_EXTENSIONS,
    UPLOADED_AUDIO_TRANSCRIPT_SOURCE,
    audio_fallback_dependencies,
    transcribe_uploaded_audio,
    transcribe_youtube_audio,
)
from app.services.audio_service import WHISPER_TRANSCRIPT_SOURCE
from app.services.export_service import (
    EXPORT_LABELS,
    build_export_filename,
    build_study_material_markdown,
)
from app.services.flashcard_service import (
    build_flashcard_export_markdown,
    validate_flashcards,
)
from app.services.storage_service import (
    get_transcript_path,
    get_transcript_stats,
    load_cached_transcript,
    load_transcript_segments,
    load_transcript_source,
    save_transcript,
)
from app.services.memory_service import (
    append_chat_turn,
    clear_chat_history,
    clear_study_outputs,
    get_qa_chat_history,
    get_study_outputs,
)
from app.services.diagnostics_service import run_real_system_check
from app.services.rag_service import (
    COLLECTION_NAME,
    IndexingResult,
    RAGError,
    ensure_transcript_indexed,
    format_timestamp_range,
    get_chroma_document_count,
    get_indexed_chunk_count_without_embeddings,
    youtube_timestamp_url,
)
from app.services.quiz_service import (
    parse_generated_quiz,
    quiz_source_id,
    score_quiz,
)
from app.services.youtube_service import (
    NoTranscriptAvailableError,
    TranscriptError,
    extract_video_id,
    fetch_transcript_with_timestamps,
)
from app.utils.config import CHROMA_DIR, TRANSCRIPTS_DIR, get_settings, load_environment
from app.utils.logging_config import get_logger


YOUTUBE_TRANSCRIPT_SOURCE = "YouTube transcript"
STUDY_TOOL_LABELS = {
    "quiz": "Quiz",
    "flashcards": "Flashcards",
    "study_guide": "Study Guide",
}
SESSION_RESULT_KEYS = ("summary", "quiz", "flashcards", "study_guide")
QUIZ_UI_TEXT = {
    "English": {
        "title": "Interactive Quiz",
        "intro": "Select one answer for each question, then submit to see your score.",
        "submit": "Submit Quiz",
        "retake": "Retake Quiz",
        "score": "Total score",
        "missing": "Answer every question before submitting the quiz.",
        "correct_answer": "Correct answer",
        "your_answer": "Your answer",
        "explanation": "Explanation",
        "correct": "Correct",
        "incorrect": "Review",
        "unavailable": "The generated quiz could not be parsed into interactive questions. Markdown export still works.",
        "no_answer": "No answer selected",
    },
    "German": {
        "title": "Interaktives Quiz",
        "intro": "Waehle eine Antwort pro Frage und gib das Quiz ab, um deine Punktzahl zu sehen.",
        "submit": "Quiz abgeben",
        "retake": "Quiz erneut starten",
        "score": "Gesamtpunktzahl",
        "missing": "Beantworte jede Frage, bevor du das Quiz abgibst.",
        "correct_answer": "Richtige Antwort",
        "your_answer": "Deine Antwort",
        "explanation": "Erklaerung",
        "correct": "Richtig",
        "incorrect": "Pruefen",
        "unavailable": "Das generierte Quiz konnte nicht in interaktive Fragen umgewandelt werden. Der Markdown-Export funktioniert weiterhin.",
        "no_answer": "Keine Antwort ausgewaehlt",
    },
}

load_environment()
settings = get_settings()
logger = get_logger(__name__)
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LOGO_PATH = ASSETS_DIR / "unimind_logo.svg"


def store_processed_transcript(
    video_id: str,
    transcript_text: str,
    source: str,
    transcript_segments=None,
    demo_mode: bool = False,
) -> None:
    """Store processed transcript state and prepare it for RAG."""
    transcript_path = get_transcript_path(video_id)
    stats = get_transcript_stats(transcript_text)
    transcript_segments = (
        transcript_segments
        if transcript_segments is not None
        else load_transcript_segments(video_id)
    )
    logger.info(
        "Transcript ready video_id=%s length=%s source=%s path=%s",
        video_id,
        stats["characters"],
        source,
        transcript_path,
    )

    index_result = None
    index_error = None
    if demo_mode:
        existing_chunk_count = get_indexed_chunk_count_without_embeddings(video_id)
        if existing_chunk_count > 0:
            index_result = IndexingResult(
                video_id=video_id,
                chunk_count=existing_chunk_count,
                created=False,
                persist_directory=str(CHROMA_DIR),
            )
            logger.info(
                "Demo mode loaded indexed cached transcript video_id=%s chunks=%s",
                video_id,
                existing_chunk_count,
            )
        else:
            index_error = (
                "Demo mode loaded the cached transcript, but no Chroma chunks exist yet. "
                "Turn off demo mode to create embeddings for this lecture."
            )
            logger.info("Demo mode skipped embedding creation video_id=%s", video_id)
    else:
        try:
            with st.spinner("Preparing transcript for AI search..."):
                index_result = ensure_transcript_indexed(
                    video_id,
                    transcript_text,
                    settings=settings,
                    transcript_segments=transcript_segments,
                    transcript_source=source,
                )
        except RAGError as exc:
            index_error = str(exc)
            logger.error("RAG indexing error video_id=%s error=%s", video_id, exc)

    st.session_state["processed_transcript"] = {
        "video_id": video_id,
        "transcript_text": transcript_text,
        "transcript_path": transcript_path,
        "stats": stats,
        "source": source,
        "index_result": index_result,
        "index_error": index_error,
        "timestamp_segments": len(transcript_segments),
        "demo_mode": demo_mode,
    }
    st.session_state["qa_result"] = None
    st.session_state["qa_result_meta"] = None
    st.session_state["qa_error"] = None
    st.session_state["study_result"] = None
    st.session_state["study_result_meta"] = None
    st.session_state["study_error"] = None
    st.session_state["real_system_check_result"] = None
    st.session_state["study_outputs"] = empty_study_outputs()
    st.session_state["quiz_state"] = None
    clear_chat_history(st.session_state)


def empty_study_outputs() -> dict[str, object | None]:
    """Return empty slots for latest generated session materials."""
    return {key: None for key in SESSION_RESULT_KEYS}


def get_session_results() -> dict[str, object | None]:
    """Return latest generated materials for this Streamlit session."""
    outputs = get_study_outputs(st.session_state)
    if not outputs:
        outputs.update(empty_study_outputs())
    for key in SESSION_RESULT_KEYS:
        outputs.setdefault(key, None)
    st.session_state["study_outputs"] = outputs
    return outputs


def remember_session_result(material_key: str, result, language: str) -> None:
    """Store the latest generated material in session state."""
    study_outputs = get_session_results()
    study_outputs[material_key] = {
        "result": result,
        "language": language,
    }
    st.session_state["study_outputs"] = study_outputs


def initialize_interactive_quiz(quiz_markdown: str, language: str) -> None:
    """Create or refresh interactive quiz state for the latest generated quiz."""
    source_id = quiz_source_id(quiz_markdown)
    current_state = st.session_state.get("quiz_state")
    if current_state and current_state.get("source_id") == source_id:
        return

    st.session_state["quiz_state"] = {
        "source_id": source_id,
        "questions": parse_generated_quiz(quiz_markdown),
        "answers": {},
        "submitted": False,
        "score_result": None,
        "attempt_id": 0,
        "language": language,
    }


def quiz_text(language: str) -> dict[str, str]:
    """Return UI labels for the selected quiz language."""
    return QUIZ_UI_TEXT.get(language, QUIZ_UI_TEXT["English"])


def render_interactive_quiz() -> None:
    """Render radio-button quiz answers and local score feedback."""
    quiz_state = st.session_state.get("quiz_state")
    if not quiz_state:
        return

    language = str(quiz_state.get("language") or "English")
    text = quiz_text(language)
    questions = list(quiz_state.get("questions") or [])

    st.markdown(
        f"""
        <div class="um-section">
            <h2>{escape(text["title"])}</h2>
            <p class="um-section-copy">{escape(text["intro"])}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not questions:
        st.markdown(
            f"""
            <div class="um-status um-warning">
                {escape(text["unavailable"])}
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    attempt_id = int(quiz_state.get("attempt_id") or 0)
    answers = dict(quiz_state.get("answers") or {})
    source_id = str(quiz_state.get("source_id") or "quiz")

    for question in questions:
        option_texts = {option.label: option.text for option in question.options}
        labels = [option.label for option in question.options]
        current_answer = answers.get(question.number)
        selected_index = labels.index(current_answer) if current_answer in labels else None
        selected_answer = st.radio(
            f"{question.number}. {question.prompt}",
            options=labels,
            index=selected_index,
            format_func=lambda label, option_texts=option_texts: f"{label}. {option_texts.get(label, '')}",
            key=f"interactive_quiz_{source_id}_{attempt_id}_{question.number}",
        )
        if selected_answer:
            answers[question.number] = selected_answer

    quiz_state["answers"] = answers

    submit_column, retake_column = st.columns(2)
    with submit_column:
        submit_clicked = st.button(text["submit"], type="primary", key=f"submit_quiz_{source_id}_{attempt_id}")
    with retake_column:
        retake_clicked = st.button(text["retake"], key=f"retake_quiz_{source_id}_{attempt_id}")

    if submit_clicked:
        missing_answers = [question.number for question in questions if not answers.get(question.number)]
        if missing_answers:
            st.markdown(
                f"""
                <div class="um-status um-warning">
                    {escape(text["missing"])}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            quiz_state["score_result"] = score_quiz(questions, answers)
            quiz_state["submitted"] = True

    if retake_clicked:
        quiz_state["answers"] = {}
        quiz_state["submitted"] = False
        quiz_state["score_result"] = None
        quiz_state["attempt_id"] = attempt_id + 1
        st.session_state["quiz_state"] = quiz_state
        st.rerun()

    st.session_state["quiz_state"] = quiz_state

    if quiz_state.get("submitted") and quiz_state.get("score_result") is not None:
        render_quiz_score(quiz_state["score_result"], language)


def render_quiz_score(score_result, language: str) -> None:
    """Render scored quiz feedback."""
    text = quiz_text(language)
    st.metric(text["score"], f"{score_result.correct_count}/{score_result.total_questions}")
    for item in score_result.items:
        status_class = "um-success" if item.is_correct else "um-error"
        status_label = text["correct"] if item.is_correct else text["incorrect"]
        user_text = item.user_text if item.user_label else text["no_answer"]
        st.markdown(
            f"""
            <div class="um-quiz-feedback {status_class}">
                <p class="um-result-label">{escape(status_label)} - {item.question_number}</p>
                <div><strong>{escape(item.prompt)}</strong></div>
                <div style="margin-top: 0.55rem;">
                    <strong>{escape(text["your_answer"])}:</strong>
                    {escape(item.user_label or "-")}. {escape(user_text)}
                </div>
                <div>
                    <strong>{escape(text["correct_answer"])}:</strong>
                    {escape(item.correct_label)}. {escape(item.correct_text)}
                </div>
                <div style="margin-top: 0.55rem;">
                    <strong>{escape(text["explanation"])}:</strong>
                    {escape(item.explanation)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_flashcard_result(study_result, language: str) -> None:
    """Render validated flashcards as expandable study cards."""
    validation = validate_flashcards(
        str(getattr(study_result, "answer", "")),
        getattr(study_result, "sources", []),
    )

    st.markdown(
        """
        <div class="um-section">
            <h2>Flashcards</h2>
            <p class="um-section-copy">
                Validated cards with sources, timestamps, and previews for grounded review.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for warning in validation.warnings:
        st.markdown(
            f"""
            <div class="um-status um-warning">
                {escape(warning)}
            </div>
            """,
            unsafe_allow_html=True,
        )

    quality_meta = (
        f"{len(validation.cards)} valid cards | "
        f"{validation.empty_removed} empty removed | "
        f"{validation.duplicates_removed} duplicates removed | "
        f"{validation.unsupported_removed} unsupported removed"
    )
    st.markdown(
        f"""
        <div class="um-meta">
            <span class="um-chip">{escape(quality_meta)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not validation.cards:
        st.markdown(
            """
            <div class="um-status um-error">
                UniMind could not parse valid flashcards from this generated output. The original Markdown is shown below.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""<div class="um-study-output">{html_text(str(getattr(study_result, "answer", "")))}</div>""",
            unsafe_allow_html=True,
        )
        return

    for index, card in enumerate(validation.cards, start=1):
        with st.expander(f"Flashcard {index}: {card.front}", expanded=index == 1):
            st.markdown(f"**Front:** {escape(card.front)}")
            st.markdown(f"**Back:** {escape(card.back)}")
            st.markdown(
                f"""
                <div class="um-flashcard-source">
                    <strong>Source:</strong> {card.source_chunk_number or 'unavailable'}<br>
                    <strong>Timestamp:</strong> {escape(card.source_timestamp)}<br>
                    <strong>Preview:</strong> {escape(card.source_preview or 'unavailable')}
                </div>
                """,
                unsafe_allow_html=True,
            )


def html_text(value: str) -> str:
    """Escape text for custom HTML blocks while preserving line breaks."""
    return escape(value).replace("\n", "<br>")


def render_result_labels(
    *,
    tool_name: str,
    memory_used: bool,
    source_count: int,
    fallback_used: bool | None = None,
    language: str | None = None,
) -> None:
    """Render presentation-friendly metadata for generated answers."""
    extra_chips = ""
    if fallback_used is not None:
        extra_chips += f"<span class=\"um-chip\">Agent fallback: {'Yes' if fallback_used else 'No'}</span>"
    if language:
        extra_chips += f"<span class=\"um-chip\">Language: {escape(language)}</span>"
    st.markdown(
        f"""
        <div class="um-meta" style="margin-top: 0.9rem;">
            <span class="um-chip">Tool used: {escape(tool_name)}</span>
            <span class="um-chip">Memory used: {'Yes' if memory_used else 'No'}</span>
            <span class="um-chip">Sources used: {source_count} chunks</span>
            {extra_chips}
        </div>
        """,
        unsafe_allow_html=True,
    )


def source_badges_html(sources) -> str:
    """Return compact source and timestamp badges for a result card."""
    source_list = list(sources or [])
    if not source_list:
        return '<span class="um-chip">Sources: 0</span>'

    chunk_numbers = [
        int(getattr(source_item, "chunk_number", 0) or 0)
        for source_item in source_list
    ]
    timestamps = []
    for source_item in source_list:
        timestamp = format_timestamp_range(
            getattr(source_item, "start_time", None),
            getattr(source_item, "end_time", None),
        )
        if timestamp != "unavailable":
            timestamps.append(timestamp)

    badges = [f'<span class="um-chip">Sources: {len(source_list)}</span>']
    badges.extend(f'<span class="um-chip">Source {index}</span>' for index, _ in enumerate(chunk_numbers[:5], start=1))
    badges.extend(f'<span class="um-chip">Timestamp: {escape(timestamp)}</span>' for timestamp in timestamps[:3])
    if len(chunk_numbers) > 5:
        badges.append(f'<span class="um-chip">+{len(chunk_numbers) - 5} more sources</span>')
    return "".join(badges)


def render_answer_card(answer: str, sources, title: str = "UniMind Answer") -> None:
    """Render a large answer card with source and timestamp badges."""
    st.markdown(
        f"""
        <div class="um-answer">
            <div class="um-answer-header">
                <div class="um-answer-icon">AI</div>
                <div>
                    <p class="um-answer-title">{escape(title)}</p>
                    <div class="um-meta" style="margin: 0.55rem 0 0;">
                        {source_badges_html(sources)}
                    </div>
                </div>
            </div>
            <div class="um-answer-body">{html_text(answer)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_source_summary(sources) -> None:
    """Render a compact source overview before detailed retrieved chunks."""
    st.markdown(
        f"""
        <div class="um-section">
            <h2>Sources</h2>
            <p class="um-section-copy">
                Source and timestamp badges from the transcript chunks used for this answer.
            </p>
        </div>
        <div class="um-source-strip">
            <div class="um-meta" style="margin: 0;">
                {source_badges_html(sources)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_feature_card(icon: str, title: str, copy: str) -> None:
    """Render one study-tool feature card."""
    st.markdown(
        f"""
        <div class="um-feature-card">
            <div class="um-feature-icon">{escape(icon)}</div>
            <p class="um-feature-title">{escape(title)}</p>
            <p class="um-feature-copy">{escape(copy)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_source_card(source_item, heading_prefix: str = "Video") -> None:
    """Render one retrieved source with timestamp metadata."""
    start_time = getattr(source_item, "start_time", None)
    end_time = getattr(source_item, "end_time", None)
    video_id = str(getattr(source_item, "video_id", "unknown"))
    chunk_number = int(getattr(source_item, "chunk_number", 0) or 0)
    preview = str(getattr(source_item, "preview", ""))
    timestamp = format_timestamp_range(start_time, end_time)
    timestamp_note = " (estimated)" if getattr(source_item, "estimated_timestamp", False) else ""
    timestamp_url = youtube_timestamp_url(video_id, start_time)
    if timestamp_url:
        timestamp_html = (
            f'<a href="{escape(timestamp_url)}" target="_blank" rel="noopener noreferrer">'
            f"{escape(timestamp)}</a>{timestamp_note}"
        )
    else:
        timestamp_html = f"{escape(timestamp)}{timestamp_note}"

    st.markdown(
        f"""
        <div class="um-source-card">
            <div class="um-source-label">
                {escape(heading_prefix)} {escape(video_id)} - chunk {chunk_number}
            </div>
            <div><strong>Timestamp:</strong> {timestamp_html}</div>
            <div style="margin-top: 0.45rem;">{escape(preview)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def cached_transcript_options() -> list[dict[str, object]]:
    """Return cached transcript choices for demo mode."""
    if not TRANSCRIPTS_DIR.exists():
        return []

    options = []
    for transcript_path in sorted(TRANSCRIPTS_DIR.glob("*.txt")):
        video_id = transcript_path.stem
        transcript_text = load_cached_transcript(video_id) or ""
        if not transcript_text.strip():
            continue
        source = load_transcript_source(video_id) or "Cached transcript"
        chunk_count = get_indexed_chunk_count_without_embeddings(video_id)
        options.append(
            {
                "video_id": video_id,
                "source": source,
                "chunk_count": chunk_count,
                "label": f"{video_id} - {source}",
            }
        )
    return options


def render_project_status_panel(
    *,
    transcript_source: str,
    chunks_indexed: int,
    rag_active: bool,
    memory_active: bool,
    agent_tools_active: bool,
    langsmith_active: bool,
) -> None:
    """Render presentation-friendly status for the current lecture session."""
    status_items = [
        ("Transcript source", transcript_source),
        ("Chunks indexed", f"{chunks_indexed:,}"),
        ("RAG active", "Yes" if rag_active else "No"),
        ("Memory active", "Yes" if memory_active else "No"),
        ("Agent tools active", "Yes" if agent_tools_active else "No"),
        ("LangSmith active", "Yes" if langsmith_active else "No"),
    ]
    status_html = "".join(
        f"""
        <div class="um-status-item">
            <p class="um-status-label">{escape(label)}</p>
            <p class="um-status-value">{escape(value)}</p>
        </div>
        """
        for label, value in status_items
    )
    st.markdown(
        f"""
        <div class="um-section">
            <h2>Project status</h2>
            <p class="um-section-copy">Current lecture readiness for study workflows.</p>
        </div>
        <div class="um-status-grid">{status_html}</div>
        """,
        unsafe_allow_html=True,
    )


def render_session_results(
    *,
    video_id: str,
    transcript_source: str,
) -> None:
    """Render latest generated materials and Markdown downloads."""
    session_results = get_session_results()

    st.markdown(
        """
        <div class="um-section">
            <h2>Results</h2>
            <p class="um-section-copy">
                Review your latest lecture summary, quiz, flashcards, and study guide.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    columns = st.columns(2)
    for index, material_key in enumerate(SESSION_RESULT_KEYS):
        entry = session_results.get(material_key)
        with columns[index % 2]:
            label = EXPORT_LABELS[material_key]
            if entry is None:
                st.markdown(
                    f"""
                    <div class="um-result-card">
                        <p class="um-result-label">{escape(label)}</p>
                        <div class="um-result-preview">Not generated yet.</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                continue

            result = entry["result"]
            language = entry["language"]
            answer = str(getattr(result, "answer", ""))
            preview = answer[:900] + ("..." if len(answer) > 900 else "")
            st.markdown(
                f"""
                <div class="um-result-card">
                    <p class="um-result-label">{escape(label)}</p>
                    <div class="um-result-preview">{html_text(preview)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if material_key == "flashcards":
                validation = validate_flashcards(answer, getattr(result, "sources", []))
                if validation.cards:
                    export_markdown = build_flashcard_export_markdown(
                        cards=validation.cards,
                        video_id=video_id,
                        transcript_source=transcript_source,
                        language=str(language),
                    )
                else:
                    export_markdown = build_study_material_markdown(
                        title=label,
                        content=answer,
                        video_id=video_id,
                        transcript_source=transcript_source,
                        language=str(language),
                        sources=getattr(result, "sources", []),
                    )
            else:
                export_markdown = build_study_material_markdown(
                    title=label,
                    content=answer,
                    video_id=video_id,
                    transcript_source=transcript_source,
                    language=str(language),
                    sources=getattr(result, "sources", []),
                )
            st.download_button(
                label=f"Download {label} as Markdown",
                data=export_markdown,
                file_name=build_export_filename(video_id, material_key),
                mime="text/markdown",
                key=f"download_{material_key}_markdown",
            )


st.set_page_config(
    page_title="UniMind",
    page_icon=LOGO_PATH,
    layout="wide",
)

st.markdown(
    """
    <style>
        :root {
            --um-bg: #07111f;
            --um-bg-2: #0b1f3a;
            --um-surface: rgba(255, 255, 255, 0.08);
            --um-surface-strong: rgba(255, 255, 255, 0.13);
            --um-surface-soft: rgba(103, 232, 249, 0.12);
            --um-text: #f8fbff;
            --um-muted: #bfd0e6;
            --um-muted-2: #8fa8c7;
            --um-primary: #67e8f9;
            --um-primary-dark: #38bdf8;
            --um-accent: #a7f3d0;
            --um-warm: #f8c471;
            --um-border: rgba(255, 255, 255, 0.16);
            --um-shadow: 0 24px 70px rgba(0, 0, 0, 0.38);
        }

        .stApp {
            background:
                radial-gradient(circle at 18% 8%, rgba(56, 189, 248, 0.22), transparent 24rem),
                radial-gradient(circle at 84% 20%, rgba(167, 243, 208, 0.12), transparent 24rem),
                linear-gradient(150deg, #07111f 0%, #0a1930 42%, #0e2142 100%);
            color: var(--um-text);
        }

        .block-container {
            max-width: 1160px;
            padding-top: 2.4rem;
            padding-bottom: 3rem;
        }

        h1, h2, h3, p {
            letter-spacing: 0;
        }

        [data-testid="stVerticalBlockBorderWrapper"] {
            border: 1px solid var(--um-border);
            border-radius: 22px;
            background: linear-gradient(145deg, rgba(255, 255, 255, 0.12), rgba(255, 255, 255, 0.06));
            box-shadow: 0 18px 46px rgba(0, 0, 0, 0.22);
            padding: 1.55rem;
            backdrop-filter: blur(18px);
        }

        [data-testid="stSidebar"] {
            background:
                linear-gradient(180deg, rgba(4, 12, 28, 0.98), rgba(9, 27, 53, 0.98)),
                radial-gradient(circle at top, rgba(103, 232, 249, 0.18), transparent 18rem);
            border-right: 1px solid rgba(255, 255, 255, 0.10);
        }

        [data-testid="stSidebar"] * {
            color: var(--um-text);
        }

        [data-testid="stSidebar"] .stCaptionContainer,
        [data-testid="stSidebar"] p {
            color: var(--um-muted);
        }

        .um-brand {
            display: flex;
            align-items: center;
            gap: 0.8rem;
            margin: 0.4rem 0 0.2rem;
        }

        .um-logo-mark {
            width: 3rem;
            height: 3rem;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            border-radius: 16px;
            background:
                linear-gradient(145deg, rgba(103, 232, 249, 0.26), rgba(167, 243, 208, 0.12)),
                #0d2a54;
            border: 1px solid rgba(255, 255, 255, 0.20);
            box-shadow: 0 14px 30px rgba(56, 189, 248, 0.18);
            color: #ffffff;
            font-weight: 900;
            font-size: 1rem;
        }

        .um-sidebar-title {
            font-size: 1.3rem;
            font-weight: 850;
            margin: 0;
            line-height: 1.1;
        }

        .um-sidebar-subtitle {
            margin: 0.15rem 0 0;
            color: var(--um-muted-2);
            font-size: 0.82rem;
        }

        .um-sidebar-pill {
            display: inline-flex;
            align-items: center;
            border: 1px solid rgba(103, 232, 249, 0.28);
            border-radius: 999px;
            padding: 0.42rem 0.72rem;
            margin: 1rem 0 1.1rem;
            background: rgba(103, 232, 249, 0.10);
            color: #dff9ff;
            font-size: 0.84rem;
            font-weight: 750;
        }

        .um-sidebar-list {
            margin: 0.45rem 0 1rem;
            padding-left: 1.1rem;
            line-height: 1.85;
            color: var(--um-muted);
        }

        .um-system-list {
            list-style: none;
            padding-left: 0;
            margin: 0.65rem 0 1rem;
            color: var(--um-muted);
            line-height: 1.7;
        }

        .um-system-list li {
            display: flex;
            align-items: center;
            gap: 0.55rem;
            padding: 0.22rem 0;
            font-weight: 700;
        }

        .um-system-check {
            width: 1.35rem;
            height: 1.35rem;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            border-radius: 999px;
            background: rgba(16, 185, 129, 0.18);
            border: 1px solid rgba(167, 243, 208, 0.28);
            font-size: 0.82rem;
        }

        .um-hero {
            position: relative;
            overflow: hidden;
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 30px;
            padding: 4.2rem 3.6rem;
            background:
                linear-gradient(135deg, rgba(3, 10, 26, 0.88), rgba(8, 25, 52, 0.72)),
                radial-gradient(circle at 12% 18%, rgba(103, 232, 249, 0.38), transparent 18rem),
                radial-gradient(circle at 82% 18%, rgba(167, 243, 208, 0.24), transparent 20rem),
                linear-gradient(140deg, #081428 0%, #0b2a58 48%, #10284b 100%);
            box-shadow: var(--um-shadow);
            margin-bottom: 1.45rem;
        }

        .um-hero::before {
            content: "";
            position: absolute;
            inset: 0;
            background:
                linear-gradient(rgba(255, 255, 255, 0.035) 1px, transparent 1px),
                linear-gradient(90deg, rgba(255, 255, 255, 0.035) 1px, transparent 1px);
            background-size: 44px 44px;
            mask-image: linear-gradient(90deg, rgba(0, 0, 0, 0.72), transparent 82%);
            pointer-events: none;
        }

        .um-hero::after {
            content: "";
            position: absolute;
            width: 19rem;
            height: 19rem;
            right: -5rem;
            top: -5rem;
            border-radius: 999px;
            border: 1px solid rgba(103, 232, 249, 0.25);
            background: radial-gradient(circle, rgba(103, 232, 249, 0.18), transparent 62%);
            pointer-events: none;
        }

        .um-hero-content {
            position: relative;
            z-index: 1;
            max-width: 790px;
        }

        .um-eyebrow {
            margin: 0 0 0.75rem;
            color: #baf4ff;
            font-weight: 750;
            text-transform: uppercase;
            font-size: 0.76rem;
            letter-spacing: 0;
        }

        .um-hero h1 {
            margin: 0;
            color: var(--um-text);
            font-size: 4rem;
            line-height: 1;
            font-weight: 900;
        }

        .um-subtitle {
            margin: 0.85rem 0 0;
            color: #e8f6ff;
            font-size: 1.35rem;
            font-weight: 780;
        }

        .um-description {
            max-width: 760px;
            margin: 1rem 0 0;
            color: var(--um-muted);
            font-size: 1.02rem;
            line-height: 1.72;
        }

        .um-hero-tags {
            display: flex;
            flex-wrap: wrap;
            gap: 0.65rem;
            margin-top: 1.4rem;
        }

        .um-hero-tag {
            border: 1px solid rgba(255, 255, 255, 0.18);
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.08);
            color: #e9faff;
            padding: 0.42rem 0.72rem;
            font-size: 0.86rem;
            font-weight: 700;
            backdrop-filter: blur(14px);
        }

        .um-section {
            margin-top: 1.35rem;
            margin-bottom: 0.85rem;
        }

        .um-section h2 {
            margin: 0 0 0.25rem;
            font-size: 1.48rem;
            line-height: 1.2;
            color: #ffffff;
            font-weight: 900;
        }

        .um-section-copy {
            margin: 0 0 1.1rem;
            color: var(--um-muted);
            line-height: 1.6;
        }

        .um-card {
            min-height: 150px;
            border: 1px solid var(--um-border);
            border-radius: 22px;
            padding: 1.15rem;
            background: linear-gradient(145deg, rgba(255, 255, 255, 0.12), rgba(255, 255, 255, 0.055));
            box-shadow: 0 18px 42px rgba(0, 0, 0, 0.20);
            backdrop-filter: blur(16px);
            transition: transform 160ms ease, border-color 160ms ease, box-shadow 160ms ease;
        }

        .um-card:hover {
            transform: translateY(-4px);
            border-color: rgba(103, 232, 249, 0.36);
            box-shadow: 0 24px 54px rgba(0, 0, 0, 0.28);
        }

        .um-card-number {
            width: 2rem;
            height: 2rem;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            border-radius: 999px;
            background: var(--um-surface-soft);
            color: #dffbff;
            font-weight: 800;
            margin-bottom: 0.8rem;
            border: 1px solid rgba(103, 232, 249, 0.22);
        }

        .um-card-title {
            margin: 0 0 0.35rem;
            color: #ffffff;
            font-weight: 800;
            font-size: 1rem;
        }

        .um-card-copy {
            margin: 0;
            color: var(--um-muted);
            line-height: 1.58;
            font-size: 0.94rem;
        }

        div[data-testid="stTextInput"] input {
            border-radius: 14px;
            border: 1px solid rgba(255, 255, 255, 0.18);
            padding: 0.85rem 1rem;
            background: rgba(255, 255, 255, 0.94);
            color: #07111f;
        }

        div[data-testid="stTextInput"] input:focus {
            border-color: var(--um-primary);
            box-shadow: 0 0 0 3px rgba(103, 232, 249, 0.20);
        }

        div[data-testid="stTextInput"] label {
            color: #edf7ff;
            font-weight: 750;
        }

        .stButton > button {
            width: 100%;
            border: 0;
            border-radius: 14px;
            padding: 0.78rem 1.25rem;
            background: linear-gradient(135deg, #67e8f9, #38bdf8 52%, #1d4ed8);
            color: #04111f;
            font-weight: 800;
            box-shadow: 0 14px 30px rgba(56, 189, 248, 0.28);
            transition: transform 120ms ease, box-shadow 120ms ease, filter 120ms ease;
        }

        .stButton > button:hover {
            color: #04111f;
            filter: brightness(1.04);
            transform: translateY(-1px);
            box-shadow: 0 18px 36px rgba(56, 189, 248, 0.36);
        }

        .stButton > button:active {
            transform: translateY(0);
        }

        [data-testid="stMetric"] {
            border: 1px solid var(--um-border);
            border-radius: 20px;
            padding: 1rem;
            background: linear-gradient(145deg, rgba(255, 255, 255, 0.14), rgba(255, 255, 255, 0.07));
            box-shadow: 0 18px 38px rgba(0, 0, 0, 0.20);
            backdrop-filter: blur(16px);
        }

        [data-testid="stMetricLabel"] {
            color: var(--um-muted);
            font-weight: 750;
        }

        [data-testid="stMetricValue"] {
            color: #ffffff;
            font-weight: 850;
        }

        .um-file-path {
            border: 1px solid rgba(103, 232, 249, 0.24);
            border-radius: 18px;
            padding: 0.88rem 1rem;
            background: rgba(103, 232, 249, 0.09);
            color: #e6f8ff;
            overflow-wrap: anywhere;
            font-size: 0.92rem;
        }

        .um-preview {
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 20px;
            background: rgba(2, 8, 23, 0.76);
            color: #e9f7ff;
            padding: 1rem;
            min-height: 190px;
            white-space: pre-wrap;
            overflow-wrap: anywhere;
            line-height: 1.62;
            font-family: Consolas, "Courier New", monospace;
            font-size: 0.93rem;
        }

        .um-status {
            border-radius: 18px;
            padding: 0.95rem 1rem;
            margin: 1rem 0;
            line-height: 1.55;
            font-weight: 650;
        }

        .um-success {
            border: 1px solid rgba(167, 243, 208, 0.32);
            background: rgba(16, 185, 129, 0.12);
            color: #d9fff0;
        }

        .um-error {
            border: 1px solid rgba(248, 113, 113, 0.30);
            background: rgba(127, 29, 29, 0.22);
            color: #ffe4e4;
        }

        .um-warning {
            border: 1px solid rgba(248, 196, 113, 0.34);
            background: rgba(146, 64, 14, 0.20);
            color: #fff1cf;
        }

        .um-meta {
            display: flex;
            flex-wrap: wrap;
            gap: 0.65rem;
            margin: 0.2rem 0 1rem;
        }

        .um-chip {
            border-radius: 999px;
            border: 1px solid var(--um-border);
            background: rgba(255, 255, 255, 0.08);
            color: #eaf7ff;
            padding: 0.42rem 0.7rem;
            font-size: 0.86rem;
            font-weight: 700;
        }

        .um-answer {
            border: 1px solid rgba(167, 243, 208, 0.30);
            border-radius: 24px;
            background:
                radial-gradient(circle at top left, rgba(167, 243, 208, 0.18), transparent 34%),
                linear-gradient(145deg, rgba(15, 23, 42, 0.92), rgba(8, 47, 73, 0.78));
            color: #f3fbff;
            padding: 1.35rem;
            line-height: 1.72;
            box-shadow: 0 24px 58px rgba(0, 0, 0, 0.26);
            margin: 1rem 0 0.85rem;
        }

        .um-answer-header {
            display: flex;
            align-items: center;
            gap: 0.85rem;
            margin-bottom: 0.9rem;
        }

        .um-answer-icon {
            width: 2.7rem;
            height: 2.7rem;
            border-radius: 18px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            background: linear-gradient(135deg, rgba(103, 232, 249, 0.28), rgba(167, 243, 208, 0.16));
            border: 1px solid rgba(103, 232, 249, 0.32);
            color: #ffffff;
            font-weight: 900;
            letter-spacing: 0;
        }

        .um-answer-title {
            margin: 0;
            color: #ffffff;
            font-size: 1.38rem;
            font-weight: 900;
        }

        .um-answer-body {
            font-size: 1.02rem;
        }

        .um-source-strip {
            border: 1px solid rgba(103, 232, 249, 0.22);
            border-radius: 20px;
            background: rgba(103, 232, 249, 0.08);
            padding: 1rem;
            margin: 0.85rem 0 1.05rem;
        }

        .um-status-grid,
        .um-session-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.85rem;
            margin: 0.85rem 0 1.1rem;
        }

        .um-status-item,
        .um-result-card {
            border: 1px solid var(--um-border);
            border-radius: 18px;
            background: rgba(255, 255, 255, 0.075);
            padding: 0.95rem;
            box-shadow: 0 14px 32px rgba(0, 0, 0, 0.16);
        }

        .um-status-label,
        .um-result-label {
            margin: 0 0 0.38rem;
            color: var(--um-muted-2);
            font-size: 0.78rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0;
        }

        .um-status-value {
            margin: 0;
            color: #ffffff;
            font-size: 1rem;
            font-weight: 850;
        }

        .um-result-preview {
                color: #edf8ff;
                line-height: 1.58;
                max-height: 220px;
                overflow: auto;
                white-space: pre-wrap;
            }

        .um-flashcard-source {
            border-top: 1px solid rgba(255, 255, 255, 0.12);
            margin-top: 0.8rem;
            padding-top: 0.75rem;
            color: var(--um-muted);
            font-size: 0.92rem;
            line-height: 1.55;
        }

        .um-quiz-feedback {
            border-radius: 18px;
            padding: 1rem;
            margin: 0.85rem 0;
            line-height: 1.58;
            box-shadow: 0 14px 32px rgba(0, 0, 0, 0.16);
        }

        .um-memory-panel {
            border: 1px solid rgba(103, 232, 249, 0.22);
            border-radius: 20px;
            background: rgba(103, 232, 249, 0.08);
            padding: 1rem;
            margin: 0.9rem 0 1rem;
            color: var(--um-muted);
            line-height: 1.58;
        }

        .um-chat-card {
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-radius: 20px;
            background: rgba(255, 255, 255, 0.07);
            box-shadow: 0 16px 36px rgba(0, 0, 0, 0.18);
            padding: 1rem;
            margin: 0.8rem 0;
        }

        .um-chat-role {
            color: #ffffff;
            font-weight: 820;
            margin: 0 0 0.35rem;
        }

        .um-chat-user {
            color: #dff8ff;
            line-height: 1.58;
            margin-bottom: 0.75rem;
        }

        .um-chat-assistant {
            color: var(--um-muted);
            line-height: 1.65;
        }

        .um-source-card {
            border: 1px solid rgba(255, 255, 255, 0.15);
            border-radius: 20px;
            background: linear-gradient(145deg, rgba(255, 255, 255, 0.09), rgba(255, 255, 255, 0.055));
            color: var(--um-muted);
            padding: 1.05rem;
            margin-top: 0.85rem;
            line-height: 1.58;
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.16);
        }

        .um-source-label {
            color: #ffffff;
            font-weight: 820;
            margin-bottom: 0.35rem;
        }

        .um-study-card {
            border: 1px solid rgba(103, 232, 249, 0.24);
            border-radius: 22px;
            background: linear-gradient(145deg, rgba(103, 232, 249, 0.12), rgba(255, 255, 255, 0.07));
            box-shadow: 0 18px 42px rgba(0, 0, 0, 0.20);
            padding: 1rem;
            margin: 1rem 0;
        }

        .um-feature-card {
            min-height: 190px;
            border: 1px solid rgba(103, 232, 249, 0.22);
            border-radius: 24px;
            padding: 1.15rem;
            background:
                radial-gradient(circle at top left, rgba(103, 232, 249, 0.14), transparent 40%),
                rgba(255, 255, 255, 0.075);
            box-shadow: 0 18px 44px rgba(0, 0, 0, 0.22);
            margin: 0.8rem 0 0.65rem;
        }

        .um-feature-icon {
            width: 2.45rem;
            height: 2.45rem;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            border-radius: 16px;
            background: rgba(255, 255, 255, 0.11);
            border: 1px solid rgba(255, 255, 255, 0.16);
            color: #ffffff;
            font-weight: 900;
            margin-bottom: 0.8rem;
        }

        .um-feature-title {
            margin: 0 0 0.35rem;
            color: #ffffff;
            font-size: 1.08rem;
            font-weight: 900;
        }

        .um-feature-copy {
            margin: 0;
            color: var(--um-muted);
            line-height: 1.55;
            font-size: 0.94rem;
        }

        .um-study-output {
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-radius: 18px;
            background: rgba(2, 8, 23, 0.78);
            color: #edf9ff;
            padding: 1rem;
            margin-top: 0.8rem;
            white-space: pre-wrap;
            overflow-wrap: anywhere;
            line-height: 1.62;
            font-family: Consolas, "Courier New", monospace;
            font-size: 0.92rem;
        }

        @media (max-width: 768px) {
            .block-container {
                padding: 1rem;
            }

            .um-hero {
                padding: 1.5rem;
                border-radius: 22px;
            }

            .um-hero h1 {
                font-size: 2.6rem;
            }

            .um-subtitle {
                font-size: 1.08rem;
            }

            .um-section {
                border-radius: 16px;
            }

            .um-status-grid,
            .um-session-grid {
                grid-template-columns: 1fr;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)
def reading_time_label(stats: dict) -> str:
    """Return a simple estimated reading time for the transcript."""
    words = int(stats.get("words", 0) or 0)
    if words <= 0:
        return "0 min"
    return f"{max(1, round(words / 180))} min"


def processed_or_none() -> dict | None:
    """Return the current processed transcript state."""
    processed = st.session_state.get("processed_transcript")
    return processed if isinstance(processed, dict) else None


def show_no_lecture_message() -> None:
    st.markdown(
        """
        <div class="um-status um-warning">
            Process a lecture first. Add a YouTube URL or upload audio on the Lecture page.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_student_source_card(source_item, index: int) -> None:
    """Render one student-facing source without technical chunk metadata."""
    timestamp = format_timestamp_range(
        getattr(source_item, "start_time", None),
        getattr(source_item, "end_time", None),
    )
    preview = str(getattr(source_item, "preview", ""))
    timestamp_note = " estimated" if getattr(source_item, "estimated_timestamp", False) else ""
    st.markdown(
        f"""
        <div class="um-source-card">
            <div class="um-source-label">Source {index}</div>
            <div><strong>Timestamp:</strong> {escape(timestamp)}{escape(timestamp_note)}</div>
            <div style="margin-top: 0.45rem;">{escape(preview)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def process_youtube_lecture(youtube_url: str, demo_mode: bool = False) -> None:
    """Process a YouTube lecture using the existing transcript pipeline."""
    try:
        video_id = extract_video_id(youtube_url)
        logger.info("URL processed video_id=%s url=%s", video_id, youtube_url)
        st.session_state.pop("pending_audio_fallback", None)
        st.session_state.pop("audio_fallback_error", None)

        cached_transcript = load_cached_transcript(video_id)
        if demo_mode and cached_transcript is None:
            raise TranscriptError("The selected lecture is not available in the local demo cache.")

        if cached_transcript is not None:
            transcript_text = cached_transcript
            source = load_transcript_source(video_id) or "Cached transcript"
            if (
                source == YOUTUBE_TRANSCRIPT_SOURCE
                and not load_transcript_segments(video_id)
                and not demo_mode
            ):
                try:
                    with st.spinner("Refreshing timestamp metadata..."):
                        transcript_data = fetch_transcript_with_timestamps(video_id)
                        transcript_text = transcript_data.text
                        save_transcript(
                            video_id,
                            transcript_text,
                            source=YOUTUBE_TRANSCRIPT_SOURCE,
                            segments=transcript_data.segments,
                        )
                except TranscriptError as exc:
                    logger.warning("Could not refresh timestamp metadata video_id=%s error=%s", video_id, exc)
        else:
            with st.spinner("Checking for a lecture transcript..."):
                transcript_data = fetch_transcript_with_timestamps(video_id)
                transcript_text = transcript_data.text
                save_transcript(
                    video_id,
                    transcript_text,
                    source=YOUTUBE_TRANSCRIPT_SOURCE,
                    segments=transcript_data.segments,
                )
            source = YOUTUBE_TRANSCRIPT_SOURCE

        store_processed_transcript(video_id, transcript_text, source, demo_mode=demo_mode)
    except NoTranscriptAvailableError as exc:
        logger.info("No YouTube transcript found url=%s error=%s", youtube_url, exc)
        st.session_state["processed_transcript"] = None
        st.session_state["qa_result"] = None
        st.session_state["qa_error"] = None
        st.session_state["study_result"] = None
        st.session_state["study_error"] = None
        clear_chat_history(st.session_state)
        st.session_state["pending_audio_fallback"] = {
            "video_id": video_id,
            "youtube_url": youtube_url,
            "error": str(exc),
        }
    except TranscriptError as exc:
        logger.error("Transcript processing error: %s", exc)
        st.markdown(
            f"""
            <div class="um-status um-error">
                UniMind could not process this lecture yet. {escape(str(exc))}
            </div>
            """,
            unsafe_allow_html=True,
        )
    except Exception:
        logger.exception("Unexpected processing error")
        st.markdown(
            """
            <div class="um-status um-error">
                Something unexpected happened while processing the lecture. Please try another URL.
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_lecture_page() -> None:
    """Render the student-facing lecture ingestion page."""
    st.markdown(
        """
        <div class="um-section">
            <h2>Lecture</h2>
            <p class="um-section-copy">
                Start with a YouTube lecture or upload a recording. UniMind will create a transcript for study.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    youtube_tab, audio_upload_tab = st.tabs(["YouTube Lecture", "Audio Upload"])

    with youtube_tab:
        youtube_url = st.text_input(
            "YouTube lecture URL",
            placeholder="https://www.youtube.com/watch?v=...",
            key="student_youtube_url",
        )
        if st.button("Process lecture", type="primary", key="student_process_lecture"):
            process_youtube_lecture(
                youtube_url,
                demo_mode=bool(st.session_state.get("demo_mode_enabled", False)),
            )

    with audio_upload_tab:
        uploaded_audio_file = st.file_uploader(
            "Upload lecture audio",
            type=[suffix.lstrip(".") for suffix in sorted(SUPPORTED_AUDIO_UPLOAD_EXTENSIONS)],
            accept_multiple_files=False,
            help="Supported formats: .m4a, .mp3, .wav, .mp4",
            key="student_audio_upload",
        )
        if uploaded_audio_file is not None:
            st.markdown(
                """
                <div class="um-status um-warning">
                    Audio transcription can take a few minutes. Start it only when you are ready.
                </div>
                """,
                unsafe_allow_html=True,
            )
        if st.button("Transcribe uploaded audio", type="primary", key="student_transcribe_upload"):
            try:
                st.session_state.pop("uploaded_audio_error", None)
                if uploaded_audio_file is None:
                    raise AudioFallbackError("Upload an audio file before starting transcription.")
                with st.spinner("Transcribing uploaded audio. This may take time..."):
                    transcription_result = transcribe_uploaded_audio(
                        file_name=uploaded_audio_file.name,
                        file_bytes=uploaded_audio_file.getvalue(),
                        settings=settings,
                    )
                    store_processed_transcript(
                        transcription_result.video_id,
                        transcription_result.transcript_text,
                        transcription_result.source,
                    )
            except (AudioTooLongError, MissingFFmpegError, AudioFallbackError) as exc:
                st.session_state["uploaded_audio_error"] = str(exc)
                logger.error("Uploaded audio transcription error=%s", exc)

    if st.session_state.get("uploaded_audio_error"):
        st.markdown(
            f"""
            <div class="um-status um-error">
                {escape(st.session_state["uploaded_audio_error"])}
            </div>
            """,
            unsafe_allow_html=True,
        )

    pending_audio_fallback = st.session_state.get("pending_audio_fallback")
    if pending_audio_fallback:
        st.markdown(
            """
            <div class="um-status um-warning">
                No transcript was found for this video. You can transcribe the audio instead.
            </div>
            """,
            unsafe_allow_html=True,
        )
        if settings.enable_audio_fallback and st.button(
            "Transcribe YouTube audio",
            type="primary",
            key="student_transcribe_youtube_audio",
        ):
            try:
                with st.spinner("Downloading and transcribing audio. This may take time..."):
                    transcription_result = transcribe_youtube_audio(
                        pending_audio_fallback["youtube_url"],
                        settings=settings,
                    )
                    store_processed_transcript(
                        transcription_result.video_id,
                        transcription_result.transcript_text,
                        transcription_result.source,
                    )
                st.session_state.pop("pending_audio_fallback", None)
                st.session_state.pop("audio_fallback_error", None)
                st.rerun()
            except (AudioTooLongError, MissingFFmpegError, AudioFallbackError) as exc:
                st.session_state["audio_fallback_error"] = str(exc)
                logger.error("Audio fallback error=%s", exc)
        elif not settings.enable_audio_fallback:
            st.markdown(
                """
                <div class="um-status um-error">
                    Audio transcription is disabled in settings.
                </div>
                """,
                unsafe_allow_html=True,
            )

    if st.session_state.get("audio_fallback_error"):
        st.markdown(
            f"""
            <div class="um-status um-error">
                {escape(st.session_state["audio_fallback_error"])}
            </div>
            """,
            unsafe_allow_html=True,
        )

    processed = processed_or_none()
    if processed:
        stats = processed["stats"]
        st.markdown(
            """
            <div class="um-status um-success">
                Your lecture is ready for questions and study materials.
            </div>
            """,
            unsafe_allow_html=True,
        )
        col1, col2, col3 = st.columns(3)
        col1.metric("Transcript length", f"{stats['characters']:,} chars")
        col2.metric("Words", f"{stats['words']:,}")
        col3.metric("Reading time", reading_time_label(stats))
        if processed.get("index_error"):
            st.markdown(
                """
                <div class="um-status um-warning">
                    The transcript was created, but AI study features need attention. See Technical Details.
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_ask_page() -> None:
    """Render lecture question answering."""
    processed = processed_or_none()
    if not processed:
        show_no_lecture_message()
        return
    if processed.get("index_result") is None:
        st.markdown(
            """
            <div class="um-status um-warning">
                This lecture is not ready for questions yet. See Technical Details.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    video_id = processed["video_id"]
    language = st.session_state.get("answer_language", "English")
    chat_history = get_qa_chat_history(st.session_state)

    st.markdown(
        """
        <div class="um-section">
            <h2>Ask UniMind</h2>
            <p class="um-section-copy">Ask a question about your lecture or request a concise summary.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    question = st.text_area(
        "Question",
        placeholder="What are the main ideas from this lecture?",
        height=120,
        key="student_question",
    )
    ask_column, summary_column = st.columns(2)
    with ask_column:
        ask_clicked = st.button("Ask UniMind", type="primary", key="student_ask_unimind")
    with summary_column:
        summary_clicked = st.button("Lecture Summary", key="student_lecture_summary")

    if ask_clicked or summary_clicked:
        effective_question = "Summarize the lecture and list the key topics." if summary_clicked else question
        try:
            with st.spinner("Writing an answer from the lecture..."):
                agent_result = answer_with_lecture_agent(
                    video_id=video_id,
                    user_input=effective_question,
                    language=language,
                    settings=settings,
                    chat_history=chat_history,
                )
                st.session_state["qa_result"] = agent_result
                st.session_state["qa_result_meta"] = {"memory_used": bool(chat_history)}
                if summary_clicked:
                    remember_session_result("summary", agent_result, language)
                else:
                    if getattr(agent_result, "tool_name", "") == "lecture_summary":
                        remember_session_result("summary", agent_result, language)
                    append_chat_turn(
                        st.session_state,
                        user_question=effective_question,
                        assistant_answer=agent_result.answer,
                        sources=agent_result.sources,
                        action=(
                            "lecture_qa"
                            if getattr(agent_result, "tool_name", "") == "lecture_summary"
                            else agent_result.tool_name
                        ),
                    )
                st.session_state["qa_error"] = None
        except RAGError as exc:
            st.session_state["qa_result"] = None
            st.session_state["qa_result_meta"] = None
            st.session_state["qa_error"] = str(exc)
            logger.error("Question answering error video_id=%s error=%s", video_id, exc)

    if st.session_state.get("qa_error"):
        st.markdown(
            f"""
            <div class="um-status um-error">
                {escape(st.session_state["qa_error"])}
            </div>
            """,
            unsafe_allow_html=True,
        )

    qa_result = st.session_state.get("qa_result")
    if qa_result:
        sources = list(getattr(qa_result, "sources", []) or [])
        render_answer_card(str(qa_result.answer), sources, title="UniMind's Answer")
        with st.expander("Sources and timestamps", expanded=False):
            if sources:
                for index, source_item in enumerate(sources, start=1):
                    render_student_source_card(source_item, index)
            else:
                st.caption("No sources were returned for this answer.")


def render_study_tools_page() -> None:
    """Render student-facing study material tools."""
    processed = processed_or_none()
    if not processed:
        show_no_lecture_message()
        return
    if processed.get("index_result") is None:
        st.markdown(
            """
            <div class="um-status um-warning">
                Study tools are not ready for this lecture yet. See Technical Details.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    video_id = processed["video_id"]
    language = st.session_state.get("answer_language", "English")
    focus = st.text_input(
        "Optional focus",
        placeholder="Example: exam definitions, key mechanisms, difficult concepts",
        key="study_focus",
    )

    st.markdown(
        """
        <div class="um-section">
            <h2>Study Tools</h2>
            <p class="um-section-copy">
                Create study materials from your lecture while keeping answers grounded in the original content.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    quiz_column, flashcard_column, guide_column = st.columns(3)
    with quiz_column:
        render_feature_card("QZ", "Quiz", "Test your understanding with 5 multiple-choice questions.")
        quiz_clicked = st.button("Generate Quiz", key="student_generate_quiz")
    with flashcard_column:
        render_feature_card("FC", "Flashcards", "Review key concepts with source-grounded flashcards.")
        flashcards_clicked = st.button("Generate Flashcards", key="student_generate_flashcards")
    with guide_column:
        render_feature_card("SG", "Study Guide", "Create exam-ready notes from the lecture.")
        study_guide_clicked = st.button("Generate Study Guide", key="student_generate_study_guide")

    if quiz_clicked or flashcards_clicked or study_guide_clicked:
        selected_study_tool = "quiz" if quiz_clicked else "flashcards" if flashcards_clicked else "study_guide"
        try:
            with st.spinner(f"Generating {STUDY_TOOL_LABELS[selected_study_tool].lower()}..."):
                study_result = generate_study_material_with_agent(
                    video_id=video_id,
                    tool_name=selected_study_tool,
                    language=language,
                    settings=settings,
                    chat_history=get_qa_chat_history(st.session_state),
                    focus=focus.strip(),
                )
                st.session_state["study_result"] = study_result
                st.session_state["study_result_meta"] = {
                    "memory_used": bool(get_qa_chat_history(st.session_state)),
                }
                remember_session_result(selected_study_tool, study_result, language)
                st.session_state["study_error"] = None
        except RAGError as exc:
            st.session_state["study_result"] = None
            st.session_state["study_result_meta"] = None
            st.session_state["study_error"] = str(exc)
            logger.error("Study tool error video_id=%s tool=%s error=%s", video_id, selected_study_tool, exc)

    if st.session_state.get("study_error"):
        st.markdown(
            f"""
            <div class="um-status um-error">
                {escape(st.session_state["study_error"])}
            </div>
            """,
            unsafe_allow_html=True,
        )

    study_result = st.session_state.get("study_result")
    if study_result:
        study_tool_name = getattr(study_result, "tool_name", "")
        if study_tool_name == "lecture_flashcards":
            render_flashcard_result(study_result, language)
        else:
            study_title = (
                "Quiz"
                if study_tool_name == "lecture_quiz"
                else "Study Guide"
                if study_tool_name == "lecture_study_guide"
                else "Study Material"
            )
            st.markdown(
                f"""
                <h2 style="margin-top: 1.4rem;">{escape(study_title)}</h2>
                <div class="um-study-card">
                    <div class="um-study-output">{html_text(str(study_result.answer))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with st.expander("Sources and timestamps", expanded=False):
            for index, source_item in enumerate(getattr(study_result, "sources", []) or [], start=1):
                render_student_source_card(source_item, index)

    quiz_entry = get_session_results().get("quiz")
    if quiz_entry:
        quiz_result = quiz_entry["result"]
        initialize_interactive_quiz(str(getattr(quiz_result, "answer", "")), str(quiz_entry["language"]))
        render_interactive_quiz()


def render_results_page() -> None:
    """Render generated study materials and exports."""
    processed = processed_or_none()
    if not processed:
        show_no_lecture_message()
        return
    render_session_results(video_id=processed["video_id"], transcript_source=processed["source"])


def render_settings_page() -> None:
    """Render student-facing settings."""
    st.markdown(
        """
        <div class="um-section">
            <h2>Settings</h2>
            <p class="um-section-copy">Choose your answer language and manage the current session.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    current_language = st.session_state.get("answer_language", "English")
    st.selectbox(
        "Answer language",
        ["English", "German"],
        index=0 if current_language == "English" else 1,
        key="answer_language",
    )

    st.checkbox(
        "Demo mode",
        value=bool(st.session_state.get("demo_mode_enabled", False)),
        help="Use only saved lecture transcripts when processing a YouTube URL.",
        key="demo_mode_enabled",
    )

    st.markdown(
        f"""
        <div class="um-section">
            <h2>Audio Transcription</h2>
            <p class="um-section-copy">
                Audio transcription is {'available' if settings.enable_audio_fallback else 'disabled'}.
                Mode: {escape(settings.whisper_mode)}.
                Maximum length: {settings.max_audio_transcription_minutes} minutes.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    clear_column, study_column = st.columns(2)
    with clear_column:
        if st.button("Clear conversation", key="settings_clear_conversation"):
            clear_chat_history(st.session_state)
            st.session_state["qa_result"] = None
            st.session_state["qa_result_meta"] = None
            st.session_state["qa_error"] = None
            st.rerun()
    with study_column:
        if st.button("Clear study outputs", key="settings_clear_study_outputs"):
            clear_study_outputs(st.session_state)
            st.session_state["study_result"] = None
            st.session_state["study_result_meta"] = None
            st.session_state["study_error"] = None
            st.rerun()

    with st.expander("Load a saved demo lecture", expanded=False):
        cached_options = cached_transcript_options()
        if cached_options:
            selected_demo_option = st.selectbox(
                "Saved lecture",
                cached_options,
                format_func=lambda option: str(option["label"]),
                key="settings_demo_transcript",
            )
            if st.button("Load saved lecture", key="settings_load_demo"):
                demo_video_id = str(selected_demo_option["video_id"])
                demo_transcript = load_cached_transcript(demo_video_id) or ""
                demo_source = load_transcript_source(demo_video_id) or "Cached transcript"
                store_processed_transcript(demo_video_id, demo_transcript, demo_source, demo_mode=True)
                st.rerun()
        else:
            st.caption("No saved lectures were found yet.")


def render_technical_details_page() -> None:
    """Render debugging and presentation technical details."""
    processed = processed_or_none()
    sidebar_chunk_count = 0
    if processed:
        index_result = processed.get("index_result")
        sidebar_chunk_count = (
            index_result.chunk_count
            if index_result is not None
            else get_indexed_chunk_count_without_embeddings(processed.get("video_id"))
        )

    st.markdown(
        """
        <div class="um-section">
            <h2>Technical Details</h2>
            <p class="um-section-copy">
                Debugging, model, storage, and evaluation details are kept here for presentation and troubleshooting.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="um-meta">
            <span class="um-chip">OpenAI key loaded: {'Yes' if settings.openai_key_loaded else 'No'}</span>
            <span class="um-chip">LangSmith key loaded: {'Yes' if settings.langsmith_key_loaded else 'No'}</span>
            <span class="um-chip">Chat model: {escape(settings.openai_chat_model)}</span>
            <span class="um-chip">Embedding model: {escape(settings.openai_embedding_model)}</span>
            <span class="um-chip">Whisper mode: {escape(settings.whisper_mode)}</span>
            <span class="um-chip">LangSmith: {'Enabled' if settings.langsmith_enabled else 'Disabled'}</span>
            <span class="um-chip">Whisper: {'Enabled' if settings.enable_audio_fallback else 'Disabled'}</span>
            <span class="um-chip">ChromaDB documents: {get_chroma_document_count():,}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    for warning in settings.model_warnings:
        st.caption(f"Model policy: {warning}")

    st.markdown(
        """
        <div class="um-section">
            <h2>Architecture Pipeline</h2>
            <p class="um-section-copy">
                YouTube/audio -> transcript -> chunks -> embeddings -> ChromaDB -> retrieval -> GPT answer.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if processed:
        index_result = processed.get("index_result")
        transcript_path = processed.get("transcript_path")
        transcript_text = processed.get("transcript_text", "")
        indexed_chunk_text = "No transcript chunks indexed."
        if index_result is not None:
            indexed_chunk_text = f"{index_result.chunk_count:,} transcript chunks indexed."
        render_project_status_panel(
            transcript_source=str(processed.get("source", "")),
            chunks_indexed=sidebar_chunk_count,
            rag_active=index_result is not None and not processed.get("index_error"),
            memory_active=True,
            agent_tools_active=index_result is not None,
            langsmith_active=settings.langsmith_enabled,
        )
        st.markdown(
            f"""
            <div class="um-file-path">
                <strong>Current video ID:</strong> {escape(str(processed.get("video_id", "")))}<br>
                <strong>Transcript source:</strong> {escape(str(processed.get("source", "")))}<br>
                <strong>Indexed chunks:</strong> {escape(indexed_chunk_text)}<br>
                <strong>Saved transcript:</strong> {escape(str(transcript_path))}<br>
                <strong>ChromaDB:</strong> {escape(str(index_result.persist_directory if index_result else CHROMA_DIR))}<br>
                <strong>Timestamp segments:</strong> {int(processed.get("timestamp_segments", 0) or 0):,}
            </div>
            """,
            unsafe_allow_html=True,
        )
        if processed.get("index_error"):
            st.markdown(
                f"""
                <div class="um-status um-error">
                    {escape(str(processed["index_error"]))}
                </div>
                """,
                unsafe_allow_html=True,
            )
        with st.expander("Transcript preview", expanded=False):
            st.markdown(f"""<div class="um-preview">{escape(transcript_text[:900])}</div>""", unsafe_allow_html=True)
        if st.button("Real System Check", key="technical_real_system_check"):
            st.session_state["real_system_check_result"] = run_real_system_check(
                video_id=str(processed["video_id"]),
                transcript_path=Path(transcript_path),
                settings=settings,
            )
        real_system_check_result = st.session_state.get("real_system_check_result")
        if real_system_check_result is not None:
            status_class = "um-success" if real_system_check_result.passed else "um-error"
            status_text = "Real system check passed." if real_system_check_result.passed else "Real system check needs attention."
            check_rows = "".join(
                (
                    "<div>"
                    f"<strong>{'OK' if check.passed else 'Needs attention'} - {escape(check.name)}:</strong> "
                    f"{escape(check.detail)}"
                    "</div>"
                )
                for check in real_system_check_result.checks
            )
            st.markdown(
                f"""
                <div class="um-status {status_class}">
                    <strong>{status_text}</strong>
                    {check_rows}
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        show_no_lecture_message()


st.session_state.setdefault("answer_language", "English")

with st.sidebar:
    st.markdown(
        """
        <div class="um-brand">
            <div class="um-logo-mark" aria-label="UniMind logo mark">UM</div>
            <div>
                <div class="um-sidebar-title">UniMind</div>
                <p class="um-sidebar-subtitle">AI study workspace</p>
            </div>
        </div>
        <div class="um-sidebar-pill">Status: Final Prototype</div>
        """,
        unsafe_allow_html=True,
    )
    nav_page = st.radio(
        "Navigation",
        ["Lecture", "Ask UniMind", "Study Tools", "Results", "Settings", "Technical Details"],
        key="student_navigation",
    )

st.markdown(
    """
    <section class="um-hero">
        <div class="um-hero-content">
            <div class="um-brand">
                <div class="um-logo-mark" aria-label="UniMind logo mark">UM</div>
                <p class="um-eyebrow">AI study workspace</p>
            </div>
            <h1>UniMind</h1>
            <p class="um-subtitle">AI-Powered University Lecture Assistant</p>
            <p class="um-description">
                Turn lectures into clear answers, summaries, quizzes, flashcards, and study notes.
            </p>
            <div class="um-hero-tags" aria-label="UniMind capabilities">
                <span class="um-hero-tag">Lecture Q&A</span>
                <span class="um-hero-tag">Audio upload</span>
                <span class="um-hero-tag">Study materials</span>
                <span class="um-hero-tag">Source citations</span>
            </div>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)

if nav_page == "Lecture":
    render_lecture_page()
elif nav_page == "Ask UniMind":
    render_ask_page()
elif nav_page == "Study Tools":
    render_study_tools_page()
elif nav_page == "Results":
    render_results_page()
elif nav_page == "Settings":
    render_settings_page()
else:
    render_technical_details_page()

st.stop()


with st.sidebar:
    processed_for_sidebar = st.session_state.get("processed_transcript") or {}
    sidebar_index_result = processed_for_sidebar.get("index_result")
    sidebar_video_id = processed_for_sidebar.get("video_id")
    sidebar_chunk_count = (
        sidebar_index_result.chunk_count
        if sidebar_index_result is not None
        else get_indexed_chunk_count_without_embeddings(sidebar_video_id)
        if sidebar_video_id
        else 0
    )
    st.markdown(
        """
        <div class="um-brand">
            <div class="um-logo-mark" aria-label="UniMind logo mark">UM</div>
            <div>
                <div class="um-sidebar-title">UniMind</div>
                <p class="um-sidebar-subtitle">AI study workspace</p>
            </div>
        </div>
        <div class="um-sidebar-pill">Phase 7 - Export and polish</div>
        <p><strong>System Status</strong></p>
        <ul class="um-system-list">
            <li><span class="um-system-check">&#9989;</span>RAG</li>
            <li><span class="um-system-check">&#9989;</span>ChromaDB</li>
            <li><span class="um-system-check">&#9989;</span>Memory</li>
            <li><span class="um-system-check">&#9989;</span>Agent</li>
            <li><span class="um-system-check">&#9989;</span>LangSmith</li>
            <li><span class="um-system-check">&#9989;</span>Whisper</li>
            <li><span class="um-system-check">&#9989;</span>Quiz</li>
            <li><span class="um-system-check">&#9989;</span>Flashcards</li>
            <li><span class="um-system-check">&#9989;</span>Study Guide</li>
        </ul>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<p><strong>Startup diagnostics</strong></p>", unsafe_allow_html=True)
    st.caption(f"OpenAI key loaded: {'Yes' if settings.openai_key_loaded else 'No'}")
    st.caption(f"LangSmith key loaded: {'Yes' if settings.langsmith_key_loaded else 'No'}")
    st.caption(f"Chat model selected: {settings.openai_chat_model}")
    st.caption(f"Embedding model selected: {settings.openai_embedding_model}")
    st.caption(f"Audio fallback enabled: {'Yes' if settings.enable_audio_fallback else 'No'}")
    st.caption(f"Max audio minutes: {settings.max_audio_transcription_minutes}")
    st.caption(f"Whisper mode: {settings.whisper_mode}")
    for warning in settings.model_warnings:
        st.caption(f"Model policy: {warning}")

    with st.expander("Admin debug", expanded=False):
        st.caption(f"Current model: {settings.openai_chat_model}")
        st.caption(f"Current embedding model: {settings.openai_embedding_model}")
        st.caption(f"Transcript source: {processed_for_sidebar.get('source', 'None processed')}")
        st.caption(f"Chunks stored for current lecture: {sidebar_chunk_count:,}")
        st.caption(f"Chroma collection: {COLLECTION_NAME}")
        st.caption(f"Chroma document count: {get_chroma_document_count():,}")
        st.caption(f"LangSmith enabled: {'Yes' if settings.langsmith_enabled else 'No'}")
        st.caption(f"Audio fallback enabled: {'Yes' if settings.enable_audio_fallback else 'No'}")
        st.caption(f"LangSmith project: {settings.langchain_project}")


st.markdown(
    """
    <section class="um-hero">
        <div class="um-hero-content">
            <div class="um-brand">
                <div class="um-logo-mark" aria-label="UniMind logo mark">UM</div>
                <p class="um-eyebrow">Learning, knowledge, and artificial intelligence</p>
            </div>
            <h1>UniMind</h1>
            <p class="um-subtitle">AI-Powered University Lecture Assistant</p>
            <p class="um-description">
                Paste a YouTube lecture URL or upload a lecture recording and turn it
                into searchable study content. UniMind creates transcripts, prepares
                them for retrieval, and supports summaries, question answering,
                flashcards, quizzes, study guides, and Markdown exports.
            </p>
            <div class="um-hero-tags" aria-label="UniMind capabilities">
                <span class="um-hero-tag">Lecture transcripts</span>
                <span class="um-hero-tag">Audio uploads</span>
                <span class="um-hero-tag">Study-ready content</span>
                <span class="um-hero-tag">RAG study workflows</span>
            </div>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)

with st.container(border=True, key="lecture_panel"):
    st.markdown(
        """
        <div class="um-section">
            <h2>Process a lecture</h2>
            <p class="um-section-copy">
                Paste a lecture URL or upload lecture audio. Cached transcripts are reused
                to avoid repeated network and transcription work.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    youtube_url = ""
    process_clicked = False
    uploaded_audio_file = None
    transcribe_upload_clicked = False
    load_demo_clicked = False
    selected_demo_option = None

    with st.expander("Teacher Demo Mode", expanded=False):
        st.markdown(
            """
            <div class="um-section" style="margin-top: 0;">
                <h2>Recommended demo flow</h2>
                <p class="um-section-copy">
                    Use this checklist for a short presentation that shows the complete student workflow.
                </p>
                <ol class="um-sidebar-list">
                    <li>Load cached lecture</li>
                    <li>Ask question</li>
                    <li>Ask follow-up</li>
                    <li>Generate summary</li>
                    <li>Generate quiz</li>
                    <li>Submit quiz</li>
                    <li>Generate flashcards</li>
                    <li>Show sources/timestamps</li>
                    <li>Show diagnostics</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    demo_mode = st.checkbox(
        "Demo mode: use cached lecture data only",
        value=False,
        help=(
            "Demo mode loads saved transcripts and existing Chroma chunks. "
            "It does not fetch YouTube transcripts, transcribe audio, or create new embeddings."
        ),
    )
    if demo_mode:
        cached_options = cached_transcript_options()
        st.markdown(
            """
            <div class="um-status um-warning">
                Demo mode avoids automatic paid or long-running work. Asking questions and generating study materials
                still call the configured chat model when you click those buttons.
            </div>
            """,
            unsafe_allow_html=True,
        )
        if cached_options:
            selected_demo_option = st.selectbox(
                "Cached demo transcript",
                cached_options,
                format_func=lambda option: str(option["label"]),
            )
            load_demo_clicked = st.button("Load cached demo transcript", key="load_cached_demo")
        else:
            st.markdown(
                """
                <div class="um-status um-error">
                    No cached transcripts were found in data/transcripts/. Process a lecture once with demo mode off
                    before using demo mode.
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            f"""
            <div class="um-status um-warning">
                Processing a new lecture may call {escape(settings.openai_embedding_model)} if the transcript
                has not already been indexed. QA and study tools call {escape(settings.openai_chat_model)}
                only after you click their buttons.
            </div>
            """,
            unsafe_allow_html=True,
        )

    youtube_tab, audio_upload_tab = st.tabs(["YouTube Lecture", "Audio Upload"])

    with youtube_tab:
        youtube_url = st.text_input(
            "YouTube lecture URL",
            placeholder="https://www.youtube.com/watch?v=...",
        )
        process_clicked = st.button("Process lecture", type="primary")

    with audio_upload_tab:
        st.markdown(
            f"""
            <div class="um-status um-success">
                Upload lecture audio from Voice Memos or another recorder. Transcription is not automatic:
                click the confirmation button after upload. Whisper transcription may take time and may cost
                money when WHISPER_MODE=openai. Duration limit: {settings.max_audio_transcription_minutes} minutes.
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded_audio_file = st.file_uploader(
            "Upload lecture audio",
            type=[suffix.lstrip(".") for suffix in sorted(SUPPORTED_AUDIO_UPLOAD_EXTENSIONS)],
            accept_multiple_files=False,
            help="Supported formats: .m4a, .mp3, .wav, .mp4",
        )
        if uploaded_audio_file is not None:
            st.markdown(
                f"""
                <div class="um-meta">
                    <span class="um-chip">File: {escape(uploaded_audio_file.name)}</span>
                    <span class="um-chip">Mode: {escape(settings.whisper_mode)}</span>
                    <span class="um-chip">Max duration: {settings.max_audio_transcription_minutes} min</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            transcribe_upload_clicked = st.button(
                "Transcribe uploaded audio",
                type="primary",
                key="transcribe_uploaded_audio",
                disabled=demo_mode,
            )

st.markdown(
    """
    <section class="um-section">
        <h2>How it works</h2>
        <p class="um-section-copy">Phase 7 turns transcript retrieval into an export-ready study workspace.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

how_columns = st.columns(3)
how_cards = [
    (
        "1",
        "Choose lecture input",
        "Paste a YouTube link or upload a lecture audio file such as an iPhone Voice Memo.",
    ),
    (
        "2",
        "Extract transcript",
        "UniMind reads the available transcript and stores it as a clean text file.",
    ),
    (
        "3",
        "Ask lecture questions",
        "UniMind retrieves relevant chunks and answers with cited transcript sources.",
    ),
]

for column, (number, title, copy) in zip(how_columns, how_cards):
    with column:
        st.markdown(
            f"""
            <div class="um-card">
                <div class="um-card-number">{number}</div>
                <p class="um-card-title">{title}</p>
                <p class="um-card-copy">{copy}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown(
    """
    <section class="um-section">
        <h2>Architecture</h2>
        <p class="um-section-copy">
            YouTube/audio -&gt; transcript -&gt; chunks -&gt; embeddings -&gt; ChromaDB -&gt; retrieval -&gt; GPT answer.
        </p>
        <div class="um-meta">
            <span class="um-chip">YouTube or audio</span>
            <span class="um-chip">Transcript</span>
            <span class="um-chip">Chunks</span>
            <span class="um-chip">Embeddings</span>
            <span class="um-chip">ChromaDB</span>
            <span class="um-chip">Retrieval</span>
            <span class="um-chip">GPT answer</span>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)

if load_demo_clicked and selected_demo_option is not None:
    demo_video_id = str(selected_demo_option["video_id"])
    demo_transcript = load_cached_transcript(demo_video_id) or ""
    demo_source = load_transcript_source(demo_video_id) or "Cached transcript"
    store_processed_transcript(
        demo_video_id,
        demo_transcript,
        demo_source,
        demo_mode=True,
    )

if process_clicked:
    try:
        video_id = extract_video_id(youtube_url)
        logger.info("URL processed video_id=%s url=%s", video_id, youtube_url)
        st.session_state.pop("pending_audio_fallback", None)
        st.session_state.pop("audio_fallback_error", None)

        cached_transcript = load_cached_transcript(video_id)
        if demo_mode and cached_transcript is None:
            raise TranscriptError(
                "Demo mode only uses cached transcripts. Turn demo mode off to fetch this YouTube transcript."
            )
        if cached_transcript is not None:
            transcript_text = cached_transcript
            source = load_transcript_source(video_id) or "Cached transcript"
            if (
                source == YOUTUBE_TRANSCRIPT_SOURCE
                and not load_transcript_segments(video_id)
                and not demo_mode
            ):
                try:
                    with st.spinner("Refreshing YouTube timestamp metadata..."):
                        transcript_data = fetch_transcript_with_timestamps(video_id)
                        transcript_text = transcript_data.text
                        save_transcript(
                            video_id,
                            transcript_text,
                            source=YOUTUBE_TRANSCRIPT_SOURCE,
                            segments=transcript_data.segments,
                        )
                except TranscriptError as exc:
                    logger.warning(
                        "Could not refresh timestamp metadata video_id=%s error=%s",
                        video_id,
                        exc,
                    )
        else:
            with st.spinner("Checking YouTube transcript..."):
                transcript_data = fetch_transcript_with_timestamps(video_id)
                transcript_text = transcript_data.text
                save_transcript(
                    video_id,
                    transcript_text,
                    source=YOUTUBE_TRANSCRIPT_SOURCE,
                    segments=transcript_data.segments,
                )
            source = YOUTUBE_TRANSCRIPT_SOURCE

        store_processed_transcript(video_id, transcript_text, source, demo_mode=demo_mode)
    except NoTranscriptAvailableError as exc:
        logger.info("No YouTube transcript found url=%s error=%s", youtube_url, exc)
        st.session_state["processed_transcript"] = None
        st.session_state["qa_result"] = None
        st.session_state["qa_error"] = None
        st.session_state["study_result"] = None
        st.session_state["study_error"] = None
        clear_chat_history(st.session_state)
        st.session_state["pending_audio_fallback"] = {
            "video_id": video_id,
            "youtube_url": youtube_url,
            "error": str(exc),
        }
    except TranscriptError as exc:
        logger.error("Transcript processing error: %s", exc)
        st.markdown(
            f"""
            <div class="um-status um-error">
                UniMind could not process this lecture yet. {escape(str(exc))}
            </div>
            """,
            unsafe_allow_html=True,
        )
    except Exception:
        logger.exception("Unexpected processing error")
        st.markdown(
            """
            <div class="um-status um-error">
                Something unexpected happened while processing the transcript. Please try another URL or check the logs.
            </div>
            """,
            unsafe_allow_html=True,
        )

if transcribe_upload_clicked:
    try:
        st.session_state.pop("pending_audio_fallback", None)
        st.session_state.pop("audio_fallback_error", None)
        st.session_state.pop("uploaded_audio_error", None)
        if uploaded_audio_file is None:
            raise AudioFallbackError("Upload an audio file before starting transcription.")
        if demo_mode:
            raise AudioFallbackError("Demo mode does not transcribe uploaded audio. Turn demo mode off to continue.")

        with st.spinner("Transcribing uploaded audio with Whisper. This may take time..."):
            transcription_result = transcribe_uploaded_audio(
                file_name=uploaded_audio_file.name,
                file_bytes=uploaded_audio_file.getvalue(),
                settings=settings,
            )
            store_processed_transcript(
                transcription_result.video_id,
                transcription_result.transcript_text,
                transcription_result.source,
            )
    except AudioTooLongError as exc:
        st.session_state["uploaded_audio_error"] = str(exc)
        logger.error("Uploaded audio too long error=%s", exc)
    except MissingFFmpegError as exc:
        st.session_state["uploaded_audio_error"] = str(exc)
        logger.error("Uploaded audio missing ffmpeg error=%s", exc)
    except AudioFallbackError as exc:
        st.session_state["uploaded_audio_error"] = str(exc)
        logger.error("Uploaded audio transcription error=%s", exc)

if st.session_state.get("uploaded_audio_error"):
    st.markdown(
        f"""
        <div class="um-status um-error">
            {escape(st.session_state["uploaded_audio_error"])}
        </div>
        """,
        unsafe_allow_html=True,
    )

pending_audio_fallback = st.session_state.get("pending_audio_fallback")

if pending_audio_fallback:
    st.markdown(
        f"""
        <div class="um-status um-error">
            No YouTube transcript found. {escape(pending_audio_fallback["error"])}
            No transcript found. Transcribe audio with Whisper instead?
        </div>
        """,
        unsafe_allow_html=True,
    )

    if settings.enable_audio_fallback:
        dependency_status = audio_fallback_dependencies()
        local_ready = dependency_status["openai_whisper"] or dependency_status["faster_whisper"]
        mode_note = (
            "OpenAI Whisper API is selected. This may cost money."
            if settings.whisper_mode == "openai"
            else "Local Whisper is selected. It requires ffmpeg and a local Whisper package."
        )
        st.markdown(
            f"""
            <div class="um-status um-success">
                Audio transcription available. {escape(mode_note)}
                Audio transcription may take time and is limited to
                {settings.max_audio_transcription_minutes} minutes.
            </div>
            <div class="um-meta">
                <span class="um-chip">yt-dlp: {'available' if dependency_status['yt_dlp'] else 'missing'}</span>
                <span class="um-chip">local Whisper: {'available' if local_ready else 'missing'}</span>
                <span class="um-chip">ffmpeg: {'available' if dependency_status['ffmpeg'] else 'missing'}</span>
                <span class="um-chip">mode: {escape(settings.whisper_mode)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        transcribe_clicked = st.button(
            "Transcribe audio with Whisper",
            type="primary",
            key="transcribe_audio_with_whisper",
        )

        if transcribe_clicked:
            try:
                with st.spinner("Downloading audio and transcribing with Whisper. This may take time..."):
                    transcription_result = transcribe_youtube_audio(
                        pending_audio_fallback["youtube_url"],
                        settings=settings,
                    )
                    store_processed_transcript(
                        transcription_result.video_id,
                        transcription_result.transcript_text,
                        transcription_result.source,
                    )
                st.session_state.pop("pending_audio_fallback", None)
                st.session_state.pop("audio_fallback_error", None)
                st.rerun()
            except AudioTooLongError as exc:
                st.session_state["audio_fallback_error"] = str(exc)
                logger.error("Audio too long error=%s", exc)
            except MissingFFmpegError as exc:
                st.session_state["audio_fallback_error"] = str(exc)
                logger.error("Missing ffmpeg error=%s", exc)
            except AudioFallbackError as exc:
                st.session_state["audio_fallback_error"] = str(exc)
                logger.error("Audio fallback error=%s", exc)

        if st.session_state.get("audio_fallback_error"):
            st.markdown(
                f"""
                <div class="um-status um-error">
                    {escape(st.session_state["audio_fallback_error"])}
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            """
            <div class="um-status um-error">
                Audio transcription fallback is disabled. Set ENABLE_AUDIO_FALLBACK=true in .env to enable it.
            </div>
            """,
            unsafe_allow_html=True,
        )

processed_transcript = st.session_state.get("processed_transcript")

if processed_transcript:
    video_id = processed_transcript["video_id"]
    transcript_text = processed_transcript["transcript_text"]
    transcript_path = processed_transcript["transcript_path"]
    stats = processed_transcript["stats"]
    source = processed_transcript["source"]
    index_result = processed_transcript["index_result"]
    index_error = processed_transcript["index_error"]
    timestamp_segments = processed_transcript.get("timestamp_segments", 0)
    if source == YOUTUBE_TRANSCRIPT_SOURCE:
        source_message = "Transcript found via YouTube. UniMind saved it locally for search and study workflows."
    elif source == WHISPER_TRANSCRIPT_SOURCE:
        source_message = "Transcript created with Whisper audio transcription. UniMind saved it locally for search and study workflows."
    elif source == UPLOADED_AUDIO_TRANSCRIPT_SOURCE:
        source_message = "Transcript created from uploaded audio. UniMind saved it locally for search and study workflows."
    else:
        source_message = "Transcript loaded from local cache. UniMind is ready for search and study workflows."

    st.markdown(
        f"""
        <div class="um-status um-success">
            {escape(source_message)}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="um-section">
            <h2>Transcript results</h2>
            <p class="um-section-copy">Transcript statistics, storage path, and RAG index status.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Transcript length", f"{stats['characters']:,} chars")
    col2.metric("Words", f"{stats['words']:,}")
    col3.metric("Lines", f"{stats['lines']:,}")

    index_status = "RAG index unavailable"
    if index_result is not None:
        index_action = "created" if index_result.created else "loaded from ChromaDB"
        index_status = f"{index_result.chunk_count:,} chunks {index_action}"

    st.markdown(
        f"""
        <div class="um-meta">
            <span class="um-chip">Video ID: {escape(video_id)}</span>
            <span class="um-chip">Source: {escape(source)}</span>
            <span class="um-chip">RAG index: {escape(index_status)}</span>
            <span class="um-chip">Timestamp segments: {timestamp_segments:,}</span>
        </div>
        <div class="um-file-path">
            <strong>Saved transcript:</strong> {escape(str(transcript_path))}<br>
            <strong>ChromaDB:</strong> {escape(str(index_result.persist_directory if index_result else "data/chroma"))}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if index_error:
        st.markdown(
            f"""
            <div class="um-status um-error">
                Transcript extraction worked, but RAG setup is unavailable. {escape(index_error)}
            </div>
            """,
            unsafe_allow_html=True,
        )

    diagnostic_chunk_count = (
        index_result.chunk_count
        if index_result is not None
        else get_indexed_chunk_count_without_embeddings(video_id)
    )
    rag_active = index_result is not None and not index_error
    render_project_status_panel(
        transcript_source=source,
        chunks_indexed=diagnostic_chunk_count,
        rag_active=rag_active,
        memory_active=rag_active,
        agent_tools_active=rag_active,
        langsmith_active=settings.langsmith_enabled,
    )

    st.markdown(
        f"""
        <div class="um-section">
            <h2>Real System Diagnostics</h2>
            <p class="um-section-copy">
                Lightweight local checks for model policy, transcript data, and Chroma persistence.
                This section does not call OpenAI.
            </p>
        </div>
        <div class="um-meta">
            <span class="um-chip">Chat model: {escape(settings.openai_chat_model)}</span>
            <span class="um-chip">Embedding model: {escape(settings.openai_embedding_model)}</span>
            <span class="um-chip">Transcript source: {escape(source)}</span>
            <span class="um-chip">Chunks stored: {diagnostic_chunk_count:,}</span>
            <span class="um-chip">Chroma collection: {escape(COLLECTION_NAME)}</span>
            <span class="um-chip">LangSmith: {'Enabled' if settings.langsmith_enabled else 'Disabled'}</span>
            <span class="um-chip">Audio fallback: {'Enabled' if settings.enable_audio_fallback else 'Disabled'}</span>
            <span class="um-chip">QA memory source: chat_history only</span>
            <span class="um-chip">Study outputs excluded from QA</span>
            <span class="um-chip">Hallucination protection: Active</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    real_check_clicked = st.button("Real System Check", key="real_system_check")
    if real_check_clicked:
        st.session_state["real_system_check_result"] = run_real_system_check(
            video_id=video_id,
            transcript_path=Path(transcript_path),
            settings=settings,
        )

    real_system_check_result = st.session_state.get("real_system_check_result")
    if real_system_check_result is not None:
        status_class = "um-success" if real_system_check_result.passed else "um-error"
        status_text = "Real system check passed." if real_system_check_result.passed else "Real system check needs attention."
        check_rows = "".join(
            (
                "<div>"
                f"<strong>{'OK' if check.passed else 'Needs attention'} - {escape(check.name)}:</strong> "
                f"{escape(check.detail)}"
                "</div>"
            )
            for check in real_system_check_result.checks
        )
        st.markdown(
            f"""
            <div class="um-status {status_class}">
                <strong>{status_text}</strong>
                {check_rows}
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <h2 style="margin-top: 1.4rem;">Transcript preview</h2>
        <div class="um-preview">{escape(transcript_text[:500])}</div>
        """,
        unsafe_allow_html=True,
    )

    if index_result is not None:
        st.markdown(
            """
            <div class="um-section">
                <h2>Conversational Lecture Assistant</h2>
                <p class="um-section-copy">
                    Ask questions about the processed lecture, then continue with follow-ups.
                    UniMind retrieves transcript chunks through LangChain tools and keeps this session's context active.
                </p>
            </div>
            <div class="um-memory-panel">
                <strong>Memory active.</strong> UniMind remembers the current conversation until you clear it.
                <br>QA memory source: chat_history only. Study outputs excluded from QA memory.
            </div>
            """,
            unsafe_allow_html=True,
        )

        chat_history = get_qa_chat_history(st.session_state)
        language_column, clear_column, clear_study_column = st.columns([2, 1, 1])
        with language_column:
            language = st.selectbox("Answer language", ["English", "German"])
        with clear_column:
            clear_clicked = st.button("Clear conversation", key="clear_conversation")
        with clear_study_column:
            clear_study_clicked = st.button("Clear Study Outputs", key="clear_study_outputs")

        if clear_clicked:
            clear_chat_history(st.session_state)
            st.session_state["qa_result"] = None
            st.session_state["qa_result_meta"] = None
            st.session_state["qa_error"] = None
            logger.info("QA chat history cleared; study outputs preserved")
            st.rerun()

        if clear_study_clicked:
            clear_study_outputs(st.session_state)
            st.session_state["study_result"] = None
            st.session_state["study_result_meta"] = None
            st.session_state["study_error"] = None
            logger.info("Study outputs and quiz state cleared")
            st.rerun()

        if chat_history:
            st.markdown(
                """
                <h2 style="margin-top: 1.2rem;">Conversation history</h2>
                <p class="um-section-copy">Previous questions and answers from this lecture session.</p>
                """,
                unsafe_allow_html=True,
            )
            for turn in chat_history:
                source_count = len(turn.get("sources", []))
                st.markdown(
                    f"""
                    <div class="um-chat-card">
                        <p class="um-chat-role">You</p>
                        <div class="um-chat-user">{html_text(str(turn.get("user", "")))}</div>
                        <p class="um-chat-role">UniMind</p>
                        <div class="um-chat-assistant">{html_text(str(turn.get("assistant", "")))}</div>
                        <div class="um-meta" style="margin-top: 0.85rem;">
                            <span class="um-chip">Tool: {escape(str(turn.get("action", "lecture_qa")))}</span>
                            <span class="um-chip">Sources: {source_count}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        question = st.text_area(
            "Question",
            placeholder="What are the main ideas from this lecture? You can also ask: Explain that more simply.",
            height=110,
        )
        ask_column, summary_column = st.columns(2)
        with ask_column:
            ask_clicked = st.button("Ask UniMind", type="primary", key="ask_unimind")
        with summary_column:
            summary_clicked = st.button("Lecture Summary", key="lecture_summary")

        if ask_clicked or summary_clicked:
            effective_question = (
                "Summarize the lecture and list the key topics."
                if summary_clicked
                else question
            )
            memory_used_for_request = bool(chat_history)
            try:
                with st.spinner("Routing request through lecture tools and generating an answer..."):
                    agent_result = answer_with_lecture_agent(
                        video_id=video_id,
                        user_input=effective_question,
                        language=language,
                        settings=settings,
                        chat_history=chat_history,
                    )
                    st.session_state["qa_result"] = agent_result
                    st.session_state["qa_result_meta"] = {
                        "memory_used": memory_used_for_request,
                    }
                    if summary_clicked or getattr(agent_result, "tool_name", "") == "lecture_summary":
                        remember_session_result("summary", agent_result, language)
                    else:
                        append_chat_turn(
                            st.session_state,
                            user_question=effective_question,
                            assistant_answer=agent_result.answer,
                            sources=agent_result.sources,
                            action=agent_result.tool_name,
                        )
                    st.session_state["qa_error"] = None
            except RAGError as exc:
                st.session_state["qa_result"] = None
                st.session_state["qa_result_meta"] = None
                st.session_state["qa_error"] = str(exc)
                logger.error("Question answering error video_id=%s error=%s", video_id, exc)

        if st.session_state.get("qa_error"):
            st.markdown(
                f"""
                <div class="um-status um-error">
                    {escape(st.session_state["qa_error"])}
                </div>
                """,
                unsafe_allow_html=True,
            )

        qa_result = st.session_state.get("qa_result")
        if qa_result:
            result_tool_name = getattr(qa_result, "tool_name", "lecture_qa")
            result_used_fallback = getattr(qa_result, "used_fallback", False)
            qa_sources = list(getattr(qa_result, "sources", []) or [])
            qa_meta = st.session_state.get("qa_result_meta") or {}
            render_answer_card(str(qa_result.answer), qa_sources)
            render_result_labels(
                tool_name=str(result_tool_name),
                memory_used=bool(qa_meta.get("memory_used")),
                source_count=len(qa_sources),
                fallback_used=result_used_fallback,
            )
            render_source_summary(qa_sources)
            st.markdown(
                """
                <h2 style="margin-top: 1.4rem;">Retrieved Chunks</h2>
                <p class="um-section-copy">Debug view of the transcript chunks used as answer context.</p>
                """,
                unsafe_allow_html=True,
            )

            for source_item in qa_sources:
                render_source_card(source_item)

        st.markdown(
            f"""
            <div class="um-section">
                <h2>Study Tools</h2>
                <p class="um-section-copy">
                    Generate copy-friendly study material from retrieved lecture chunks without sending the full transcript.
                </p>
            </div>
            <div class="um-status um-success">
                Cost note: QA and study tools call {escape(settings.openai_chat_model)}. UniMind reuses cached transcripts
                and existing Chroma chunks when available.
            </div>
            """,
            unsafe_allow_html=True,
        )
        quiz_column, flashcard_column, guide_column = st.columns(3)
        with quiz_column:
            render_feature_card(
                "QZ",
                "Quiz",
                "Create five multiple-choice questions and answer them inside UniMind.",
            )
            quiz_clicked = st.button("Generate Quiz", key="generate_quiz")
        with flashcard_column:
            render_feature_card(
                "FC",
                "Flashcards",
                "Build focused front/back cards with source grounding for review.",
            )
            flashcards_clicked = st.button("Generate Flashcards", key="generate_flashcards")
        with guide_column:
            render_feature_card(
                "SG",
                "Study Guide",
                "Prepare key concepts, definitions, exam notes, and likely questions.",
            )
            study_guide_clicked = st.button("Generate Study Guide", key="generate_study_guide")

        if quiz_clicked or flashcards_clicked or study_guide_clicked:
            if quiz_clicked:
                selected_study_tool = "quiz"
            elif flashcards_clicked:
                selected_study_tool = "flashcards"
            else:
                selected_study_tool = "study_guide"

            study_memory_used = bool(get_qa_chat_history(st.session_state))
            try:
                with st.spinner(f"Generating {STUDY_TOOL_LABELS[selected_study_tool].lower()} from lecture chunks..."):
                    study_result = generate_study_material_with_agent(
                        video_id=video_id,
                        tool_name=selected_study_tool,
                        language=language,
                        settings=settings,
                        chat_history=get_qa_chat_history(st.session_state),
                        focus=question.strip(),
                    )
                    st.session_state["study_result"] = study_result
                    st.session_state["study_result_meta"] = {
                        "memory_used": study_memory_used,
                    }
                    remember_session_result(selected_study_tool, study_result, language)
                    logger.info(
                        "Study output stored separately action=%s; excluded from QA memory",
                        study_result.tool_name,
                    )
                    st.session_state["study_error"] = None
            except RAGError as exc:
                st.session_state["study_result"] = None
                st.session_state["study_result_meta"] = None
                st.session_state["study_error"] = str(exc)
                logger.error("Study tool error video_id=%s tool=%s error=%s", video_id, selected_study_tool, exc)

        if st.session_state.get("study_error"):
            st.markdown(
                f"""
                <div class="um-status um-error">
                    {escape(st.session_state["study_error"])}
                </div>
                """,
                unsafe_allow_html=True,
            )

        study_result = st.session_state.get("study_result")
        if study_result:
            study_tool_name = getattr(study_result, "tool_name", "")
            study_sources = list(getattr(study_result, "sources", []) or [])
            study_meta = st.session_state.get("study_result_meta") or {}
            study_title = STUDY_TOOL_LABELS.get(
                str(study_tool_name).replace("lecture_", "").replace("_guide", "_guide"),
                "Study Material",
            )
            if study_tool_name == "lecture_quiz":
                study_title = "Quiz"
            elif study_tool_name == "lecture_flashcards":
                study_title = "Flashcards"
            elif study_tool_name == "lecture_study_guide":
                study_title = "Study Guide"

            if study_tool_name == "lecture_flashcards":
                render_flashcard_result(study_result, language)
                render_result_labels(
                    tool_name=str(study_tool_name),
                    memory_used=bool(study_meta.get("memory_used")),
                    source_count=len(study_sources),
                    language=language,
                )
            else:
                st.markdown(
                    f"""
                    <h2 style="margin-top: 1.4rem;">{escape(study_title)}</h2>
                    <div class="um-study-card">
                        <div class="um-meta">
                            <span class="um-chip">Language: {escape(language)}</span>
                            <span class="um-chip">Copy-friendly Markdown</span>
                        </div>
                        <div class="um-study-output">{html_text(study_result.answer)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                render_result_labels(
                    tool_name=str(study_tool_name),
                    memory_used=bool(study_meta.get("memory_used")),
                    source_count=len(study_sources),
                    language=language,
                )

            st.markdown(
                """
                <h2 style="margin-top: 1.4rem;">Study tool source chunks</h2>
                <p class="um-section-copy">Transcript chunks used to generate this study material.</p>
                """,
                unsafe_allow_html=True,
            )

            for source_item in study_sources:
                render_source_card(source_item)

        quiz_entry = get_session_results().get("quiz")
        if quiz_entry:
            quiz_result = quiz_entry["result"]
            initialize_interactive_quiz(
                str(getattr(quiz_result, "answer", "")),
                str(quiz_entry["language"]),
            )
            render_interactive_quiz()

        render_session_results(
            video_id=video_id,
            transcript_source=source,
        )
