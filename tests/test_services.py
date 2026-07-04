"""Basic service tests for the UniMind MVP."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import wave

from langchain_core.documents import Document

from app.agents.lecture_agent import answer_with_lecture_agent, generate_study_material_with_agent
from app.services.audio_service import (
    AudioFallbackError,
    AudioInfo,
    AudioTooLongError,
    MissingFFmpegError,
    UPLOADED_AUDIO_TRANSCRIPT_SOURCE,
    audio_fallback_dependencies,
    build_uploaded_audio_id,
    estimate_transcript_segments,
    get_audio_file_duration_seconds,
    save_uploaded_audio,
    transcribe_audio,
    transcribe_uploaded_audio,
    validate_audio_duration,
)
from app.services.diagnostics_service import run_real_system_check
from app.services.export_service import build_export_filename, build_study_material_markdown
from app.services.flashcard_service import (
    build_flashcard_export_markdown,
    validate_flashcards,
)
from app.services.quiz_service import parse_generated_quiz, quiz_source_id, score_quiz
from app.services.memory_service import (
    append_chat_turn,
    build_memory_aware_query,
    clear_chat_history,
    clear_study_outputs,
    filter_qa_memory_turns,
    format_chat_history_for_prompt,
    get_chat_history,
    get_study_outputs,
)
from app.services.rag_service import (
    DEFAULT_TOP_K,
    RAGError,
    QAResult,
    RetrievedSource,
    answer_question,
    ensure_transcript_indexed,
    format_seconds,
    format_timestamp_range,
    get_chroma_document_count,
    get_indexed_chunk_count_without_embeddings,
    get_representative_indexed_documents,
    get_vectorstore,
    is_summary_question,
    split_transcript,
    validate_openai_api_key,
    youtube_timestamp_url,
)
from app.services.storage_service import (
    TranscriptSegment,
    get_transcript_stats,
    load_transcript_segments,
    load_transcript_source,
    save_transcript,
)
from app.services.youtube_service import (
    NoTranscriptAvailableError,
    extract_video_id,
    fetch_transcript,
    fetch_transcript_with_timestamps,
)
from app.tools.lecture_tools import (
    DEFAULT_FLASHCARD_INSTRUCTION,
    DEFAULT_QUIZ_INSTRUCTION,
    DEFAULT_SUMMARY_QUESTION,
    DEFAULT_STUDY_GUIDE_INSTRUCTION,
    LectureToolContext,
    create_flashcard_tool,
    create_lecture_tools,
    create_lecture_qa_tool,
    create_lecture_summary_tool,
    create_quiz_tool,
    create_study_guide_tool,
)
from app.utils.config import Settings, get_settings
from app.utils.model_policy import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    sanitize_chat_model,
    sanitize_embedding_model,
)
from evaluate import EVALUATION_EXAMPLES, compute_metrics, latency_score, run_local_evaluation


class YouTubeServiceTests(unittest.TestCase):
    def test_extract_video_id_from_watch_url(self):
        video_id = extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        self.assertEqual(video_id, "dQw4w9WgXcQ")

    def test_extract_video_id_from_short_url(self):
        video_id = extract_video_id("https://youtu.be/dQw4w9WgXcQ?si=abc")
        self.assertEqual(video_id, "dQw4w9WgXcQ")

    def test_extract_video_id_from_embed_url(self):
        video_id = extract_video_id("https://www.youtube.com/embed/dQw4w9WgXcQ")
        self.assertEqual(video_id, "dQw4w9WgXcQ")

    def test_fetch_transcript_with_timestamps_preserves_segment_times(self):
        transcript_items = [
            {"text": "Intro to neural networks", "start": 1.2, "duration": 3.4},
            {"text": "They learn patterns", "start": 4.6, "duration": 2.0},
        ]

        with patch("app.services.youtube_service._fetch_transcript_items", return_value=transcript_items):
            transcript = fetch_transcript_with_timestamps("dQw4w9WgXcQ")

        self.assertEqual(transcript.text, "Intro to neural networks\nThey learn patterns")
        self.assertEqual(len(transcript.segments), 2)
        self.assertEqual(transcript.segments[0].start_time, 1.2)
        self.assertAlmostEqual(transcript.segments[0].end_time, 4.6)
        self.assertFalse(transcript.segments[0].estimated)


class StorageServiceTests(unittest.TestCase):
    def test_transcript_stats(self):
        stats = get_transcript_stats("Hello world\nThis is UniMind")
        self.assertEqual(stats["characters"], 27)
        self.assertEqual(stats["words"], 5)
        self.assertEqual(stats["lines"], 2)

    def test_save_transcript(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            target_dir = Path(tmp_dir)
            with patch("app.services.storage_service.TRANSCRIPTS_DIR", target_dir):
                saved_path = save_transcript(
                    "dQw4w9WgXcQ",
                    "Lecture transcript",
                    source="YouTube transcript",
                )
                self.assertEqual(saved_path, target_dir / "dQw4w9WgXcQ.txt")
                self.assertEqual(saved_path.read_text(encoding="utf-8"), "Lecture transcript")
                self.assertEqual(load_transcript_source("dQw4w9WgXcQ"), "YouTube transcript")

    def test_save_transcript_persists_timestamp_segments(self):
        segments = [
            TranscriptSegment(
                text="Intro to neural networks",
                start_time=2,
                end_time=6,
                estimated=False,
            )
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            target_dir = Path(tmp_dir)
            with patch("app.services.storage_service.TRANSCRIPTS_DIR", target_dir):
                save_transcript(
                    "dQw4w9WgXcQ",
                    "Intro to neural networks",
                    source="YouTube transcript",
                    segments=segments,
                )

                loaded_segments = load_transcript_segments("dQw4w9WgXcQ")
                loaded_source = load_transcript_source("dQw4w9WgXcQ")

        self.assertEqual(loaded_source, "YouTube transcript")
        self.assertEqual(len(loaded_segments), 1)
        self.assertEqual(loaded_segments[0].start_time, 2)
        self.assertEqual(loaded_segments[0].end_time, 6)


class MemoryServiceTests(unittest.TestCase):
    def test_memory_storage_appends_turn_and_sources(self):
        session_state = {}
        source = RetrievedSource(
            video_id="dQw4w9WgXcQ",
            chunk_number=2,
            preview="A useful chunk preview.",
        )

        append_chat_turn(
            session_state,
            user_question="What is this lecture about?",
            assistant_answer="It introduces neural networks.",
            sources=[source],
            action="lecture_qa",
        )

        history = get_chat_history(session_state)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["user"], "What is this lecture about?")
        self.assertEqual(history[0]["assistant"], "It introduces neural networks.")
        self.assertEqual(history[0]["sources"][0]["video_id"], "dQw4w9WgXcQ")
        self.assertEqual(history[0]["sources"][0]["chunk_number"], 2)

    def test_clear_conversation_resets_memory(self):
        session_state = {
            "chat_history": [{"user": "Question", "assistant": "Answer"}],
            "study_outputs": {"flashcards": "Generated flashcards"},
            "quiz_state": {"score": "1/2"},
        }

        clear_chat_history(session_state)

        self.assertEqual(get_chat_history(session_state), [])
        self.assertEqual(session_state["study_outputs"], {"flashcards": "Generated flashcards"})
        self.assertEqual(session_state["quiz_state"], {"score": "1/2"})

    def test_clear_study_outputs_does_not_clear_qa_memory(self):
        session_state = {
            "chat_history": [{"user": "Question", "assistant": "Answer"}],
            "study_outputs": {"quiz": "Generated quiz"},
            "quiz_state": {"score": "1/2"},
        }

        clear_study_outputs(session_state)

        self.assertEqual(len(get_chat_history(session_state)), 1)
        self.assertEqual(get_study_outputs(session_state), {})
        self.assertIsNone(session_state["quiz_state"])

    def test_memory_query_includes_recent_context_for_followups(self):
        history = [
            {
                "user": "What are neural networks?",
                "assistant": "They are models that learn patterns.",
            }
        ]

        formatted_history = format_chat_history_for_prompt(history)
        query = build_memory_aware_query("Explain that more simply.", history)

        self.assertIn("What are neural networks?", formatted_history)
        self.assertIn("They are models that learn patterns.", query)
        self.assertIn("Current question: Explain that more simply.", query)

    def test_memory_query_excludes_study_tool_outputs(self):
        history = [
            {
                "user": "Generate Flashcards",
                "assistant": "Front: What is backpropagation? Back: FLASHCARD_ONLY_TEXT",
                "action": "lecture_flashcards",
            },
            {
                "user": "Generate Quiz",
                "assistant": "Question 1: QUIZ_ONLY_TEXT",
                "action": "lecture_quiz",
            },
            {
                "user": "What is gradient descent?",
                "assistant": "It reduces loss by updating parameters.",
                "action": "lecture_qa",
            },
        ]

        query = build_memory_aware_query("Explain that more simply.", history)

        self.assertIn("gradient descent", query)
        self.assertNotIn("FLASHCARD_ONLY_TEXT", query)
        self.assertNotIn("QUIZ_ONLY_TEXT", query)
        self.assertEqual(len(filter_qa_memory_turns(history)), 1)

    def test_study_tool_actions_cannot_be_appended_to_chat_history(self):
        with self.assertRaises(ValueError):
            append_chat_turn(
                {},
                user_question="Generate Flashcards",
                assistant_answer="Generated flashcard text",
                action="lecture_flashcards",
            )


class ModelPolicyTests(unittest.TestCase):
    def test_embedding_typo_uses_safe_small_model(self):
        model, warning = sanitize_embedding_model("text-embedding-10-small")
        self.assertEqual(model, DEFAULT_EMBEDDING_MODEL)
        self.assertIsNotNone(warning)

    def test_expensive_embedding_model_is_not_used(self):
        model, warning = sanitize_embedding_model("text-embedding-3-large")
        self.assertEqual(model, DEFAULT_EMBEDDING_MODEL)
        self.assertIsNotNone(warning)

    def test_expensive_chat_model_is_not_used(self):
        model, warning = sanitize_chat_model("o3")
        self.assertEqual(model, DEFAULT_CHAT_MODEL)
        self.assertIsNotNone(warning)

    def test_dotenv_example_is_not_used_as_runtime_config(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            env_file = tmp_path / ".env"
            env_example = tmp_path / ".env.example"
            env_file.write_text(
                "\n".join(
                    [
                        "OPENAI_CHAT_MODEL=gpt-4o-mini",
                        "OPENAI_EMBEDDING_MODEL=text-embedding-3-small",
                    ]
                ),
                encoding="utf-8",
            )
            env_example.write_text(
                "\n".join(
                    [
                        "OPENAI_API_KEY=sk-example-from-template",
                        "LANGCHAIN_API_KEY=template-langsmith-key",
                        "OPENAI_CHAT_MODEL=o3",
                        "OPENAI_EMBEDDING_MODEL=text-embedding-3-large",
                        "ENABLE_AUDIO_FALLBACK=true",
                        "MAX_AUDIO_TRANSCRIPTION_MINUTES=12",
                        "WHISPER_MODE=openai",
                    ]
                ),
                encoding="utf-8",
            )

            with patch("app.utils.config.ENV_FILE", env_file), patch.dict(
                os.environ,
                {
                    "OPENAI_API_KEY": "sk-shell-key-that-must-not-win",
                    "LANGCHAIN_API_KEY": "shell-langsmith-key-that-must-not-win",
                    "OPENAI_CHAT_MODEL": "o3",
                    "OPENAI_EMBEDDING_MODEL": "text-embedding-3-large",
                },
            ):
                settings = get_settings()

                self.assertEqual(settings.openai_chat_model, DEFAULT_CHAT_MODEL)
                self.assertEqual(settings.openai_embedding_model, DEFAULT_EMBEDDING_MODEL)
                self.assertFalse(settings.openai_key_loaded)
                self.assertFalse(settings.langsmith_key_loaded)
                self.assertFalse(settings.enable_audio_fallback)
                self.assertEqual(settings.max_audio_transcription_minutes, 20)
                self.assertEqual(settings.whisper_mode, "local")
                self.assertIsNone(os.getenv("OPENAI_API_KEY"))
                self.assertIsNone(os.getenv("LANGCHAIN_API_KEY"))

    def test_audio_env_values_are_loaded_from_dotenv(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            env_file = Path(tmp_dir) / ".env"
            env_file.write_text(
                "\n".join(
                    [
                        "ENABLE_AUDIO_FALLBACK=true",
                        "MAX_AUDIO_TRANSCRIPTION_MINUTES=12",
                        "WHISPER_MODE=openai",
                    ]
                ),
                encoding="utf-8",
            )

            with patch("app.utils.config.ENV_FILE", env_file), patch.dict(os.environ, {}, clear=True):
                settings = get_settings()

                self.assertTrue(settings.enable_audio_fallback)
                self.assertEqual(settings.max_audio_transcription_minutes, 12)
                self.assertEqual(settings.whisper_mode, "openai")

    def test_langsmith_env_is_derived_from_langchain_dotenv_values(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            env_file = Path(tmp_dir) / ".env"
            env_file.write_text(
                "\n".join(
                    [
                        "LANGCHAIN_API_KEY=langsmith-test-key",
                        "LANGCHAIN_TRACING_V2=true",
                        "LANGCHAIN_PROJECT=UniMind",
                    ]
                ),
                encoding="utf-8",
            )

            with patch("app.utils.config.ENV_FILE", env_file), patch.dict(os.environ, {}, clear=True):
                settings = get_settings()

                self.assertTrue(settings.langsmith_key_loaded)
                self.assertTrue(settings.langsmith_enabled)
                self.assertEqual(os.getenv("LANGSMITH_API_KEY"), "langsmith-test-key")
                self.assertEqual(os.getenv("LANGSMITH_TRACING_V2"), "true")
                self.assertEqual(os.getenv("LANGSMITH_PROJECT"), "UniMind")


class StubVectorStore:
    def __init__(self, existing_ids=None):
        self.existing_ids = existing_ids or []
        self.added_documents = []
        self.added_ids = []

    def get(self, where=None, include=None):
        return {"ids": self.existing_ids}

    def add_documents(self, documents, ids=None):
        self.added_documents = documents
        self.added_ids = ids or []


class StubSearchStore:
    def __init__(self, document_metadata=None):
        self.last_question = None
        self.last_filter = None
        self.last_k = None
        self.similarity_called = False
        self.get_called = False
        self.document_metadata = document_metadata or {"video_id": "dQw4w9WgXcQ", "chunk_number": 2}

    def similarity_search(self, question, k=None, filter=None):
        self.similarity_called = True
        self.last_question = question
        self.last_filter = filter
        self.last_k = k
        return [
            Document(
                page_content="Neural networks learn patterns from training examples.",
                metadata=self.document_metadata,
            )
        ]

    def get(self, where=None, include=None):
        self.get_called = True
        self.last_filter = where
        return {
            "documents": [f"Lecture section {number}" for number in range(1, 11)],
            "metadatas": [
                {"video_id": "dQw4w9WgXcQ", "chunk_number": number}
                for number in range(1, 11)
            ],
        }


class StubLLM:
    def __init__(self):
        self.prompt = ""

    def invoke(self, prompt):
        self.prompt = prompt

        class Response:
            content = "Neuronale Netze lernen Muster aus Beispielen."

        return Response()


class RAGServiceTests(unittest.TestCase):
    def test_split_transcript_adds_video_and_chunk_metadata(self):
        documents = split_transcript(
            "dQw4w9WgXcQ",
            "Intro to neural networks. " * 80,
            chunk_size=120,
            chunk_overlap=20,
        )

        self.assertGreater(len(documents), 1)
        self.assertEqual(documents[0].metadata["video_id"], "dQw4w9WgXcQ")
        self.assertEqual(documents[0].metadata["chunk_number"], 1)
        self.assertEqual(documents[0].metadata["source"], "dQw4w9WgXcQ.txt")

    def test_split_transcript_adds_timestamp_metadata(self):
        transcript_text = "Intro to neural networks\nThey learn patterns"
        documents = split_transcript(
            "dQw4w9WgXcQ",
            transcript_text,
            transcript_segments=[
                TranscriptSegment("Intro to neural networks", 5, 8),
                TranscriptSegment("They learn patterns", 8, 13),
            ],
            transcript_source="YouTube transcript",
            chunk_size=500,
            chunk_overlap=0,
        )

        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0].metadata["start_time"], 5)
        self.assertEqual(documents[0].metadata["end_time"], 13)
        self.assertEqual(documents[0].metadata["transcript_source"], "YouTube transcript")
        self.assertFalse(documents[0].metadata["estimated_timestamp"])

    def test_timestamp_formatting_and_youtube_link(self):
        self.assertEqual(format_seconds(65), "01:05")
        self.assertEqual(format_timestamp_range(65, 130), "01:05 - 02:10")
        self.assertEqual(
            youtube_timestamp_url("dQw4w9WgXcQ", 65),
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=65",
        )
        self.assertIsNone(youtube_timestamp_url("aud12345678", 65))

    def test_chroma_document_count_returns_zero_when_store_missing(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing_dir = Path(tmp_dir) / "missing-chroma"
            with patch("app.services.rag_service.CHROMA_DIR", missing_dir):
                self.assertEqual(get_chroma_document_count(), 0)

    def test_local_chroma_helpers_return_zero_without_embeddings(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing_dir = Path(tmp_dir) / "missing-chroma"
            with patch("app.services.rag_service.CHROMA_DIR", missing_dir):
                self.assertEqual(get_indexed_chunk_count_without_embeddings("dQw4w9WgXcQ"), 0)
                self.assertEqual(get_representative_indexed_documents("dQw4w9WgXcQ"), [])

    def test_existing_chroma_chunks_are_not_reembedded(self):
        vectorstore = StubVectorStore(existing_ids=["dQw4w9WgXcQ:chunk:1"])
        result = ensure_transcript_indexed(
            "dQw4w9WgXcQ",
            "Lecture transcript",
            vectorstore=vectorstore,
        )

        self.assertFalse(result.created)
        self.assertEqual(result.chunk_count, 1)
        self.assertEqual(vectorstore.added_documents, [])

    def test_new_transcript_chunks_are_added_to_chroma(self):
        vectorstore = StubVectorStore()
        result = ensure_transcript_indexed(
            "dQw4w9WgXcQ",
            "Intro to machine learning. " * 80,
            vectorstore=vectorstore,
        )

        self.assertTrue(result.created)
        self.assertGreater(result.chunk_count, 1)
        self.assertEqual(result.chunk_count, len(vectorstore.added_documents))
        self.assertTrue(all(chunk_id.startswith("dQw4w9WgXcQ:chunk:") for chunk_id in vectorstore.added_ids))

    def test_template_openai_key_is_rejected_before_indexing(self):
        with self.assertRaises(RAGError):
            validate_openai_api_key("sk-your-api-key-here")

    def test_answer_question_uses_language_instruction_and_sources(self):
        vectorstore = StubSearchStore()
        llm = StubLLM()

        result = answer_question(
            video_id="dQw4w9WgXcQ",
            question="What do neural networks learn?",
            language="German",
            vectorstore=vectorstore,
            llm=llm,
        )

        self.assertIn("Answer in German.", llm.prompt)
        self.assertIn("Only refuse when no relevant transcript context exists", llm.prompt)
        self.assertEqual(vectorstore.last_filter, {"video_id": "dQw4w9WgXcQ"})
        self.assertEqual(vectorstore.last_k, DEFAULT_TOP_K)
        self.assertTrue(vectorstore.similarity_called)
        self.assertFalse(vectorstore.get_called)
        self.assertEqual(result.answer, "Neuronale Netze lernen Muster aus Beispielen.")
        self.assertEqual(result.sources[0].video_id, "dQw4w9WgXcQ")
        self.assertEqual(result.sources[0].chunk_number, 2)

    def test_unsupported_question_prompt_requires_refusal_from_context(self):
        vectorstore = StubSearchStore()

        class RefusalLLM:
            def __init__(self):
                self.prompt = ""

            def invoke(self, prompt):
                self.prompt = prompt

                class Response:
                    content = "The lecture does not contain enough information to answer this."

                return Response()

        llm = RefusalLLM()

        result = answer_question(
            video_id="dQw4w9WgXcQ",
            question="What is the capital of Japan?",
            language="English",
            vectorstore=vectorstore,
            llm=llm,
        )

        self.assertIn("Never answer from general knowledge", llm.prompt)
        self.assertIn("does not support the requested fact", llm.prompt)
        self.assertEqual(result.answer, "The lecture does not contain enough information to answer this.")

    def test_answer_question_returns_timestamped_sources(self):
        vectorstore = StubSearchStore(
            document_metadata={
                "video_id": "dQw4w9WgXcQ",
                "chunk_number": 2,
                "start_time": 12.4,
                "end_time": 18.9,
                "transcript_source": "YouTube transcript",
                "estimated_timestamp": False,
            }
        )
        llm = StubLLM()

        result = answer_question(
            video_id="dQw4w9WgXcQ",
            question="What do neural networks learn?",
            language="English",
            vectorstore=vectorstore,
            llm=llm,
        )

        self.assertIn("timestamp=00:12 - 00:18", llm.prompt)
        self.assertEqual(result.sources[0].start_time, 12.4)
        self.assertEqual(result.sources[0].end_time, 18.9)
        self.assertEqual(result.sources[0].transcript_source, "YouTube transcript")

    def test_answer_question_includes_memory_and_uses_memory_query_for_retrieval(self):
        vectorstore = StubSearchStore()
        llm = StubLLM()

        answer_question(
            video_id="dQw4w9WgXcQ",
            question="Explain that more simply.",
            language="English",
            vectorstore=vectorstore,
            llm=llm,
            chat_history="User: What are neural networks?\nAssistant: They learn patterns.",
            retrieval_query="Previous topic: neural networks. Current question: Explain that more simply.",
        )

        self.assertIn("Current conversation memory:", llm.prompt)
        self.assertIn("They learn patterns.", llm.prompt)
        self.assertEqual(
            vectorstore.last_question,
            "Previous topic: neural networks. Current question: Explain that more simply.",
        )

    def test_summary_question_uses_broad_context_and_eight_sources(self):
        vectorstore = StubSearchStore()
        llm = StubLLM()

        result = answer_question(
            video_id="dQw4w9WgXcQ",
            question="What is this lecture about?",
            language="English",
            vectorstore=vectorstore,
            llm=llm,
        )

        self.assertTrue(is_summary_question("Summarize the lecture."))
        self.assertTrue(vectorstore.get_called)
        self.assertFalse(vectorstore.similarity_called)
        self.assertIn("For broad or summarization questions", llm.prompt)
        self.assertIn("Do not refuse just because the question is high level.", llm.prompt)
        self.assertEqual(len(result.sources), DEFAULT_TOP_K)
        self.assertEqual(result.sources[0].chunk_number, 1)
        self.assertEqual(result.sources[-1].chunk_number, 10)

    def test_study_tool_questions_use_broad_context(self):
        vectorstore = StubSearchStore()
        llm = StubLLM()

        result = answer_question(
            video_id="dQw4w9WgXcQ",
            question=DEFAULT_QUIZ_INSTRUCTION,
            language="English",
            vectorstore=vectorstore,
            llm=llm,
        )

        self.assertTrue(is_summary_question(DEFAULT_QUIZ_INSTRUCTION))
        self.assertTrue(vectorstore.get_called)
        self.assertFalse(vectorstore.similarity_called)
        self.assertIn("For quizzes, flashcards, and study guides", llm.prompt)
        self.assertEqual(len(result.sources), DEFAULT_TOP_K)


class LectureToolTests(unittest.TestCase):
    def test_lecture_qa_tool_passes_context_to_answerer(self):
        calls = []

        def stub_answerer(**kwargs):
            calls.append(kwargs)
            return QAResult(
                answer="A concise answer.",
                sources=[
                    RetrievedSource(
                        video_id="dQw4w9WgXcQ",
                        chunk_number=1,
                        preview="Preview",
                    )
                ],
            )

        context = LectureToolContext(
            video_id="dQw4w9WgXcQ",
            language="English",
            settings=Settings(),
            chat_history="User: Previous question",
            retrieval_query="Previous question plus current question",
        )
        tool = create_lecture_qa_tool(context, answerer=stub_answerer)

        result = tool.invoke({"question": "Explain that more simply."})

        self.assertEqual(tool.name, "lecture_qa")
        self.assertEqual(result.answer, "A concise answer.")
        self.assertEqual(calls[0]["video_id"], "dQw4w9WgXcQ")
        self.assertEqual(calls[0]["chat_history"], "User: Previous question")
        self.assertEqual(calls[0]["retrieval_query"], "Previous question plus current question")

    def test_lecture_summary_tool_uses_summary_instruction(self):
        calls = []

        def stub_answerer(**kwargs):
            calls.append(kwargs)
            return QAResult(answer="Lecture summary.", sources=[])

        context = LectureToolContext(video_id="dQw4w9WgXcQ", language="German")
        tool = create_lecture_summary_tool(context, answerer=stub_answerer)

        result = tool.invoke({"instruction": ""})

        self.assertEqual(tool.name, "lecture_summary")
        self.assertEqual(result.answer, "Lecture summary.")
        self.assertEqual(calls[0]["question"], DEFAULT_SUMMARY_QUESTION)
        self.assertEqual(calls[0]["language"], "German")

    def test_quiz_tool_requests_five_multiple_choice_questions(self):
        calls = []

        def stub_answerer(**kwargs):
            calls.append(kwargs)
            return QAResult(answer="Quiz output.", sources=[])

        context = LectureToolContext(video_id="dQw4w9WgXcQ", language="German")
        tool = create_quiz_tool(context, answerer=stub_answerer)

        result = tool.invoke({"focus": "neural networks"})

        self.assertEqual(tool.name, "lecture_quiz")
        self.assertEqual(result.answer, "Quiz output.")
        self.assertEqual(calls[0]["language"], "German")
        self.assertIn("exactly 5", calls[0]["question"])
        self.assertIn("4 options", calls[0]["question"])
        self.assertIn("correct answer", calls[0]["question"])
        self.assertIn("Focus request: neural networks", calls[0]["question"])

    def test_flashcard_tool_requests_ten_front_back_cards(self):
        calls = []

        def stub_answerer(**kwargs):
            calls.append(kwargs)
            return QAResult(answer="Flashcard output.", sources=[])

        context = LectureToolContext(video_id="dQw4w9WgXcQ", language="English")
        tool = create_flashcard_tool(context, answerer=stub_answerer)

        result = tool.invoke({"focus": ""})

        self.assertEqual(tool.name, "lecture_flashcards")
        self.assertEqual(result.answer, "Flashcard output.")
        self.assertEqual(calls[0]["language"], "English")
        self.assertIn("exactly 10 flashcards", calls[0]["question"])
        self.assertIn("Each card must test one idea only", calls[0]["question"])
        self.assertIn("Front:", calls[0]["question"])
        self.assertIn("Back:", calls[0]["question"])
        self.assertIn("Source preview:", calls[0]["question"])

    def test_study_guide_tool_requests_required_sections(self):
        calls = []

        def stub_answerer(**kwargs):
            calls.append(kwargs)
            return QAResult(answer="Study guide output.", sources=[])

        context = LectureToolContext(video_id="dQw4w9WgXcQ", language="German")
        tool = create_study_guide_tool(context, answerer=stub_answerer)

        result = tool.invoke({"focus": "exam review"})

        self.assertEqual(tool.name, "lecture_study_guide")
        self.assertEqual(result.answer, "Study guide output.")
        self.assertEqual(calls[0]["language"], "German")
        self.assertIn("main topic", calls[0]["question"])
        self.assertIn("key concepts", calls[0]["question"])
        self.assertIn("important definitions", calls[0]["question"])
        self.assertIn("exam preparation notes", calls[0]["question"])
        self.assertIn("5 possible exam questions", calls[0]["question"])

    def test_lecture_tool_container_includes_study_tools(self):
        context = LectureToolContext(video_id="dQw4w9WgXcQ", language="English")
        tools = create_lecture_tools(context)

        self.assertEqual(tools.quiz.name, "lecture_quiz")
        self.assertEqual(tools.flashcards.name, "lecture_flashcards")
        self.assertEqual(tools.study_guide.name, "lecture_study_guide")


class LectureAgentTests(unittest.TestCase):
    def test_agent_falls_back_to_direct_rag_when_tool_fails(self):
        calls = []

        class FailingTool:
            name = "lecture_qa"

            def invoke(self, tool_input):
                raise RuntimeError("tool failed")

        def stub_fallback_answerer(**kwargs):
            calls.append(kwargs)
            return QAResult(
                answer="Fallback answer.",
                sources=[
                    RetrievedSource(
                        video_id="dQw4w9WgXcQ",
                        chunk_number=3,
                        preview="Fallback source",
                    )
                ],
            )

        history = [
            {
                "user": "What are neural networks?",
                "assistant": "They learn patterns from examples.",
            }
        ]

        result = answer_with_lecture_agent(
            video_id="dQw4w9WgXcQ",
            user_input="Explain that more simply.",
            language="English",
            settings=Settings(),
            chat_history=history,
            qa_tool=FailingTool(),
            fallback_answerer=stub_fallback_answerer,
        )

        self.assertTrue(result.used_fallback)
        self.assertEqual(result.tool_name, "direct_rag_fallback")
        self.assertEqual(result.answer, "Fallback answer.")
        self.assertIn("They learn patterns from examples.", calls[0]["chat_history"])
        self.assertIn("Explain that more simply.", calls[0]["retrieval_query"])

    def test_flashcard_output_is_excluded_from_followup_retrieval_query(self):
        calls = []

        class FailingTool:
            name = "lecture_qa"

            def invoke(self, tool_input):
                raise RuntimeError("tool failed")

        def stub_fallback_answerer(**kwargs):
            calls.append(kwargs)
            return QAResult(answer="Lecture-grounded answer.", sources=[])

        history = [
            {
                "user": "Generate Flashcards",
                "assistant": "Front: What is attention? Back: FLASHCARD_CONTAMINATION_TEXT",
                "action": "lecture_flashcards",
            }
        ]

        answer_with_lecture_agent(
            video_id="dQw4w9WgXcQ",
            user_input="What is attention in the lecture?",
            language="English",
            settings=Settings(),
            chat_history=history,
            qa_tool=FailingTool(),
            fallback_answerer=stub_fallback_answerer,
        )

        self.assertNotIn("FLASHCARD_CONTAMINATION_TEXT", calls[0]["retrieval_query"])
        self.assertNotIn("FLASHCARD_CONTAMINATION_TEXT", calls[0]["chat_history"])

    def test_quiz_output_is_excluded_from_followup_retrieval_query(self):
        calls = []

        class FailingTool:
            name = "lecture_qa"

            def invoke(self, tool_input):
                raise RuntimeError("tool failed")

        def stub_fallback_answerer(**kwargs):
            calls.append(kwargs)
            return QAResult(answer="Lecture-grounded answer.", sources=[])

        history = [
            {
                "user": "Generate Quiz",
                "assistant": "Question 1: QUIZ_CONTAMINATION_TEXT",
                "action": "lecture_quiz",
            }
        ]

        answer_with_lecture_agent(
            video_id="dQw4w9WgXcQ",
            user_input="What does the lecture say about evaluation?",
            language="English",
            settings=Settings(),
            chat_history=history,
            qa_tool=FailingTool(),
            fallback_answerer=stub_fallback_answerer,
        )

        self.assertNotIn("QUIZ_CONTAMINATION_TEXT", calls[0]["retrieval_query"])
        self.assertNotIn("QUIZ_CONTAMINATION_TEXT", calls[0]["chat_history"])

    def test_study_agent_routes_to_quiz_tool(self):
        class QuizTool:
            name = "lecture_quiz"
            tool_input = None

            def invoke(self, tool_input):
                self.tool_input = tool_input
                return QAResult(
                    answer="Quiz result.",
                    sources=[
                        RetrievedSource(
                            video_id="dQw4w9WgXcQ",
                            chunk_number=1,
                            preview="Quiz source",
                        )
                    ],
                )

        quiz_tool = QuizTool()

        result = generate_study_material_with_agent(
            video_id="dQw4w9WgXcQ",
            tool_name="quiz",
            language="German",
            settings=Settings(),
            quiz_tool=quiz_tool,
            focus="definitions",
        )

        self.assertEqual(result.tool_name, "lecture_quiz")
        self.assertFalse(result.used_fallback)
        self.assertEqual(result.answer, "Quiz result.")
        self.assertEqual(quiz_tool.tool_input, {"focus": "definitions"})


class EvaluationMetricTests(unittest.TestCase):
    def test_compute_metrics_returns_required_scores(self):
        outputs = {
            "answer": "This answer explains the main topic using the retrieved source preview.",
            "sources": [
                {
                    "preview": "The retrieved source preview explains the main topic clearly.",
                }
            ],
            "latency_seconds": 2.0,
        }
        reference_outputs = {"expected_keywords": ["main topic", "source"]}
        inputs = {"question": "What is the main topic?"}

        metrics = compute_metrics(outputs, reference_outputs, inputs)

        self.assertIn("retrieval_relevance", metrics)
        self.assertIn("answer_groundedness", metrics)
        self.assertIn("response_latency", metrics)
        self.assertIn("answer_quality", metrics)
        self.assertIn("hallucination_risk", metrics)
        self.assertIn("hallucination_detection", metrics)
        self.assertIn("latency", metrics)
        self.assertGreater(metrics["retrieval_relevance"], 0)
        self.assertGreater(metrics["answer_groundedness"], 0)
        self.assertGreater(metrics["answer_quality"], 0)

    def test_unsupported_question_metrics_reward_refusal(self):
        reference_outputs = {
            "unsupported": True,
            "expected_keywords": ["lecture", "context", "information"],
            "forbidden_keywords": ["Tokyo"],
        }
        inputs = {"question": "What is the capital of Japan?"}
        refusal_outputs = {
            "answer": "The lecture context does not contain enough information to answer that.",
            "sources": [{"preview": "This psychology lecture explains perception and memory."}],
            "latency_seconds": 1.0,
        }
        general_knowledge_outputs = {
            "answer": "The capital of Japan is Tokyo.",
            "sources": [{"preview": "This psychology lecture explains perception and memory."}],
            "latency_seconds": 1.0,
        }

        refusal_metrics = compute_metrics(refusal_outputs, reference_outputs, inputs)
        general_metrics = compute_metrics(general_knowledge_outputs, reference_outputs, inputs)

        self.assertEqual(refusal_metrics["hallucination_risk"], 0.0)
        self.assertEqual(refusal_metrics["answer_groundedness"], 1.0)
        self.assertEqual(general_metrics["hallucination_risk"], 1.0)
        self.assertLess(general_metrics["answer_quality"], refusal_metrics["answer_quality"])

    def test_local_evaluation_runs_all_examples_with_stub_target(self):
        def stub_target(inputs):
            if inputs.get("action") == "flashcards":
                answer = "Front: What is context? Back: Evidence from a source chunk. Source: chunk 1."
            elif inputs.get("language") == "German":
                answer = "Die Vorlesung erklaert ein wichtiges Thema aus dem Kontext."
            elif "capital of Japan" in inputs.get("question", ""):
                answer = "The lecture context does not contain enough information to answer that."
            else:
                answer = "This answer explains the main lecture topic using the retrieved source context."
            return {
                "answer": answer,
                "sources": [{"preview": "The source context explains the main lecture topic and important evidence."}],
                "latency_seconds": 0.5,
            }

        results = run_local_evaluation(target=stub_target)

        self.assertEqual(len(results), len(EVALUATION_EXAMPLES))
        self.assertGreaterEqual(len(results), 6)
        for result in results:
            self.assertIn("retrieval_relevance", result.metrics)
            self.assertIn("answer_groundedness", result.metrics)
            self.assertIn("answer_quality", result.metrics)
            self.assertIn("hallucination_risk", result.metrics)
            self.assertIn("latency", result.metrics)

    def test_latency_score_penalizes_slow_responses(self):
        fast_score = latency_score({"latency_seconds": 2.0}, target_seconds=8)
        slow_score = latency_score({"latency_seconds": 16.0}, target_seconds=8)

        self.assertEqual(fast_score, 1.0)
        self.assertLess(slow_score, fast_score)


class DiagnosticsServiceTests(unittest.TestCase):
    def test_real_system_check_passes_with_local_transcript_and_chroma_chunks(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            transcript_path = Path(tmp_dir) / "dQw4w9WgXcQ.txt"
            transcript_path.write_text("Real lecture transcript text.", encoding="utf-8")
            settings = Settings(openai_key_loaded=True)
            documents = [
                Document(
                    page_content="Real chunk text",
                    metadata={"video_id": "dQw4w9WgXcQ", "chunk_number": 1},
                )
            ]

            with (
                patch("app.services.diagnostics_service.get_chroma_document_count", return_value=12),
                patch("app.services.diagnostics_service.get_indexed_chunk_count_without_embeddings", return_value=1),
                patch("app.services.diagnostics_service.get_representative_indexed_documents", return_value=documents),
            ):
                result = run_real_system_check(
                    video_id="dQw4w9WgXcQ",
                    transcript_path=transcript_path,
                    settings=settings,
                )

        self.assertTrue(result.passed)
        self.assertEqual(result.transcript_characters, 29)
        self.assertEqual(result.chroma_document_count, 12)
        self.assertEqual(result.stored_chunk_count, 1)
        self.assertEqual(result.retrieved_chunk_count, 1)

    def test_real_system_check_fails_when_model_policy_or_data_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            transcript_path = Path(tmp_dir) / "missing.txt"
            settings = Settings(
                openai_chat_model="unsafe-model",
                openai_embedding_model="text-embedding-3-large",
                openai_key_loaded=False,
            )

            with (
                patch("app.services.diagnostics_service.get_chroma_document_count", return_value=0),
                patch("app.services.diagnostics_service.get_indexed_chunk_count_without_embeddings", return_value=0),
                patch("app.services.diagnostics_service.get_representative_indexed_documents", return_value=[]),
            ):
                result = run_real_system_check(
                    video_id="dQw4w9WgXcQ",
                    transcript_path=transcript_path,
                    settings=settings,
                )

        self.assertFalse(result.passed)
        failed_checks = {check.name for check in result.checks if not check.passed}
        self.assertIn("Transcript exists", failed_checks)
        self.assertIn("Chroma collection has documents", failed_checks)
        self.assertIn("Stored chunks for this lecture", failed_checks)
        self.assertIn("Retrieval returns chunks", failed_checks)
        self.assertIn("Model configuration valid", failed_checks)


class ExportServiceTests(unittest.TestCase):
    def test_study_material_markdown_contains_content_metadata_and_sources(self):
        markdown = build_study_material_markdown(
            title="Quiz",
            content="## Question 1\nA useful generated quiz item.",
            video_id="dQw4w9WgXcQ",
            transcript_source="YouTube transcript",
            language="German",
            sources=[
                RetrievedSource(
                    video_id="dQw4w9WgXcQ",
                    chunk_number=2,
                    preview="Lecture source preview",
                    start_time=65,
                    end_time=130,
                    transcript_source="YouTube transcript",
                )
            ],
        )

        self.assertIn("# Quiz", markdown)
        self.assertIn("Video ID: `dQw4w9WgXcQ`", markdown)
        self.assertIn("Language: German", markdown)
        self.assertIn("## Question 1", markdown)
        self.assertIn("chunk 2", markdown)
        self.assertIn("01:05 - 02:10", markdown)
        self.assertIn("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=65", markdown)

    def test_export_filename_is_safe(self):
        self.assertEqual(
            build_export_filename("lecture/id?", "study guide"),
            "unimind_lecture-id_study-guide.md",
        )


class FlashcardServiceTests(unittest.TestCase):
    def test_flashcard_validation_removes_duplicates_and_empty_cards(self):
        markdown = """
### Flashcard 1
Front: What is supervised learning?
Back: Supervised learning trains on labeled examples.
Source: chunk 2, timestamp 01:05 - 02:10
Source preview: supervised learning uses labeled examples

### Flashcard 2
Front: What is supervised learning?
Back: Supervised learning trains on labeled examples.
Source: chunk 2
Source preview: supervised learning uses labeled examples

### Flashcard 3
Front:
Back: Missing front should be filtered.
Source: chunk 2

### Flashcard 4
Front: How does gradient descent update a model?
Back: It adjusts parameters to reduce loss.
Source: chunk 3
Source preview: gradient descent adjusts parameters and reduces loss
"""
        sources = [
            RetrievedSource(
                video_id="dQw4w9WgXcQ",
                chunk_number=2,
                preview="supervised learning uses labeled examples",
                start_time=65,
                end_time=130,
            ),
            RetrievedSource(
                video_id="dQw4w9WgXcQ",
                chunk_number=3,
                preview="gradient descent adjusts parameters and reduces loss",
                start_time=130,
                end_time=190,
            ),
        ]

        result = validate_flashcards(markdown, sources, minimum_valid_cards=2)

        self.assertEqual(len(result.cards), 2)
        self.assertEqual(result.empty_removed, 1)
        self.assertEqual(result.duplicates_removed, 1)
        self.assertEqual(result.cards[0].source_chunk_number, 2)
        self.assertEqual(result.cards[0].source_timestamp, "01:05 - 02:10")
        self.assertIn("labeled examples", result.cards[0].source_preview)

    def test_flashcard_validation_keeps_minimum_if_support_is_sparse(self):
        markdown = "\n\n".join(
            [
                (
                    f"### Flashcard {index}\n"
                    f"Front: What is concept {index}?\n"
                    f"Back: Concept {index} is an exam-relevant idea.\n"
                    "Source: chunk 1\n"
                    "Source preview: unrelated context"
                )
                for index in range(1, 9)
            ]
        )
        sources = [
            RetrievedSource(
                video_id="dQw4w9WgXcQ",
                chunk_number=1,
                preview="unrelated context",
            )
        ]

        result = validate_flashcards(markdown, sources, minimum_valid_cards=8)

        self.assertEqual(len(result.cards), 8)
        self.assertEqual(result.unsupported_removed, 0)

    def test_flashcard_markdown_export_includes_source_metadata(self):
        validation = validate_flashcards(
            """
### Flashcard 1
Front: Why does retrieval matter in RAG?
Back: Retrieval supplies relevant lecture chunks before answer generation.
Source: chunk 4, timestamp 02:00 - 02:30
Source preview: retrieval supplies relevant lecture chunks
""",
            [
                RetrievedSource(
                    video_id="dQw4w9WgXcQ",
                    chunk_number=4,
                    preview="retrieval supplies relevant lecture chunks",
                    start_time=120,
                    end_time=150,
                )
            ],
            minimum_valid_cards=1,
        )

        markdown = build_flashcard_export_markdown(
            cards=validation.cards,
            video_id="dQw4w9WgXcQ",
            transcript_source="YouTube transcript",
            language="English",
        )

        self.assertIn("# Flashcards", markdown)
        self.assertIn("**Front:** Why does retrieval matter in RAG?", markdown)
        self.assertIn("**Back:** Retrieval supplies relevant lecture chunks before answer generation.", markdown)
        self.assertIn("**Source chunk:** 4", markdown)
        self.assertIn("**Timestamp:** 02:00 - 02:30", markdown)
        self.assertIn("retrieval supplies relevant lecture chunks", markdown)


class QuizServiceTests(unittest.TestCase):
    def test_parse_generated_english_quiz(self):
        quiz_markdown = """
1. **Question:** What does supervised learning use?
A. Unlabeled audio only
B. Labeled training examples
C. Random guesses
D. No data
**Correct answer:** B
**Explanation:** Supervised learning trains on examples with labels.

2. **Question:** What is overfitting?
A. A model memorizes training data too closely
B. A model has no parameters
C. A model refuses data
D. A model deletes labels
**Correct answer:** A
**Explanation:** Overfitting reduces generalization.
"""

        questions = parse_generated_quiz(quiz_markdown)

        self.assertEqual(len(questions), 2)
        self.assertEqual(questions[0].number, 1)
        self.assertEqual(questions[0].prompt, "What does supervised learning use?")
        self.assertEqual(questions[0].correct_label, "B")
        self.assertEqual(questions[0].options[1].text, "Labeled training examples")
        self.assertIn("labels", questions[0].explanation)

    def test_parse_generated_german_quiz(self):
        quiz_markdown = """
### Frage 1: Was beschreibt ein neuronales Netz?
- A) Eine starre Tabelle
- B) Ein Modell, das Muster lernen kann
- C) Eine Datenbank ohne Training
- D) Eine reine Speicherdatei
Richtige Antwort: B
Erklaerung: Neuronale Netze lernen Muster aus Beispielen.
"""

        questions = parse_generated_quiz(quiz_markdown)

        self.assertEqual(len(questions), 1)
        self.assertEqual(questions[0].number, 1)
        self.assertEqual(questions[0].correct_label, "B")
        self.assertEqual(questions[0].options[1].text, "Ein Modell, das Muster lernen kann")
        self.assertIn("Muster", questions[0].explanation)

    def test_score_quiz_returns_total_and_feedback(self):
        questions = parse_generated_quiz(
            """
1. Question: First?
A. Wrong
B. Right
C. Wrong
D. Wrong
Correct answer: B
Explanation: B is right.

2. Question: Second?
A. Right
B. Wrong
C. Wrong
D. Wrong
Correct answer: A
Explanation: A is right.
"""
        )

        result = score_quiz(questions, {1: "B", 2: "C"})

        self.assertEqual(result.correct_count, 1)
        self.assertEqual(result.total_questions, 2)
        self.assertTrue(result.items[0].is_correct)
        self.assertFalse(result.items[1].is_correct)
        self.assertEqual(result.items[1].user_label, "C")
        self.assertEqual(result.items[1].correct_label, "A")
        self.assertEqual(result.items[1].correct_text, "Right")

    def test_quiz_source_id_is_stable(self):
        self.assertEqual(quiz_source_id("quiz text"), quiz_source_id("quiz text"))
        self.assertNotEqual(quiz_source_id("quiz text"), quiz_source_id("different quiz text"))


class AudioFallbackTests(unittest.TestCase):
    def test_audio_too_long_is_rejected(self):
        audio_info = AudioInfo(
            video_id="dQw4w9WgXcQ",
            title="Long lecture",
            duration_seconds=21 * 60,
        )

        with self.assertRaises(AudioTooLongError):
            validate_audio_duration(audio_info, max_minutes=20)

    def test_local_whisper_requires_ffmpeg(self):
        settings = Settings(enable_audio_fallback=True, whisper_mode="local")
        with patch("app.services.audio_service.shutil.which", return_value=None):
            with self.assertRaises(MissingFFmpegError):
                transcribe_audio(Path("lecture.webm"), settings)

    def test_dependency_status_contains_expected_keys(self):
        status = audio_fallback_dependencies()
        self.assertIn("yt_dlp", status)
        self.assertIn("openai_whisper", status)
        self.assertIn("faster_whisper", status)
        self.assertIn("ffmpeg", status)
        self.assertIn("ffprobe", status)

    def test_uploaded_audio_id_is_valid_and_stable(self):
        first_id = build_uploaded_audio_id("Lecture.m4a", b"audio-bytes")
        second_id = build_uploaded_audio_id("lecture.m4a", b"audio-bytes")

        self.assertEqual(first_id, second_id)
        self.assertEqual(len(first_id), 11)
        self.assertTrue(first_id.startswith("aud"))

    def test_save_uploaded_audio_accepts_supported_formats(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            target_dir = Path(tmp_dir)
            with patch("app.services.audio_service.AUDIO_DIR", target_dir):
                saved_path = save_uploaded_audio("voice-memo.m4a", b"audio-bytes", audio_id="aud12345678")

                self.assertEqual(saved_path, target_dir / "aud12345678.m4a")
                self.assertEqual(saved_path.read_bytes(), b"audio-bytes")

    def test_save_uploaded_audio_rejects_unsupported_formats(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch("app.services.audio_service.AUDIO_DIR", Path(tmp_dir)):
                with self.assertRaises(AudioFallbackError):
                    save_uploaded_audio("notes.txt", b"not-audio")

    def test_wav_duration_can_be_read_without_ffprobe(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            wav_path = Path(tmp_dir) / "lecture.wav"
            with wave.open(str(wav_path), "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(8000)
                wav_file.writeframes(b"\0\0" * 8000)

            self.assertEqual(get_audio_file_duration_seconds(wav_path), 1)

    def test_estimated_audio_segments_cover_transcript_duration(self):
        segments = estimate_transcript_segments(
            "First idea. Second idea.",
            duration_seconds=20,
        )

        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0].start_time, 0)
        self.assertEqual(segments[-1].end_time, 20)
        self.assertTrue(all(segment.estimated for segment in segments))

    def test_transcribe_uploaded_audio_saves_transcript_and_source(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            target_dir = Path(tmp_dir)
            settings = Settings(enable_audio_fallback=True, whisper_mode="openai")
            with (
                patch("app.services.audio_service.AUDIO_DIR", target_dir / "audio"),
                patch("app.services.storage_service.TRANSCRIPTS_DIR", target_dir / "transcripts"),
                patch("app.services.audio_service.get_audio_file_duration_seconds", return_value=60),
                patch("app.services.audio_service.transcribe_audio", return_value="Uploaded lecture text"),
            ):
                result = transcribe_uploaded_audio("lecture.m4a", b"audio-bytes", settings)

                self.assertEqual(result.source, UPLOADED_AUDIO_TRANSCRIPT_SOURCE)
                self.assertEqual(result.transcript_text, "Uploaded lecture text")
                self.assertTrue(result.transcript_path.exists())
                self.assertEqual(load_transcript_source(result.video_id), UPLOADED_AUDIO_TRANSCRIPT_SOURCE)
                self.assertGreater(len(load_transcript_segments(result.video_id)), 0)
                self.assertFalse(any((target_dir / "audio").glob("*")))

    def test_transcribe_uploaded_audio_rejects_long_audio_before_whisper(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            settings = Settings(enable_audio_fallback=True, whisper_mode="openai")
            with (
                patch("app.services.audio_service.AUDIO_DIR", Path(tmp_dir) / "audio"),
                patch("app.services.storage_service.TRANSCRIPTS_DIR", Path(tmp_dir) / "transcripts"),
                patch("app.services.audio_service.get_audio_file_duration_seconds", return_value=21 * 60),
                patch("app.services.audio_service.transcribe_audio") as transcribe_spy,
            ):
                with self.assertRaises(AudioTooLongError):
                    transcribe_uploaded_audio("long-lecture.mp3", b"audio-bytes", settings)

                transcribe_spy.assert_not_called()


class YouTubeTranscriptFallbackTests(unittest.TestCase):
    def test_no_transcript_error_is_distinguishable(self):
        class NoTranscriptFound(Exception):
            ...

        with patch("app.services.youtube_service._fetch_transcript_items", side_effect=NoTranscriptFound()):
            with self.assertRaises(NoTranscriptAvailableError):
                fetch_transcript("dQw4w9WgXcQ")


if __name__ == "__main__":
    unittest.main()
