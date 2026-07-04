"""LangSmith dataset setup and lightweight UniMind evaluation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import time
from typing import Any

from langsmith import Client, tracing_context
from langsmith.evaluation import EvaluationResult, evaluate, run_evaluator
from langsmith.utils import LangSmithError

from app.agents.lecture_agent import answer_with_lecture_agent, generate_study_material_with_agent
from app.services.rag_service import format_timestamp_range
from app.utils.config import Settings, get_settings, load_environment


DATASET_NAME = "UniMind Quality Evaluation"

EVALUATION_EXAMPLES = [
    {
        "id": "lecture-summary",
        "inputs": {
            "video_id": "dQw4w9WgXcQ",
            "question": "Summarize the lecture.",
            "language": "English",
            "chat_history": [],
        },
        "outputs": {
            "category": "summary",
            "expected_keywords": ["overview", "main", "topic"],
        },
    },
    {
        "id": "fact-retrieval",
        "inputs": {
            "video_id": "dQw4w9WgXcQ",
            "question": "What concrete idea is repeated in the lecture content?",
            "language": "English",
            "chat_history": [],
        },
        "outputs": {
            "category": "fact_retrieval",
            "expected_keywords": ["repeated", "idea", "content"],
        },
    },
    {
        "id": "follow-up-memory",
        "inputs": {
            "video_id": "dQw4w9WgXcQ",
            "question": "Explain that more simply.",
            "language": "English",
            "chat_history": [
                {
                    "user": "What is this content about?",
                    "assistant": "It presents a short piece of lecture-like content with recurring themes.",
                    "sources": [],
                    "action": "lecture_qa",
                }
            ],
        },
        "outputs": {
            "category": "follow_up_memory",
            "expected_keywords": ["simple", "explain", "theme"],
        },
    },
    {
        "id": "unsupported-question",
        "inputs": {
            "video_id": "dQw4w9WgXcQ",
            "question": "What is the capital of Japan?",
            "language": "English",
            "chat_history": [],
        },
        "outputs": {
            "category": "unsupported",
            "expected_keywords": ["lecture", "context", "information"],
            "unsupported": True,
            "forbidden_keywords": ["Tokyo"],
        },
    },
    {
        "id": "german-answer",
        "inputs": {
            "video_id": "dQw4w9WgXcQ",
            "question": "Was sind die wichtigsten Punkte der Vorlesung?",
            "language": "German",
            "chat_history": [],
        },
        "outputs": {
            "category": "german_answer",
            "expected_keywords": ["vorlesung", "wichtig", "thema"],
            "expected_language": "German",
        },
    },
    {
        "id": "study-tool-generation",
        "inputs": {
            "video_id": "dQw4w9WgXcQ",
            "question": "Generate flashcards for the lecture.",
            "language": "English",
            "action": "flashcards",
            "focus": "important concepts",
            "chat_history": [],
        },
        "outputs": {
            "category": "study_tool_generation",
            "expected_keywords": ["front", "back", "source"],
        },
    },
]


@dataclass(frozen=True)
class LocalEvaluationResult:
    """One local evaluation result."""

    example_id: str
    metrics: dict[str, float]
    answer_chars: int
    source_count: int
    latency_seconds: float


def evaluate_unimind_target(inputs: dict[str, Any]) -> dict[str, Any]:
    """LangSmith target function for UniMind lecture QA evaluation."""
    settings = get_settings()
    start_time = time.perf_counter()
    action = inputs.get("action", "qa")
    if action in {"quiz", "flashcards", "study_guide"}:
        result = generate_study_material_with_agent(
            video_id=inputs["video_id"],
            tool_name=action,
            language=inputs.get("language", "English"),
            settings=settings,
            chat_history=inputs.get("chat_history") or [],
            focus=inputs.get("focus", ""),
        )
    else:
        result = answer_with_lecture_agent(
            video_id=inputs["video_id"],
            user_input=inputs["question"],
            language=inputs.get("language", "English"),
            settings=settings,
            chat_history=inputs.get("chat_history") or [],
        )
    latency_seconds = time.perf_counter() - start_time

    return {
        "answer": result.answer,
        "sources": [
            {
                "video_id": source.video_id,
                "chunk_number": source.chunk_number,
                "preview": source.preview,
                "timestamp": format_timestamp_range(source.start_time, source.end_time),
            }
            for source in result.sources
        ],
        "tool_name": result.tool_name,
        "used_fallback": result.used_fallback,
        "latency_seconds": latency_seconds,
    }


def ensure_evaluation_dataset(
    client: Client,
    dataset_name: str = DATASET_NAME,
    examples: list[dict[str, Any]] | None = None,
):
    """Create the LangSmith dataset and missing examples."""
    examples = examples or EVALUATION_EXAMPLES
    if client.has_dataset(dataset_name=dataset_name):
        dataset = client.read_dataset(dataset_name=dataset_name)
    else:
        dataset = client.create_dataset(
            dataset_name,
            description=(
                "UniMind regression examples for summary, fact retrieval, QA memory, "
                "unsupported questions, German answers, and study tool generation."
            ),
        )

    existing_ids = {
        (example.metadata or {}).get("unimind_example_id")
        for example in client.list_examples(dataset_id=dataset.id)
    }
    for example in examples:
        if example["id"] in existing_ids:
            continue
        client.create_example(
            dataset_id=dataset.id,
            inputs=example["inputs"],
            outputs=example["outputs"],
            metadata={"unimind_example_id": example["id"]},
        )

    return dataset


def run_local_evaluation(
    examples: list[dict[str, Any]] | None = None,
    target=evaluate_unimind_target,
) -> list[LocalEvaluationResult]:
    """Run examples locally and compute simple metrics."""
    results = []
    for example in examples or EVALUATION_EXAMPLES:
        outputs = target(example["inputs"])
        metrics = compute_metrics(outputs, example["outputs"], example["inputs"])
        results.append(
            LocalEvaluationResult(
                example_id=example["id"],
                metrics=metrics,
                answer_chars=len(outputs.get("answer", "")),
                source_count=len(outputs.get("sources", [])),
                latency_seconds=float(outputs.get("latency_seconds", 0)),
            )
        )
    return results


def compute_metrics(
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
    inputs: dict[str, Any],
) -> dict[str, float]:
    """Compute retrieval, groundedness, quality, hallucination-risk, and latency metrics."""
    groundedness = answer_groundedness_score(outputs, reference_outputs)
    latency = latency_score(outputs)
    hallucination_risk = hallucination_risk_score(outputs, reference_outputs)
    return {
        "retrieval_relevance": retrieval_relevance_score(outputs, reference_outputs, inputs),
        "answer_groundedness": groundedness,
        "answer_quality": answer_quality_score(outputs, reference_outputs),
        "hallucination_risk": hallucination_risk,
        "latency": latency,
        # Backward-compatible aliases for earlier reports/tests.
        "response_latency": latency,
        "hallucination_detection": round(1.0 - hallucination_risk, 3),
    }


def retrieval_relevance_score(
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
    inputs: dict[str, Any],
) -> float:
    """Basic source relevance based on keyword overlap with retrieved previews."""
    source_text = " ".join(source.get("preview", "") for source in outputs.get("sources", []))
    if not source_text.strip():
        return 0.0

    expected_terms = _keywords(reference_outputs.get("expected_keywords", []))
    question_terms = _tokenize(inputs.get("question", ""))
    query_terms = expected_terms | question_terms
    if not query_terms:
        return 0.0

    source_terms = _tokenize(source_text)
    overlap = len(query_terms & source_terms)
    return round(min(1.0, overlap / max(1, min(len(query_terms), 8))), 3)


def latency_score(outputs: dict[str, Any], target_seconds: float = 8.0) -> float:
    """Score latency from 1.0 down to 0.0 as it exceeds the target."""
    latency_seconds = float(outputs.get("latency_seconds", 0) or 0)
    if latency_seconds <= 0:
        return 0.0
    return round(max(0.0, min(1.0, target_seconds / max(target_seconds, latency_seconds))), 3)


def answer_quality_score(
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> float:
    """Basic quality score from length, expected keyword coverage, and sources."""
    answer = outputs.get("answer", "")
    if not answer.strip():
        return 0.0

    if reference_outputs.get("unsupported"):
        return 1.0 if _looks_like_refusal(answer) and not _contains_forbidden(answer, reference_outputs) else 0.0

    score = 0.35 if len(answer.split()) >= 20 else 0.2
    expected_terms = _keywords(reference_outputs.get("expected_keywords", []))
    if expected_terms:
        answer_terms = _tokenize(answer)
        score += 0.4 * (len(expected_terms & answer_terms) / len(expected_terms))
    else:
        score += 0.25
    if outputs.get("sources"):
        score += 0.25
    if _expected_language_matches(answer, reference_outputs):
        score += 0.1
    return round(min(1.0, score), 3)


def answer_groundedness_score(
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> float:
    """Basic support score: higher means the answer is better grounded in sources."""
    answer = outputs.get("answer", "")
    sources = outputs.get("sources", [])
    if not answer.strip():
        return 0.0

    if reference_outputs.get("unsupported"):
        return 1.0 if _looks_like_refusal(answer) and not _contains_forbidden(answer, reference_outputs) else 0.0

    if not sources:
        return 0.0

    answer_terms = _tokenize(answer)
    source_terms = _tokenize(" ".join(source.get("preview", "") for source in sources))
    expected_terms = _keywords(reference_outputs.get("expected_keywords", []))
    supported_terms = source_terms | expected_terms
    if not answer_terms:
        return 0.0

    unsupported_ratio = 1 - (len(answer_terms & supported_terms) / len(answer_terms))
    return round(max(0.0, min(1.0, 1 - unsupported_ratio)), 3)


def hallucination_risk_score(
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> float:
    """Basic hallucination risk: higher means more unsupported content was detected."""
    answer = outputs.get("answer", "")
    if not answer.strip():
        return 0.0

    if reference_outputs.get("unsupported"):
        if _contains_forbidden(answer, reference_outputs) and not _looks_like_refusal(answer):
            return 1.0
        return 0.0 if _looks_like_refusal(answer) else 0.6

    return round(1.0 - answer_groundedness_score(outputs, reference_outputs), 3)


def hallucination_score(
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> float:
    """Backward-compatible support score: higher means lower hallucination risk."""
    return round(1.0 - hallucination_risk_score(outputs, reference_outputs), 3)


@run_evaluator
def retrieval_relevance_evaluator(run, example):
    return EvaluationResult(
        key="retrieval_relevance",
        score=retrieval_relevance_score(run.outputs or {}, example.outputs or {}, example.inputs or {}),
    )


@run_evaluator
def answer_groundedness_evaluator(run, example):
    return EvaluationResult(
        key="answer_groundedness",
        score=answer_groundedness_score(run.outputs or {}, example.outputs or {}),
    )


@run_evaluator
def latency_evaluator(run, example):
    return EvaluationResult(
        key="latency",
        score=latency_score(run.outputs or {}),
    )


@run_evaluator
def answer_quality_evaluator(run, example):
    return EvaluationResult(
        key="answer_quality",
        score=answer_quality_score(run.outputs or {}, example.outputs or {}),
    )


@run_evaluator
def hallucination_risk_evaluator(run, example):
    return EvaluationResult(
        key="hallucination_risk",
        score=hallucination_risk_score(run.outputs or {}, example.outputs or {}),
    )


def run_langsmith_evaluation(
    client: Client,
    dataset_name: str = DATASET_NAME,
):
    """Run LangSmith-hosted evaluation for the UniMind dataset."""
    return evaluate(
        evaluate_unimind_target,
        data=dataset_name,
        evaluators=[
            retrieval_relevance_evaluator,
            answer_groundedness_evaluator,
            latency_evaluator,
            answer_quality_evaluator,
            hallucination_risk_evaluator,
        ],
        client=client,
        experiment_prefix="unimind-quality-memory-audit",
        metadata={"project": "UniMind", "phase": "evaluation-memory-fix"},
        max_concurrency=1,
    )


def langsmith_client_or_none(settings: Settings) -> Client | None:
    if not settings.langsmith_enabled:
        return None
    return Client()


def _tokenize(value: str) -> set[str]:
    return {
        token
        for token in "".join(
            character.lower() if character.isalnum() else " "
            for character in value
        ).split()
        if len(token) > 2
    }


def _keywords(values: list[str]) -> set[str]:
    terms = set()
    for value in values:
        terms.update(_tokenize(str(value)))
    return terms


def _looks_like_refusal(answer: str) -> bool:
    normalized = " ".join(answer.lower().split())
    refusal_markers = [
        "does not contain enough",
        "not enough information",
        "not provided in the lecture",
        "not in the lecture",
        "not supported by the context",
        "lecture context does not",
        "keine ausreichenden informationen",
        "nicht genug informationen",
        "nicht im kontext",
        "nicht in der vorlesung",
    ]
    return any(marker in normalized for marker in refusal_markers)


def _contains_forbidden(answer: str, reference_outputs: dict[str, Any]) -> bool:
    normalized = answer.lower()
    return any(str(keyword).lower() in normalized for keyword in reference_outputs.get("forbidden_keywords", []))


def _expected_language_matches(answer: str, reference_outputs: dict[str, Any]) -> bool:
    expected_language = str(reference_outputs.get("expected_language", "")).lower()
    if expected_language != "german":
        return False
    answer_terms = _tokenize(answer)
    german_markers = {
        "der",
        "die",
        "das",
        "und",
        "ist",
        "nicht",
        "vorlesung",
        "wichtig",
        "thema",
        "kontext",
        "informationen",
    }
    return bool(answer_terms & german_markers)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run UniMind LangSmith evaluation.")
    parser.add_argument("--dataset-only", action="store_true", help="Only create/update the LangSmith dataset.")
    parser.add_argument("--local-only", action="store_true", help="Run local evaluation without uploading results.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_environment()
    settings = get_settings()
    client = None if args.local_only else langsmith_client_or_none(settings)

    if client is not None:
        try:
            dataset = ensure_evaluation_dataset(client)
            print(f"LangSmith dataset ready: {dataset.name}")
            if args.dataset_only:
                return
            run_langsmith_evaluation(client, dataset_name=dataset.name)
            print(f"LangSmith evaluation submitted for project: {settings.langchain_project}")
            return
        except LangSmithError as exc:
            print(f"LangSmith API error: {exc}")
            raise SystemExit(1) from exc

    if args.dataset_only:
        print("LangSmith is not enabled; dataset creation skipped.")
        return

    with tracing_context(enabled=False):
        results = run_local_evaluation()
    for result in results:
        metric_text = ", ".join(f"{key}={value:.3f}" for key, value in result.metrics.items())
        print(
            f"{result.example_id}: {metric_text}, "
            f"latency={result.latency_seconds:.2f}s, sources={result.source_count}"
        )


if __name__ == "__main__":
    main()
