"""Heuristic RAG evaluation metrics for offline benchmark runs."""

from __future__ import annotations

from dataclasses import dataclass
import re

from .retrieval import RetrievalResult, estimate_token_count, tokenize
from .synthesis import SynthesizedAnswer


SOURCE_SUFFIX_RE = re.compile(r"\s+Sources:\s+.+$", re.IGNORECASE)


@dataclass(frozen=True)
class EvaluationResult:
    retrieval_at_k: float
    groundedness: float
    answer_relevance: float
    hallucination_risk: float
    latency_ms: float
    estimated_cost_usd: float
    context_token_count: int
    answer_token_count: int
    required_terms_found: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "retrieval@k": round(self.retrieval_at_k, 4),
            "groundedness": round(self.groundedness, 4),
            "answer_relevance": round(self.answer_relevance, 4),
            "hallucination_risk": round(self.hallucination_risk, 4),
            "latency_ms": round(self.latency_ms, 3),
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "context_token_count": self.context_token_count,
            "answer_token_count": self.answer_token_count,
            "required_terms_found": round(self.required_terms_found, 4),
        }


def evaluate_case(
    case: dict[str, object],
    answer: SynthesizedAnswer,
    retrieved: list[RetrievalResult],
    latency_ms: float,
    cost_per_1k_tokens: float = 0.0,
) -> EvaluationResult:
    expected_doc_ids = set(_as_string_list(case.get("expected_doc_ids", [])))
    retrieved_doc_ids = {result.chunk.document_id for result in retrieved}
    retrieval_at_k = 1.0 if expected_doc_ids & retrieved_doc_ids else 0.0

    context_text = " ".join(result.chunk.text for result in retrieved)
    clean_answer = SOURCE_SUFFIX_RE.sub("", answer.text)

    context_terms = set(tokenize(context_text))
    answer_terms = set(tokenize(clean_answer))
    groundedness = _overlap_ratio(answer_terms, context_terms)

    expected_answer = str(case.get("expected_answer", ""))
    expected_terms = set(tokenize(expected_answer))
    answer_relevance = _overlap_ratio(expected_terms, answer_terms)

    required_terms = _as_string_list(case.get("must_include", []))
    if required_terms:
        normalized_answer = clean_answer.lower()
        required_terms_found = sum(1 for term in required_terms if term.lower() in normalized_answer) / len(
            required_terms
        )
    else:
        required_terms_found = 1.0

    context_token_count = estimate_token_count(context_text)
    answer_token_count = estimate_token_count(clean_answer)
    question_token_count = estimate_token_count(str(case.get("question", "")))
    estimated_cost_usd = (context_token_count + answer_token_count + question_token_count) / 1000
    estimated_cost_usd *= cost_per_1k_tokens

    hallucination_risk = 1.0 - groundedness
    if retrieval_at_k < 1.0:
        hallucination_risk += 0.2
    if answer_relevance < 0.35:
        hallucination_risk += 0.1
    if "insufficient evidence" in clean_answer.lower():
        hallucination_risk *= 0.5
    hallucination_risk = min(1.0, max(0.0, hallucination_risk))

    return EvaluationResult(
        retrieval_at_k=retrieval_at_k,
        groundedness=groundedness,
        answer_relevance=answer_relevance,
        hallucination_risk=hallucination_risk,
        latency_ms=latency_ms,
        estimated_cost_usd=estimated_cost_usd,
        context_token_count=context_token_count,
        answer_token_count=answer_token_count,
        required_terms_found=required_terms_found,
    )


def _as_string_list(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        return [value]
    return []


def _overlap_ratio(numerator_terms: set[str], denominator_terms: set[str]) -> float:
    if not numerator_terms:
        return 1.0
    return len(numerator_terms & denominator_terms) / len(numerator_terms)
