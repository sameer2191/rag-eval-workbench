"""Deterministic answer synthesis over retrieved evidence."""

from __future__ import annotations

from dataclasses import dataclass
import re

from .retrieval import RetrievalResult, tokenize


SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class SynthesizedAnswer:
    text: str
    citations: list[dict[str, str]]
    context_ids: list[str]

    def to_dict(self) -> dict[str, object]:
        return {
            "text": self.text,
            "citations": self.citations,
            "context_ids": self.context_ids,
        }


class AnswerSynthesizer:
    """Extractive, citation-first answer synthesis.

    This is not intended to mimic a generative LLM. It provides a deterministic
    local baseline that makes evaluation artifacts reproducible and auditable.
    """

    def __init__(self, max_sentences: int = 3) -> None:
        if max_sentences <= 0:
            raise ValueError("max_sentences must be positive")
        self.max_sentences = max_sentences

    def answer(self, question: str, retrieved: list[RetrievalResult]) -> SynthesizedAnswer:
        question_terms = set(tokenize(question))
        sentence_candidates: list[tuple[int, float, int, str, RetrievalResult]] = []

        for result in retrieved:
            for sentence_index, sentence in enumerate(_split_sentences(result.chunk.text)):
                sentence_terms = set(tokenize(sentence))
                overlap = len(question_terms & sentence_terms)
                if overlap:
                    sentence_candidates.append((overlap, result.score, sentence_index, sentence, result))

        if not sentence_candidates:
            return SynthesizedAnswer(
                text="Insufficient evidence in the retrieved context to answer this question.",
                citations=[],
                context_ids=[result.chunk.id for result in retrieved],
            )

        sentence_candidates.sort(key=lambda item: (-item[0], -item[1], item[4].rank, item[2]))

        chosen_sentences: list[str] = []
        chosen_results: list[RetrievalResult] = []
        seen = set()
        for _, _, _, sentence, result in sentence_candidates:
            normalized = " ".join(sentence.lower().split())
            if normalized in seen:
                continue
            seen.add(normalized)
            chosen_sentences.append(sentence.strip())
            chosen_results.append(result)
            if len(chosen_sentences) == self.max_sentences:
                break

        citations = []
        for result in chosen_results:
            citation = {
                "chunk_id": result.chunk.id,
                "document_id": result.chunk.document_id,
                "title": result.chunk.title,
                "path": result.chunk.path,
            }
            if citation not in citations:
                citations.append(citation)

        source_refs = ", ".join(f"[{index + 1}] {item['title']}" for index, item in enumerate(citations))
        answer_text = " ".join(chosen_sentences)
        if source_refs:
            answer_text = f"{answer_text} Sources: {source_refs}."

        return SynthesizedAnswer(
            text=answer_text,
            citations=citations,
            context_ids=[result.chunk.id for result in retrieved],
        )


def _split_sentences(text: str) -> list[str]:
    sentences = [sentence.strip() for sentence in SENTENCE_RE.split(text) if sentence.strip()]
    return sentences or [text.strip()]
