"""Local hash-vector retrieval with deterministic sparse vectors."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re
from typing import Iterable

from .documents import Chunk


TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_+-]*")

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "in",
    "into",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "uses",
    "what",
    "when",
    "which",
    "why",
    "with",
}


@dataclass(frozen=True)
class RetrievalResult:
    chunk: Chunk
    score: float
    rank: int

    def to_dict(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "score": round(self.score, 6),
            "chunk_id": self.chunk.id,
            "document_id": self.chunk.document_id,
            "title": self.chunk.title,
            "path": self.chunk.path,
            "text": self.chunk.text,
        }


def tokenize(text: str) -> list[str]:
    return [token for token in TOKEN_RE.findall(text.lower()) if token not in STOPWORDS]


def estimate_token_count(text: str) -> int:
    """Cheap token estimate for cost accounting in the offline demo."""

    return max(1, len(TOKEN_RE.findall(text)))


def _term_counts(tokens: Iterable[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    return counts


class HashVectorRetriever:
    """Sparse hashed TF-IDF retriever.

    The implementation gives portfolio reviewers a real retrieval component
    without requiring numpy, FAISS, an embedding model, or a remote vector DB.
    """

    def __init__(self, chunks: Iterable[Chunk], dimensions: int = 384) -> None:
        self.chunks = list(chunks)
        if not self.chunks:
            raise ValueError("HashVectorRetriever requires at least one chunk")
        if dimensions < 64:
            raise ValueError("dimensions must be at least 64")

        self.dimensions = dimensions
        self.idf = self._build_idf(self.chunks)
        self.default_idf = math.log(1 + len(self.chunks)) + 1.0
        self.vectors = [self._vectorize(chunk.text) for chunk in self.chunks]
        self.chunk_token_sets = [set(tokenize(chunk.text)) for chunk in self.chunks]

    def search(self, query: str, top_k: int = 3) -> list[RetrievalResult]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query_vector = self._vectorize(query)
        query_terms = set(tokenize(query))
        scored = [
            (
                self._combined_score(query_vector, query_terms, chunk_vector, chunk_terms),
                chunk,
            )
            for chunk, chunk_vector, chunk_terms in zip(self.chunks, self.vectors, self.chunk_token_sets)
        ]
        scored.sort(key=lambda item: (-item[0], item[1].id))

        return [
            RetrievalResult(chunk=chunk, score=score, rank=rank)
            for rank, (score, chunk) in enumerate(scored[:top_k], start=1)
        ]

    def _build_idf(self, chunks: list[Chunk]) -> dict[str, float]:
        document_frequency: dict[str, int] = {}
        for chunk in chunks:
            for token in set(tokenize(chunk.text)):
                document_frequency[token] = document_frequency.get(token, 0) + 1

        total = len(chunks)
        return {
            token: math.log((1 + total) / (1 + frequency)) + 1.0
            for token, frequency in document_frequency.items()
        }

    def _vectorize(self, text: str) -> dict[int, float]:
        counts = _term_counts(tokenize(text))
        if not counts:
            return {}

        sparse: dict[int, float] = {}
        total_terms = sum(counts.values())

        for token, count in counts.items():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimensions
            tf = 1.0 + math.log(count / total_terms + 1.0)
            weight = tf * self.idf.get(token, self.default_idf)
            sparse[bucket] = sparse.get(bucket, 0.0) + weight

        norm = math.sqrt(sum(value * value for value in sparse.values()))
        if norm == 0:
            return {}
        return {bucket: value / norm for bucket, value in sparse.items()}

    @staticmethod
    def _dot(left: dict[int, float], right: dict[int, float]) -> float:
        if len(left) > len(right):
            left, right = right, left
        return sum(value * right.get(bucket, 0.0) for bucket, value in left.items())

    def _combined_score(
        self,
        query_vector: dict[int, float],
        query_terms: set[str],
        chunk_vector: dict[int, float],
        chunk_terms: set[str],
    ) -> float:
        vector_score = self._dot(query_vector, chunk_vector)
        if not query_terms:
            return vector_score

        lexical_overlap = len(query_terms & chunk_terms) / len(query_terms)
        return (0.7 * vector_score) + (0.3 * lexical_overlap)
