"""Document loading and deterministic word-window chunking."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Iterable


WORD_RE = re.compile(r"\S+")
HEADING_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class Document:
    id: str
    path: str
    title: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    title: str
    text: str
    token_start: int
    token_end: int
    path: str
    metadata: dict[str, str] = field(default_factory=dict)


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "document"


def _is_visible_path(path: Path) -> bool:
    return all(not part.startswith(".") for part in path.parts)


def _read_title(text: str, fallback: str) -> str:
    match = HEADING_RE.search(text)
    return match.group(1).strip() if match else fallback.replace("_", " ").replace("-", " ").title()


def load_documents(root: str | Path, extensions: Iterable[str] = (".md", ".txt")) -> list[Document]:
    """Load UTF-8 markdown/text documents below ``root`` in stable order."""

    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"document root does not exist: {root_path}")

    normalized_extensions = {ext.lower() for ext in extensions}
    documents: list[Document] = []

    for path in sorted(root_path.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in normalized_extensions:
            continue
        if not _is_visible_path(path.relative_to(root_path)):
            continue

        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue

        relative_path = path.relative_to(root_path).as_posix()
        base_id = slugify(path.with_suffix("").relative_to(root_path).as_posix())
        documents.append(
            Document(
                id=base_id,
                path=relative_path,
                title=_read_title(text, path.stem),
                text=text,
                metadata={"source": relative_path},
            )
        )

    if not documents:
        raise ValueError(f"no supported documents found below {root_path}")

    return documents


def chunk_document(
    document: Document,
    max_tokens: int = 90,
    overlap_tokens: int = 18,
) -> list[Chunk]:
    """Split a document into deterministic overlapping word windows."""

    if max_tokens < 20:
        raise ValueError("max_tokens must be at least 20")
    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be non-negative and smaller than max_tokens")

    words = WORD_RE.findall(document.text)
    if not words:
        return []

    step = max_tokens - overlap_tokens
    chunks: list[Chunk] = []

    for index, start in enumerate(range(0, len(words), step)):
        end = min(start + max_tokens, len(words))
        chunk_words = words[start:end]
        if not chunk_words:
            break
        if chunks and len(chunk_words) < max_tokens * 0.25:
            break

        chunks.append(
            Chunk(
                id=f"{document.id}:{index:03d}",
                document_id=document.id,
                title=document.title,
                text=" ".join(chunk_words),
                token_start=start,
                token_end=end,
                path=document.path,
                metadata={**document.metadata, "chunk_index": str(index)},
            )
        )

        if end == len(words):
            break

    return chunks


def load_chunks(
    root: str | Path,
    max_tokens: int = 90,
    overlap_tokens: int = 18,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in load_documents(root):
        chunks.extend(chunk_document(document, max_tokens=max_tokens, overlap_tokens=overlap_tokens))

    if not chunks:
        raise ValueError(f"no chunks created below {root}")

    return chunks
