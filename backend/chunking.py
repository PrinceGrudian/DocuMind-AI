"""Word-window chunking with sentence-aware boundaries."""

from dataclasses import dataclass
import re
from typing import Iterable

from backend.document_processing import DocumentPage


@dataclass(frozen=True)
class TextChunk:
    """A page-grounded chunk ready for embedding and vector storage."""

    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str

    def metadata(self) -> dict[str, str | int]:
        return {
            "document_id": self.document_id,
            "filename": self.filename,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
        }


def chunk_text(
    text: str,
    max_words: int = 250,
    overlap_words: int = 40,
) -> list[str]:
    """Split text into bounded word windows, preferring sentence endings."""
    if max_words <= 0:
        raise ValueError("max_words must be greater than zero")
    if not 0 <= overlap_words < max_words:
        raise ValueError("overlap_words must be non-negative and less than max_words")

    words = text.split()
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        if end < len(words):
            minimum_end = start + max(1, max_words // 2)
            for boundary in range(end, minimum_end, -1):
                if re.search(r"[.!?][\"')\]]?$", words[boundary - 1]):
                    end = boundary
                    break
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = end - overlap_words
    return chunks


def chunk_pages(
    document_id: str,
    filename: str,
    pages: Iterable[DocumentPage],
    max_words: int = 250,
    overlap_words: int = 40,
) -> list[TextChunk]:
    """Chunk pages independently so each result retains a precise page cite."""
    chunks: list[TextChunk] = []
    for page in pages:
        page_chunks = chunk_text(page.text, max_words, overlap_words)
        for index, content in enumerate(page_chunks, start=1):
            chunks.append(
                TextChunk(
                    chunk_id=f"{document_id}:{page.page_number}:{index}",
                    document_id=document_id,
                    filename=filename,
                    page_number=page.page_number,
                    chunk_index=index,
                    text=content,
                )
            )
    return chunks
