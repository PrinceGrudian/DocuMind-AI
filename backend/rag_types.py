"""Typed values exchanged between retrieval, prompts, and API responses."""

from dataclasses import dataclass

from backend.chunking import TextChunk


@dataclass(frozen=True)
class ConversationTurn:
    role: str
    content: str


@dataclass(frozen=True)
class SourceReference:
    source_id: str
    document_id: str
    filename: str
    page_number: int
    relevance_score: float
    excerpt: str


@dataclass(frozen=True)
class ChatResult:
    answer: str
    sources: list[SourceReference]
    abstained: bool


@dataclass(frozen=True)
class Evidence:
    source_id: str
    chunk: TextChunk
