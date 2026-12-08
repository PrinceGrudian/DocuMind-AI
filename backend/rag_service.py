"""Document indexing and grounded question answering orchestration."""

from backend.chunking import TextChunk, chunk_pages
from backend.config import Settings
from backend.document_processing import DocumentPage
from backend.document_repository import DocumentRecord
from backend.embeddings import SentenceTransformerEmbedder
from backend.generation import Generator, create_generator
from backend.model_errors import ModelUnavailableError
from backend.prompting import ABSTENTION_ANSWER, build_messages
from backend.rag_types import (
    ChatResult,
    ConversationTurn,
    Evidence,
    SourceReference,
)
from backend.vector_store import (
    ChromaVectorStore,
    SearchHit,
    VectorStoreUnavailableError,
)


class RagServiceError(RuntimeError):
    """Raised when indexing, retrieval, or model inference cannot complete."""


class RagService:
    """Coordinates chunking, embeddings, Chroma retrieval, and local generation."""

    def __init__(
        self,
        settings: Settings,
        embedder: SentenceTransformerEmbedder | None = None,
        generator: Generator | None = None,
        vector_store: ChromaVectorStore | None = None,
    ) -> None:
        self.settings = settings
        self.embedder = embedder or SentenceTransformerEmbedder(
            settings.embedding_model,
            settings.model_device,
        )
        self.generator = generator or create_generator(settings)
        self.vector_store = vector_store or ChromaVectorStore(
            settings.chroma_path,
            settings.chroma_collection,
        )

    def index_document(
        self,
        record: DocumentRecord,
        pages: list[DocumentPage],
    ) -> int:
        chunks = chunk_pages(
            record.document_id,
            record.filename,
            pages,
            max_words=self.settings.chunk_size_words,
            overlap_words=self.settings.chunk_overlap_words,
        )
        if not chunks:
            raise RagServiceError("Document produced no indexable text chunks")
        try:
            embeddings = self.embedder.encode([chunk.text for chunk in chunks])
            if len(embeddings) != len(chunks):
                raise RagServiceError("Embedding count did not match chunk count")
            self.vector_store.delete_document(record.document_id)
            self.vector_store.upsert(chunks, embeddings)
        except RagServiceError:
            raise
        except (
            ModelUnavailableError,
            VectorStoreUnavailableError,
            OSError,
            RuntimeError,
            ValueError,
        ) as exc:
            raise RagServiceError(str(exc)) from exc
        return len(chunks)

    def answer(
        self,
        question: str,
        history: list[ConversationTurn] | None = None,
        document_ids: list[str] | None = None,
        top_k: int | None = None,
    ) -> ChatResult:
        if not question.strip():
            raise ValueError("Question must not be empty")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        try:
            query_vector = self.embedder.encode([question.strip()])[0]
            hits = self.vector_store.query(
                query_vector,
                top_k if top_k is not None else self.settings.retrieval_top_k,
                document_ids,
            )
        except (
            ModelUnavailableError,
            VectorStoreUnavailableError,
            OSError,
            RuntimeError,
            ValueError,
        ) as exc:
            raise RagServiceError(str(exc)) from exc

        relevant = [
            hit
            for hit in hits
            if hit.distance <= self.settings.retrieval_max_distance
        ]
        if not relevant:
            return ChatResult(
                answer=ABSTENTION_ANSWER,
                sources=[],
                abstained=True,
            )

        evidence = [
            Evidence(source_id=f"S{index}", chunk=hit.chunk)
            for index, hit in enumerate(relevant, start=1)
        ]
        source_references = [
            self._source_reference(item.source_id, hit)
            for item, hit in zip(evidence, relevant)
        ]
        messages = build_messages(question, evidence, history or [])
        try:
            answer = self.generator.generate(messages)
        except ModelUnavailableError as exc:
            raise RagServiceError(str(exc)) from exc

        abstained = answer.strip() == ABSTENTION_ANSWER
        return ChatResult(
            answer=answer,
            sources=source_references,
            abstained=abstained,
        )

    def answer_general(
        self,
        question: str,
        history: list[ConversationTurn] | None = None,
    ) -> str:
        """Answer a normal chat message without embedding or document retrieval."""
        if not question.strip():
            raise ValueError("Question must not be empty")
        messages = [
            {
                "role": "system",
                "content": (
                    "You are DocuMind AI, a helpful conversational assistant. "
                    "Answer general questions naturally and clearly, including "
                    "technical questions. Use conversation history for context. "
                    "Do not claim an answer came from uploaded documents or "
                    "invent document citations."
                ),
            }
        ]
        for turn in (history or [])[-4:]:
            if turn.role in {"user", "assistant"}:
                messages.append(
                    {"role": turn.role, "content": turn.content[:1000]}
                )
        messages.append({"role": "user", "content": question.strip()})
        try:
            return self.generator.generate(messages)
        except ModelUnavailableError as exc:
            raise RagServiceError(str(exc)) from exc

    def delete_document(self, document_id: str) -> None:
        try:
            self.vector_store.delete_document(document_id)
        except (
            VectorStoreUnavailableError,
            OSError,
            RuntimeError,
            ValueError,
        ) as exc:
            raise RagServiceError(str(exc)) from exc

    def close(self) -> None:
        self.vector_store.close()

    def model_info(self) -> dict[str, str | bool | int | None]:
        return {
            "llm_model": self.settings.llm_model,
            "embedding_model": self.settings.embedding_model,
            "device": self.settings.model_device,
            "model_loaded": self.generator.is_loaded,
            "embedding_model_loaded": self.embedder.is_loaded,
            "embedding_dimension": self.embedder.dimension,
            "loading_strategy": "on-demand",
        }

    @staticmethod
    def _source_reference(source_id: str, hit: SearchHit) -> SourceReference:
        return SourceReference(
            source_id=source_id,
            document_id=hit.chunk.document_id,
            filename=hit.chunk.filename,
            page_number=hit.chunk.page_number,
            relevance_score=max(0.0, min(1.0, 1.0 - hit.distance)),
            excerpt=hit.chunk.text[:500],
        )
