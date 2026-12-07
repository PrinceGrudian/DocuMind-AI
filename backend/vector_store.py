"""Persistent ChromaDB storage and cosine-similarity retrieval."""

from dataclasses import dataclass
from pathlib import Path
import sqlite3
from typing import Protocol

from backend.chunking import TextChunk


class Collection(Protocol):
    def count(self) -> int: ...

    def upsert(
        self,
        *,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, str | int]],
    ) -> object: ...

    def query(
        self,
        *,
        query_embeddings: list[list[float]],
        n_results: int,
        where: dict[str, object] | None = None,
        include: list[str],
    ) -> dict[str, list[list[object]]]: ...

    def delete(
        self,
        *,
        where: dict[str, object],
    ) -> object: ...


class ChromaClient(Protocol):
    def get_or_create_collection(
        self,
        *,
        name: str,
        metadata: dict[str, str],
    ) -> Collection: ...

    def close(self) -> None: ...


class VectorStoreUnavailableError(RuntimeError):
    """Raised when ChromaDB is unavailable or cannot open its collection."""


@dataclass(frozen=True)
class SearchHit:
    """A retrieved chunk and its Chroma cosine distance."""

    chunk: TextChunk
    distance: float


class ChromaVectorStore:
    """Owns a lazily opened persistent Chroma collection."""

    def __init__(
        self,
        persist_directory: Path,
        collection_name: str,
        collection: Collection | None = None,
    ) -> None:
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self._collection = collection
        self._client: ChromaClient | None = None

    @property
    def collection(self) -> Collection:
        if self._collection is None:
            try:
                import chromadb
            except ImportError as exc:
                raise VectorStoreUnavailableError(
                    "chromadb is not installed; install requirements.txt"
                ) from exc
            try:
                self.persist_directory.mkdir(parents=True, exist_ok=True)
                client = chromadb.PersistentClient(path=str(self.persist_directory))
                self._client = client
                self._collection = client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
            except (OSError, RuntimeError, ValueError) as exc:
                raise VectorStoreUnavailableError(
                    f"Could not open Chroma collection {self.collection_name}"
                ) from exc
        return self._collection

    def close(self) -> None:
        """Close Chroma resources, including local file handles."""
        if self._client is not None:
            self._client.close()
            self._client = None
            self._collection = None

    def upsert(
        self,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk must have exactly one embedding")
        if not chunks:
            return
        try:
            self.collection.upsert(
                ids=[chunk.chunk_id for chunk in chunks],
                embeddings=embeddings,
                documents=[chunk.text for chunk in chunks],
                metadatas=[chunk.metadata() for chunk in chunks],
            )
        except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
            raise VectorStoreUnavailableError("Could not write vectors to Chroma") from exc

    def query(
        self,
        embedding: list[float],
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[SearchHit]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        try:
            collection = self.collection
            if collection.count() == 0:
                return []

            where: dict[str, object] | None = None
            if document_ids:
                where = (
                    {"document_id": document_ids[0]}
                    if len(document_ids) == 1
                    else {"document_id": {"$in": document_ids}}
                )
            response = collection.query(
                query_embeddings=[embedding],
                n_results=top_k,
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
            raise VectorStoreUnavailableError("Could not query Chroma") from exc
        ids = response.get("ids", [[]])[0]
        texts = response.get("documents", [[]])[0]
        metadatas = response.get("metadatas", [[]])[0]
        distances = response.get("distances", [[]])[0]
        hits: list[SearchHit] = []
        for chunk_id, text, metadata, distance in zip(
            ids, texts, metadatas, distances
        ):
            if text is None or metadata is None or distance is None:
                continue
            hits.append(
                SearchHit(
                    chunk=TextChunk(
                        chunk_id=str(chunk_id),
                        document_id=str(metadata["document_id"]),
                        filename=str(metadata["filename"]),
                        page_number=int(metadata["page_number"]),
                        chunk_index=int(metadata["chunk_index"]),
                        text=str(text),
                    ),
                    distance=float(distance),
                )
            )
        return hits

    def delete_document(self, document_id: str) -> None:
        try:
            collection = self.collection
            if collection.count():
                collection.delete(where={"document_id": document_id})
        except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
            raise VectorStoreUnavailableError(
                "Could not delete vectors from Chroma"
            ) from exc
