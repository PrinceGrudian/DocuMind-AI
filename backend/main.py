"""FastAPI application entry point."""

import logging
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from pydantic import BaseModel, Field

from backend.config import Settings, get_settings
from backend.conversation_repository import (
    ChatMode,
    ConversationRecord,
    MessageRecord,
    SQLiteConversationRepository,
)
from backend.document_processing import (
    InvalidDocumentError,
    UnsupportedFileTypeError,
)
from backend.document_repository import DocumentRecord
from backend.document_service import (
    DocumentService,
    DocumentTooLargeError,
    DuplicateDocumentError,
)
from backend.rag_service import RagService, RagServiceError
from backend.rag_types import ConversationTurn

logger = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    """Basic application liveness details."""

    status: Literal["ok"]
    application: str
    version: str


class ModelInfoResponse(BaseModel):
    """Configured model identifiers and current loading state."""

    llm_model: str
    llm_provider: Literal["local", "endpoint"]
    embedding_model: str
    device: str
    model_loaded: bool
    embedding_model_loaded: bool
    embedding_dimension: int | None
    loading_strategy: Literal["on-demand"]


class DocumentResponse(BaseModel):
    """Public document metadata returned by the document API."""

    document_id: str
    filename: str
    file_size_bytes: int
    page_count: int
    status: str
    uploaded_at: str


class ConversationTurnRequest(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=1000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    document_ids: list[str] | None = Field(default=None, max_length=100)
    top_k: int | None = Field(default=None, ge=1, le=20)
    history: list[ConversationTurnRequest] = Field(
        default_factory=list,
        max_length=8,
    )


class SourceResponse(BaseModel):
    source_id: str
    document_id: str
    filename: str
    page_number: int
    relevance_score: float
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceResponse]
    abstained: bool
    model: str


class ConversationCreateRequest(BaseModel):
    mode: ChatMode = "normal"
    document_ids: list[str] = Field(default_factory=list, max_length=100)


class ConversationUpdateRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=100)
    mode: ChatMode | None = None
    document_ids: list[str] | None = Field(default=None, max_length=100)


class ConversationResponse(BaseModel):
    conversation_id: str
    title: str
    mode: ChatMode
    document_ids: list[str]
    created_at: str
    updated_at: str


class MessageResponse(BaseModel):
    message_id: int
    role: Literal["user", "assistant"]
    content: str
    mode: ChatMode
    sources: list[SourceResponse]
    created_at: str


class ConversationDetailResponse(ConversationResponse):
    messages: list[MessageResponse]


class ConversationMessageRequest(BaseModel):
    content: str | None = Field(default=None, min_length=1, max_length=2000)
    regenerate: bool = False


class ConversationMessageResponse(BaseModel):
    answer: str
    sources: list[SourceResponse]
    abstained: bool
    model: str
    mode: ChatMode


def _conversation_response(
    record: ConversationRecord,
) -> ConversationResponse:
    return ConversationResponse(
        conversation_id=record.conversation_id,
        title=record.title,
        mode=record.mode,
        document_ids=record.document_ids,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


def _message_response(record: MessageRecord) -> MessageResponse:
    return MessageResponse(
        message_id=record.message_id,
        role=record.role,
        content=record.content,
        mode=record.mode,
        sources=[SourceResponse(**source) for source in record.sources],
        created_at=record.created_at,
    )


def _document_response(record: DocumentRecord) -> DocumentResponse:
    return DocumentResponse(
        document_id=record.document_id,
        filename=record.filename,
        file_size_bytes=record.file_size_bytes,
        page_count=record.page_count,
        status=record.status,
        uploaded_at=record.uploaded_at,
    )


def create_app(
    settings: Settings | None = None,
    rag_service: RagService | None = None,
) -> FastAPI:
    """Create the API without loading large model weights."""
    app_settings = settings or get_settings()
    logging.basicConfig(level=logging.getLevelName(app_settings.log_level))
    active_rag_service = rag_service or RagService(app_settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        active_rag_service.close()

    app = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        description="Document intelligence API for DocuMind AI.",
        lifespan=lifespan,
    )
    app.state.settings = app_settings
    document_service = DocumentService(app_settings)
    conversation_repository = SQLiteConversationRepository(
        app_settings.database_path
    )
    app.state.document_service = document_service
    app.state.conversation_repository = conversation_repository
    app.state.rag_service = active_rag_service

    def index_record(record: DocumentRecord) -> DocumentRecord:
        try:
            document_service.update_status(record.document_id, "indexing")
            active_rag_service.index_document(
                record,
                document_service.get_pages(record.document_id),
            )
            if not document_service.update_status(record.document_id, "indexed"):
                raise RagServiceError("Document metadata disappeared during indexing")
            indexed_record = document_service.repository.get_document(
                record.document_id
            )
            if indexed_record is None:
                raise RagServiceError("Indexed document metadata disappeared")
            return indexed_record
        except (
            RagServiceError,
            OSError,
            RuntimeError,
            ValueError,
            sqlite3.Error,
        ) as exc:
            try:
                if not document_service.update_status(
                    record.document_id, "indexing_failed"
                ):
                    logger.error(
                        "Could not record failed indexing status for %s",
                        record.document_id,
                    )
            except (OSError, sqlite3.Error):
                logger.exception(
                    "Could not record failed indexing status for %s",
                    record.document_id,
                )
            logger.exception("Could not index document %s", record.document_id)
            raise HTTPException(
                status_code=503,
                detail={
                    "message": "Document was saved but indexing failed",
                    "document_id": record.document_id,
                },
            ) from exc

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            application=app_settings.app_name,
            version=app_settings.app_version,
        )

    @app.get("/model-info", response_model=ModelInfoResponse, tags=["system"])
    def model_info() -> ModelInfoResponse:
        model_status = active_rag_service.model_info()
        return ModelInfoResponse(
            llm_provider=app_settings.llm_provider,
            **model_status,
        )

    @app.post(
        "/documents/upload",
        response_model=DocumentResponse,
        status_code=201,
        tags=["documents"],
    )
    def upload_document(file: UploadFile = File(...)) -> DocumentResponse:
        try:
            content = file.file.read(app_settings.max_upload_bytes + 1)
            record = document_service.upload(file.filename or "", content)
            indexed_record = index_record(record)
            return _document_response(indexed_record)
        except UnsupportedFileTypeError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        except DocumentTooLargeError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except InvalidDocumentError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except DuplicateDocumentError as exc:
            raise HTTPException(
                status_code=409,
                detail={
                    "message": "This document has already been uploaded",
                    "document_id": exc.existing.document_id,
                },
            ) from exc
        except (OSError, sqlite3.Error) as exc:
            logger.exception("Could not store uploaded document")
            raise HTTPException(
                status_code=500, detail="Could not store uploaded document"
            ) from exc
        finally:
            file.file.close()

    @app.get(
        "/documents",
        response_model=list[DocumentResponse],
        tags=["documents"],
    )
    def list_documents() -> list[DocumentResponse]:
        try:
            return [
                _document_response(record)
                for record in document_service.list_documents()
            ]
        except (OSError, sqlite3.Error) as exc:
            logger.exception("Could not list documents")
            raise HTTPException(
                status_code=500, detail="Could not list documents"
            ) from exc

    @app.post("/chat", response_model=ChatResponse, tags=["chat"])
    def chat(request: ChatRequest) -> ChatResponse:
        if not request.question.strip():
            raise HTTPException(status_code=422, detail="Question must not be empty")
        try:
            result = active_rag_service.answer(
                question=request.question,
                history=[
                    ConversationTurn(role=turn.role, content=turn.content)
                    for turn in request.history[-4:]
                ],
                document_ids=request.document_ids,
                top_k=request.top_k,
            )
        except RagServiceError as exc:
            logger.exception("Question answering failed")
            raise HTTPException(
                status_code=503,
                detail=(
                    "Document chat could not complete the request. "
                    "Please check the backend connection and retry."
                ),
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return ChatResponse(
            answer=result.answer,
            sources=[
                SourceResponse(
                    source_id=source.source_id,
                    document_id=source.document_id,
                    filename=source.filename,
                    page_number=source.page_number,
                    relevance_score=source.relevance_score,
                    excerpt=source.excerpt,
                )
                for source in result.sources
            ],
            abstained=result.abstained,
            model=app_settings.llm_model,
        )

    @app.get(
        "/conversations",
        response_model=list[ConversationResponse],
        tags=["chat"],
    )
    def list_conversations(search: str = "") -> list[ConversationResponse]:
        try:
            return [
                _conversation_response(item)
                for item in conversation_repository.list(search.strip()[:100])
            ]
        except (OSError, sqlite3.Error) as exc:
            logger.exception("Could not list conversations")
            raise HTTPException(
                status_code=500, detail="Could not load conversations"
            ) from exc

    @app.post(
        "/conversations",
        response_model=ConversationResponse,
        status_code=201,
        tags=["chat"],
    )
    def create_conversation(
        request: ConversationCreateRequest,
    ) -> ConversationResponse:
        try:
            record = conversation_repository.create(
                request.mode,
                request.document_ids,
                datetime.now(timezone.utc).isoformat(),
            )
            return _conversation_response(record)
        except (OSError, sqlite3.Error) as exc:
            logger.exception("Could not create conversation")
            raise HTTPException(
                status_code=500, detail="Could not create conversation"
            ) from exc

    @app.get(
        "/conversations/{conversation_id}",
        response_model=ConversationDetailResponse,
        tags=["chat"],
    )
    def get_conversation(conversation_id: str) -> ConversationDetailResponse:
        try:
            record = conversation_repository.get(conversation_id)
            if record is None:
                raise HTTPException(status_code=404, detail="Conversation not found")
            messages = conversation_repository.messages(conversation_id)
            return ConversationDetailResponse(
                **_conversation_response(record).model_dump(),
                messages=[_message_response(item) for item in messages],
            )
        except (OSError, sqlite3.Error) as exc:
            logger.exception("Could not load conversation %s", conversation_id)
            raise HTTPException(
                status_code=500, detail="Could not load conversation"
            ) from exc

    @app.patch(
        "/conversations/{conversation_id}",
        response_model=ConversationResponse,
        tags=["chat"],
    )
    def update_conversation(
        conversation_id: str,
        request: ConversationUpdateRequest,
    ) -> ConversationResponse:
        try:
            record = conversation_repository.update(
                conversation_id,
                datetime.now(timezone.utc).isoformat(),
                **request.model_dump(exclude_unset=True),
            )
            if record is None:
                raise HTTPException(status_code=404, detail="Conversation not found")
            return _conversation_response(record)
        except (OSError, sqlite3.Error) as exc:
            logger.exception("Could not update conversation %s", conversation_id)
            raise HTTPException(
                status_code=500, detail="Could not update conversation"
            ) from exc

    @app.delete(
        "/conversations/{conversation_id}",
        status_code=204,
        tags=["chat"],
    )
    def delete_conversation(conversation_id: str) -> Response:
        try:
            deleted = conversation_repository.delete(conversation_id)
        except (OSError, sqlite3.Error) as exc:
            logger.exception("Could not delete conversation %s", conversation_id)
            raise HTTPException(
                status_code=500, detail="Could not delete conversation"
            ) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return Response(status_code=204)

    @app.post(
        "/conversations/{conversation_id}/messages",
        response_model=ConversationMessageResponse,
        tags=["chat"],
    )
    def send_conversation_message(
        conversation_id: str,
        request: ConversationMessageRequest,
    ) -> ConversationMessageResponse:
        try:
            conversation = conversation_repository.get(conversation_id)
            if conversation is None:
                raise HTTPException(status_code=404, detail="Conversation not found")
            history = conversation_repository.messages(conversation_id)
            if request.regenerate:
                if not history or history[-1].role != "assistant":
                    raise HTTPException(
                        status_code=422,
                        detail="There is no response available to regenerate",
                    )
                user_messages = [item for item in history if item.role == "user"]
                if not user_messages:
                    raise HTTPException(
                        status_code=422,
                        detail="There is no question available to regenerate",
                    )
                question = user_messages[-1].content
                history = history[:-2]
            else:
                question = (request.content or "").strip()
                if not question:
                    raise HTTPException(
                        status_code=422, detail="Message must not be empty"
                    )

            turns = [
                ConversationTurn(role=item.role, content=item.content)
                for item in history[-8:]
            ]
            if conversation.mode == "documents":
                result = active_rag_service.answer(
                    question=question,
                    history=turns,
                    document_ids=conversation.document_ids or None,
                )
                answer = result.answer
                sources = [
                    SourceResponse(
                        source_id=source.source_id,
                        document_id=source.document_id,
                        filename=source.filename,
                        page_number=source.page_number,
                        relevance_score=source.relevance_score,
                        excerpt=source.excerpt,
                    )
                    for source in result.sources
                ]
                abstained = result.abstained
            else:
                answer = active_rag_service.answer_general(question, turns)
                sources = []
                abstained = False

            source_data = [source.model_dump() for source in sources]
            conversation_repository.save_exchange(
                conversation_id,
                question,
                answer,
                source_data,
                conversation.mode,
                datetime.now(timezone.utc).isoformat(),
                regenerate=request.regenerate,
            )
            return ConversationMessageResponse(
                answer=answer,
                sources=sources,
                abstained=abstained,
                model=app_settings.llm_model,
                mode=conversation.mode,
            )
        except HTTPException:
            raise
        except (RagServiceError, OSError, sqlite3.Error, ValueError, KeyError) as exc:
            logger.exception(
                "Could not answer message in conversation %s", conversation_id
            )
            raise HTTPException(
                status_code=503,
                detail=(
                    "DocuMind could not complete that response. "
                    "Please check the backend connection and try again."
                ),
            ) from exc

    @app.post(
        "/documents/{document_id}/index",
        response_model=DocumentResponse,
        tags=["documents"],
    )
    def reindex_document(document_id: str) -> DocumentResponse:
        try:
            record = document_service.repository.get_document(document_id)
        except (OSError, sqlite3.Error) as exc:
            logger.exception("Could not load document %s for indexing", document_id)
            raise HTTPException(
                status_code=500, detail="Could not load document"
            ) from exc
        if record is None:
            raise HTTPException(status_code=404, detail="Document not found")
        return _document_response(index_record(record))

    @app.delete(
        "/documents/{document_id}",
        status_code=204,
        tags=["documents"],
    )
    def delete_document(document_id: str) -> Response:
        try:
            record = document_service.repository.get_document(document_id)
            if record is None:
                raise HTTPException(
                    status_code=404, detail="Document not found"
                )
            active_rag_service.delete_document(document_id)
            deleted = document_service.delete(document_id)
        except (OSError, sqlite3.Error, RagServiceError) as exc:
            logger.exception("Could not delete document %s", document_id)
            raise HTTPException(
                status_code=503, detail="Could not delete document"
            ) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="Document not found")
        return Response(status_code=204)

    logger.info(
        "Initialized %s API; model loading is deferred",
        app_settings.app_name,
    )
    return app


app = create_app()
