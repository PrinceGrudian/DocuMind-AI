"""Document validation, extraction, and storage orchestration."""

from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path, PureWindowsPath
import sqlite3
import uuid

from backend.config import Settings
from backend.document_processing import (
    DocumentPage,
    InvalidDocumentError,
    UnsupportedFileTypeError,
    extract_document_pages,
)
from backend.document_repository import DocumentRecord, SQLiteDocumentRepository


class DocumentTooLargeError(ValueError):
    """Raised when an upload exceeds the configured byte limit."""


class DuplicateDocumentError(ValueError):
    """Raised when the same file has already been processed."""

    def __init__(self, existing: DocumentRecord) -> None:
        super().__init__(f"Document already exists as {existing.document_id}")
        self.existing = existing


class DocumentService:
    """Coordinates document extraction and persistence."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.repository = SQLiteDocumentRepository(settings.database_path)

    def upload(self, filename: str, content: bytes) -> DocumentRecord:
        safe_filename = PureWindowsPath(filename).name
        suffix = PureWindowsPath(safe_filename).suffix.lower()
        if suffix not in {".pdf", ".txt"}:
            raise UnsupportedFileTypeError(
                "Only PDF and TXT documents are supported"
            )
        if len(content) > self.settings.max_upload_bytes:
            raise DocumentTooLargeError(
                f"File exceeds the {self.settings.max_upload_bytes}-byte limit"
            )

        pages = extract_document_pages(safe_filename, content)
        digest = sha256(content).hexdigest()
        existing = self.repository.find_by_sha256(digest)
        if existing:
            raise DuplicateDocumentError(existing)

        document_id = uuid.uuid4().hex
        storage_path = self.settings.upload_dir / f"{document_id}{suffix}"
        self.settings.upload_dir.mkdir(parents=True, exist_ok=True)
        file_created = False
        try:
            with storage_path.open("xb") as stored_file:
                file_created = True
                stored_file.write(content)
        except OSError:
            if file_created:
                storage_path.unlink(missing_ok=True)
            raise

        record = DocumentRecord(
            document_id=document_id,
            filename=safe_filename,
            file_size_bytes=len(content),
            page_count=len(pages),
            status="extracted",
            uploaded_at=datetime.now(timezone.utc).isoformat(),
            sha256=digest,
            storage_path=storage_path,
        )
        try:
            self.repository.create_document(record, pages)
        except sqlite3.IntegrityError as exc:
            storage_path.unlink(missing_ok=True)
            existing = self.repository.find_by_sha256(digest)
            if existing:
                raise DuplicateDocumentError(existing) from exc
            raise
        except (OSError, sqlite3.Error):
            storage_path.unlink(missing_ok=True)
            raise
        return record

    def list_documents(self) -> list[DocumentRecord]:
        return self.repository.list_documents()

    def get_pages(self, document_id: str) -> list[DocumentPage]:
        return self.repository.get_pages(document_id)

    def update_status(self, document_id: str, status: str) -> bool:
        return self.repository.update_status(document_id, status)

    def delete(self, document_id: str) -> bool:
        record = self.repository.get_document(document_id)
        if record is None:
            return False
        record.storage_path.unlink(missing_ok=True)
        return self.repository.delete_document(document_id)
