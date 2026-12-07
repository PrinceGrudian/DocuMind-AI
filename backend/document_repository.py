"""SQLite persistence for uploaded document metadata and extracted pages."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import sqlite3
from typing import Iterator

from backend.document_processing import DocumentPage


@dataclass(frozen=True)
class DocumentRecord:
    """Persisted document metadata."""

    document_id: str
    filename: str
    file_size_bytes: int
    page_count: int
    status: str
    uploaded_at: str
    sha256: str
    storage_path: Path


class SQLiteDocumentRepository:
    """Stores document records and extracted page text in SQLite."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.database_path, timeout=10)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    page_count INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    sha256 TEXT NOT NULL UNIQUE,
                    storage_path TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS document_pages (
                    document_id TEXT NOT NULL REFERENCES documents(document_id)
                        ON DELETE CASCADE,
                    page_number INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    PRIMARY KEY (document_id, page_number)
                );
                """
            )
            yield connection
            connection.commit()
        finally:
            connection.close()

    @staticmethod
    def _record(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            document_id=row["document_id"],
            filename=row["filename"],
            file_size_bytes=row["file_size_bytes"],
            page_count=row["page_count"],
            status=row["status"],
            uploaded_at=row["uploaded_at"],
            sha256=row["sha256"],
            storage_path=Path(row["storage_path"]),
        )

    def find_by_sha256(self, sha256: str) -> DocumentRecord | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE sha256 = ?", (sha256,)
            ).fetchone()
            return self._record(row) if row else None

    def get_document(self, document_id: str) -> DocumentRecord | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()
            return self._record(row) if row else None

    def list_documents(self) -> list[DocumentRecord]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM documents ORDER BY uploaded_at DESC, document_id"
            ).fetchall()
            return [self._record(row) for row in rows]

    def create_document(
        self,
        record: DocumentRecord,
        pages: list[DocumentPage],
    ) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO documents (
                    document_id, filename, file_size_bytes, page_count, status,
                    uploaded_at, sha256, storage_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.document_id,
                    record.filename,
                    record.file_size_bytes,
                    record.page_count,
                    record.status,
                    record.uploaded_at,
                    record.sha256,
                    str(record.storage_path),
                ),
            )
            connection.executemany(
                """
                INSERT INTO document_pages (document_id, page_number, text)
                VALUES (?, ?, ?)
                """,
                [
                    (record.document_id, page.page_number, page.text)
                    for page in pages
                ],
            )

    def get_pages(self, document_id: str) -> list[DocumentPage]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT page_number, text FROM document_pages
                WHERE document_id = ? ORDER BY page_number
                """,
                (document_id,),
            ).fetchall()
            return [
                DocumentPage(page_number=row["page_number"], text=row["text"])
                for row in rows
            ]

    def update_status(self, document_id: str, status: str) -> bool:
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE documents SET status = ? WHERE document_id = ?",
                (status, document_id),
            )
            return cursor.rowcount > 0

    def delete_document(self, document_id: str) -> bool:
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM documents WHERE document_id = ?", (document_id,)
            )
            return cursor.rowcount > 0
