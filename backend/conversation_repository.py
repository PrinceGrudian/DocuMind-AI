"""SQLite persistence for chat conversations and their message history."""

import builtins
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
from typing import Iterator, Literal
from uuid import uuid4

ChatMode = Literal["normal", "documents"]


@dataclass(frozen=True)
class ConversationRecord:
    conversation_id: str
    title: str
    mode: ChatMode
    document_ids: list[str]
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class MessageRecord:
    message_id: int
    role: Literal["user", "assistant"]
    content: str
    mode: ChatMode
    sources: list[dict[str, object]]
    created_at: str


class SQLiteConversationRepository:
    """Stores conversations and exchanges alongside existing application data."""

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
                CREATE TABLE IF NOT EXISTS chat_conversations (
                    conversation_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    mode TEXT NOT NULL CHECK (mode IN ('normal', 'documents')),
                    document_ids TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chat_messages (
                    message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL
                        REFERENCES chat_conversations(conversation_id)
                        ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'normal'
                        CHECK (mode IN ('normal', 'documents')),
                    sources TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS chat_messages_conversation_idx
                    ON chat_messages(conversation_id, message_id);
                """
            )
            message_columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(chat_messages)"
                ).fetchall()
            }
            if "mode" not in message_columns:
                connection.execute(
                    """
                    ALTER TABLE chat_messages
                    ADD COLUMN mode TEXT NOT NULL DEFAULT 'normal'
                    """
                )
            yield connection
            connection.commit()
        finally:
            connection.close()

    @staticmethod
    def _conversation(row: sqlite3.Row) -> ConversationRecord:
        return ConversationRecord(
            conversation_id=row["conversation_id"],
            title=row["title"],
            mode=row["mode"],
            document_ids=json.loads(row["document_ids"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _message(row: sqlite3.Row) -> MessageRecord:
        return MessageRecord(
            message_id=row["message_id"],
            role=row["role"],
            content=row["content"],
            mode=row["mode"],
            sources=json.loads(row["sources"]),
            created_at=row["created_at"],
        )

    def create(
        self,
        mode: ChatMode,
        document_ids: builtins.list[str],
        timestamp: str,
    ) -> ConversationRecord:
        conversation_id = str(uuid4())
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO chat_conversations (
                    conversation_id, title, mode, document_ids, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    "New chat",
                    mode,
                    json.dumps(document_ids),
                    timestamp,
                    timestamp,
                ),
            )
            row = connection.execute(
                "SELECT * FROM chat_conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            return self._conversation(row)

    def get(self, conversation_id: str) -> ConversationRecord | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM chat_conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            return self._conversation(row) if row else None

    def list(self, search: str = "") -> builtins.list[ConversationRecord]:
        with self._connection() as connection:
            if search:
                escaped_search = (
                    search.replace("\\", "\\\\")
                    .replace("%", "\\%")
                    .replace("_", "\\_")
                )
                rows = connection.execute(
                    """
                    SELECT * FROM chat_conversations
                    WHERE title LIKE ? ESCAPE '\\'
                    ORDER BY updated_at DESC
                    """,
                    (f"%{escaped_search}%",),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM chat_conversations ORDER BY updated_at DESC"
                ).fetchall()
            return [self._conversation(row) for row in rows]

    def messages(self, conversation_id: str) -> builtins.list[MessageRecord]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT message_id, role, content, mode, sources, created_at
                FROM chat_messages WHERE conversation_id = ?
                ORDER BY message_id
                """,
                (conversation_id,),
            ).fetchall()
            return [self._message(row) for row in rows]

    def update(
        self,
        conversation_id: str,
        timestamp: str,
        *,
        title: str | None = None,
        mode: ChatMode | None = None,
        document_ids: builtins.list[str] | None = None,
    ) -> ConversationRecord | None:
        with self._connection() as connection:
            existing = connection.execute(
                "SELECT * FROM chat_conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if existing is None:
                return None
            connection.execute(
                """
                UPDATE chat_conversations
                SET title = ?, mode = ?, document_ids = ?, updated_at = ?
                WHERE conversation_id = ?
                """,
                (
                    title if title is not None else existing["title"],
                    mode if mode is not None else existing["mode"],
                    json.dumps(
                        document_ids
                        if document_ids is not None
                        else json.loads(existing["document_ids"])
                    ),
                    timestamp,
                    conversation_id,
                ),
            )
            row = connection.execute(
                "SELECT * FROM chat_conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            return self._conversation(row)

    def save_exchange(
        self,
        conversation_id: str,
        question: str,
        answer: str,
        sources: builtins.list[dict[str, object]],
        mode: ChatMode,
        timestamp: str,
        *,
        regenerate: bool = False,
    ) -> None:
        with self._connection() as connection:
            conversation = connection.execute(
                "SELECT title FROM chat_conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if conversation is None:
                raise KeyError(conversation_id)
            if regenerate:
                latest = connection.execute(
                    """
                    SELECT role FROM chat_messages WHERE conversation_id = ?
                    ORDER BY message_id DESC LIMIT 1
                    """,
                    (conversation_id,),
                ).fetchone()
                if latest is None or latest["role"] != "assistant":
                    raise ValueError("There is no assistant response to regenerate")
                connection.execute(
                    """
                    DELETE FROM chat_messages WHERE message_id = (
                        SELECT message_id FROM chat_messages
                        WHERE conversation_id = ? ORDER BY message_id DESC LIMIT 1
                    )
                    """,
                    (conversation_id,),
                )
            else:
                connection.execute(
                    """
                    INSERT INTO chat_messages
                        (conversation_id, role, content, mode, sources, created_at)
                    VALUES (?, 'user', ?, ?, '[]', ?)
                    """,
                    (conversation_id, question, mode, timestamp),
                )
                if conversation["title"] == "New chat":
                    title = " ".join(question.split())[:60] or "New chat"
                    connection.execute(
                        """
                        UPDATE chat_conversations SET title = ?
                        WHERE conversation_id = ?
                        """,
                        (title, conversation_id),
                    )
            connection.execute(
                """
                INSERT INTO chat_messages
                    (conversation_id, role, content, mode, sources, created_at)
                VALUES (?, 'assistant', ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    answer,
                    mode,
                    json.dumps(sources),
                    timestamp,
                ),
            )
            connection.execute(
                "UPDATE chat_conversations SET updated_at = ? WHERE conversation_id = ?",
                (timestamp, conversation_id),
            )

    def delete(self, conversation_id: str) -> bool:
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM chat_conversations WHERE conversation_id = ?",
                (conversation_id,),
            )
            return cursor.rowcount > 0
