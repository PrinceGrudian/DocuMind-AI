"""Tests for the chat request and response API contract."""

from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from backend.rag_types import ChatResult, SourceReference


class FakeRagService:
    def __init__(self) -> None:
        self.request = None

    def answer(self, **kwargs) -> ChatResult:
        self.request = kwargs
        return ChatResult(
            answer="The retention period is seven years [S1].",
            sources=[
                SourceReference(
                    source_id="S1",
                    document_id="doc-1",
                    filename="policy.pdf",
                    page_number=4,
                    relevance_score=0.91,
                    excerpt="Records are retained for seven years.",
                )
            ],
            abstained=False,
        )

    def index_document(self, record, pages) -> int:
        return 1

    def delete_document(self, document_id: str) -> None:
        return None

    def close(self) -> None:
        return None

    def model_info(self) -> dict[str, str | bool | int | None]:
        return {
            "llm_model": "test/llm",
            "embedding_model": "test/embedder",
            "device": "cpu",
            "model_loaded": False,
            "embedding_model_loaded": False,
            "embedding_dimension": None,
            "loading_strategy": "on-demand",
        }


def make_client(tmp_path: Path, rag_service: FakeRagService) -> TestClient:
    settings = Settings(
        app_name="DocuMind Test",
        app_version="0.0.1",
        llm_model="test/llm",
        embedding_model="test/embedder",
        model_device="cpu",
        log_level="INFO",
        upload_dir=tmp_path / "uploads",
        database_path=tmp_path / "documents.db",
    )
    return TestClient(create_app(settings, rag_service=rag_service))


def test_chat_returns_answer_and_document_page_sources(tmp_path: Path) -> None:
    rag = FakeRagService()
    client = make_client(tmp_path, rag)

    response = client.post(
        "/chat",
        json={
            "question": "How long are records retained?",
            "document_ids": ["doc-1"],
            "top_k": 3,
            "history": [{"role": "user", "content": "What policy?"}],
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["answer"] == "The retention period is seven years [S1]."
    assert result["sources"][0]["filename"] == "policy.pdf"
    assert result["sources"][0]["page_number"] == 4
    assert result["abstained"] is False
    assert rag.request["top_k"] == 3
    assert rag.request["history"][0].content == "What policy?"


def test_chat_rejects_blank_question(tmp_path: Path) -> None:
    client = make_client(tmp_path, FakeRagService())

    response = client.post("/chat", json={"question": "   "})

    assert response.status_code == 422
