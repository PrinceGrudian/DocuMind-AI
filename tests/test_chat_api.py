"""Tests for the chat request and response API contract."""

from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from backend.rag_types import ChatResult, SourceReference


class FakeRagService:
    def __init__(self) -> None:
        self.request = None
        self.general_request = None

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

    def answer_general(self, question, history=None) -> str:
        self.general_request = {"question": question, "history": history}
        return "A helpful general answer."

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


def test_normal_conversation_persists_history_without_document_retrieval(
    tmp_path: Path,
) -> None:
    rag = FakeRagService()
    client = make_client(tmp_path, rag)
    conversation = client.post("/conversations", json={"mode": "normal"}).json()
    conversation_id = conversation["conversation_id"]

    first = client.post(
        f"/conversations/{conversation_id}/messages",
        json={"content": "Explain what a vector database is."},
    )
    second = client.post(
        f"/conversations/{conversation_id}/messages",
        json={"content": "How does it help with search?"},
    )
    detail = client.get(f"/conversations/{conversation_id}").json()

    assert first.status_code == second.status_code == 200
    assert first.json()["sources"] == []
    assert second.json()["mode"] == "normal"
    assert rag.request is None
    assert rag.general_request["question"] == "How does it help with search?"
    assert rag.general_request["history"][0].content == (
        "Explain what a vector database is."
    )
    assert detail["title"] == "Explain what a vector database is."
    assert [message["role"] for message in detail["messages"]] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]


def test_document_conversation_keeps_selected_documents_and_page_citations(
    tmp_path: Path,
) -> None:
    rag = FakeRagService()
    client = make_client(tmp_path, rag)
    created = client.post(
        "/conversations",
        json={"mode": "documents", "document_ids": ["doc-1"]},
    ).json()

    response = client.post(
        f"/conversations/{created['conversation_id']}/messages",
        json={"content": "How long are records retained?"},
    )
    detail = client.get(
        f"/conversations/{created['conversation_id']}"
    ).json()

    assert response.status_code == 200
    assert response.json()["sources"][0]["page_number"] == 4
    assert rag.request["document_ids"] == ["doc-1"]
    assert detail["messages"][-1]["sources"][0]["filename"] == "policy.pdf"


def test_conversation_can_be_renamed_searched_regenerated_and_deleted(
    tmp_path: Path,
) -> None:
    rag = FakeRagService()
    client = make_client(tmp_path, rag)
    conversation_id = client.post("/conversations", json={}).json()[
        "conversation_id"
    ]
    client.post(
        f"/conversations/{conversation_id}/messages",
        json={"content": "A useful question"},
    )
    renamed = client.patch(
        f"/conversations/{conversation_id}",
        json={"title": "Project notes"},
    )

    regenerated = client.post(
        f"/conversations/{conversation_id}/messages",
        json={"regenerate": True},
    )
    messages = client.get(f"/conversations/{conversation_id}").json()["messages"]

    assert renamed.json()["title"] == "Project notes"
    assert len(client.get("/conversations", params={"search": "notes"}).json()) == 1
    assert regenerated.status_code == 200
    assert len(messages) == 2
    assert messages[-1]["content"] == "A helpful general answer."
    assert client.delete(f"/conversations/{conversation_id}").status_code == 204
    assert client.get(f"/conversations/{conversation_id}").status_code == 404


def test_regenerate_requires_an_existing_assistant_response(
    tmp_path: Path,
) -> None:
    client = make_client(tmp_path, FakeRagService())
    conversation_id = client.post("/conversations", json={}).json()[
        "conversation_id"
    ]

    response = client.post(
        f"/conversations/{conversation_id}/messages",
        json={"regenerate": True},
    )

    assert response.status_code == 422
