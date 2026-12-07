"""Tests for document extraction and management endpoints."""

from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from backend.config import Settings
from backend.document_processing import extract_document_pages
from backend.main import create_app
from backend.rag_service import RagServiceError


class FakeRagService:
    def index_document(self, record, pages) -> int:
        return 1

    def answer(self, **kwargs):
        raise NotImplementedError

    def delete_document(self, document_id: str) -> None:
        return None

    def close(self) -> None:
        return None

    def model_info(self) -> dict[str, str | bool | int | None]:
        return {
            "llm_model": "test/llm",
            "embedding_model": "test/embeddings",
            "device": "cpu",
            "model_loaded": False,
            "embedding_model_loaded": False,
            "embedding_dimension": None,
            "loading_strategy": "on-demand",
        }


def make_client(tmp_path: Path, max_upload_bytes: int = 1024) -> TestClient:
    settings = Settings(
        app_name="DocuMind Test",
        app_version="0.0.1",
        llm_model="test/llm",
        embedding_model="test/embeddings",
        model_device="cpu",
        log_level="INFO",
        upload_dir=tmp_path / "uploads",
        database_path=tmp_path / "documents.db",
        max_upload_bytes=max_upload_bytes,
    )
    return TestClient(create_app(settings, rag_service=FakeRagService()))


def make_pdf(*texts: str) -> bytes:
    writer = PdfWriter()
    for text in texts:
        page = writer.add_blank_page(width=200, height=100)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        font_reference = writer._add_object(font)
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {NameObject("/F1"): font_reference}
                )
            }
        )
        content = DecodedStreamObject()
        content.set_data(
            f"BT /F1 12 Tf 20 50 Td ({text}) Tj ET".encode("ascii")
        )
        page[NameObject("/Contents")] = writer._add_object(content)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def test_pdf_extraction_preserves_page_numbers() -> None:
    pages = extract_document_pages(
        "annual-report.pdf", make_pdf("First page", "Second page")
    )

    assert [(page.page_number, page.text) for page in pages] == [
        (1, "First page"),
        (2, "Second page"),
    ]


def test_txt_upload_persists_metadata_and_extracted_text(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    response = client.post(
        "/documents/upload",
        files={"file": ("meeting.txt", b"Approved budget: 1200", "text/plain")},
    )

    assert response.status_code == 201
    document = response.json()
    assert document["filename"] == "meeting.txt"
    assert document["page_count"] == 1
    assert document["status"] == "indexed"
    assert client.get("/documents").json() == [document]
    pages = client.app.state.document_service.get_pages(document["document_id"])
    assert [(page.page_number, page.text) for page in pages] == [
        (1, "Approved budget: 1200")
    ]
    assert make_client(tmp_path).get("/documents").json() == [document]


def test_pdf_upload_stores_page_references(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    response = client.post(
        "/documents/upload",
        files={"file": ("report.pdf", make_pdf("First", "Second"), "application/pdf")},
    )

    assert response.status_code == 201
    assert response.json()["page_count"] == 2
    pages = client.app.state.document_service.get_pages(
        response.json()["document_id"]
    )
    assert [page.page_number for page in pages] == [1, 2]


def test_upload_rejects_unsupported_corrupt_empty_and_oversized_files(
    tmp_path: Path,
) -> None:
    client = make_client(tmp_path, max_upload_bytes=2000)

    unsupported = client.post(
        "/documents/upload",
        files={"file": ("notes.docx", b"hello", "application/octet-stream")},
    )
    corrupt_pdf = client.post(
        "/documents/upload",
        files={"file": ("broken.pdf", b"not a PDF", "application/pdf")},
    )
    empty_txt = client.post(
        "/documents/upload",
        files={"file": ("empty.txt", b"  ", "text/plain")},
    )
    unreadable_txt = client.post(
        "/documents/upload",
        files={"file": ("invalid.txt", b"\xff", "text/plain")},
    )
    scanned_pdf = client.post(
        "/documents/upload",
        files={"file": ("scanned.pdf", make_pdf(""), "application/pdf")},
    )
    oversized = client.post(
        "/documents/upload",
        files={"file": ("large.txt", b"x" * 2001, "text/plain")},
    )

    assert unsupported.status_code == 415
    assert corrupt_pdf.status_code == 422
    assert empty_txt.status_code == 422
    assert unreadable_txt.status_code == 422
    assert scanned_pdf.status_code == 422
    assert oversized.status_code == 413


def test_duplicate_upload_is_rejected(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    upload = {"file": ("notes.txt", b"Same content", "text/plain")}

    first = client.post("/documents/upload", files=upload)
    duplicate = client.post("/documents/upload", files=upload)

    assert first.status_code == 201
    assert duplicate.status_code == 409
    assert len(client.get("/documents").json()) == 1


def test_indexing_failure_is_reported_and_saved_status_is_visible(
    tmp_path: Path,
) -> None:
    class FailedIndexer(FakeRagService):
        calls = 0

        def index_document(self, record, pages) -> int:
            self.calls += 1
            if self.calls == 1:
                raise RagServiceError("model unavailable")
            return 1

    settings = Settings(
        app_name="DocuMind Test",
        app_version="0.0.1",
        llm_model="test/llm",
        embedding_model="test/embeddings",
        model_device="cpu",
        log_level="INFO",
        upload_dir=tmp_path / "uploads",
        database_path=tmp_path / "documents.db",
    )
    client = TestClient(create_app(settings, rag_service=FailedIndexer()))

    response = client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"Index me", "text/plain")},
    )

    assert response.status_code == 503
    document_id = response.json()["detail"]["document_id"]
    assert client.get("/documents").json()[0]["status"] == "indexing_failed"
    retried = client.post(f"/documents/{document_id}/index")
    assert retried.status_code == 200
    assert retried.json()["status"] == "indexed"


def test_delete_removes_document_and_stored_file(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    uploaded = client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"Delete this document", "text/plain")},
    )
    document_id = uploaded.json()["document_id"]
    storage_path = client.app.state.document_service.repository.get_document(
        document_id
    ).storage_path

    deleted = client.delete(f"/documents/{document_id}")

    assert deleted.status_code == 204
    assert not storage_path.exists()
    assert client.get("/documents").json() == []
    assert client.delete(f"/documents/{document_id}").status_code == 404
