"""Focused tests for chunking, embeddings, retrieval, and grounded answers."""

from pathlib import Path

import httpx
import pytest

from backend.chunking import TextChunk, chunk_pages, chunk_text
from backend.config import Settings, get_settings
from backend.document_processing import DocumentPage
from backend.document_repository import DocumentRecord
from backend.embeddings import SentenceTransformerEmbedder
from backend.generation import (
    QwenEndpointGenerator,
    QwenGenerator,
    create_generator,
)
from backend.prompting import ABSTENTION_ANSWER
from backend.rag_service import RagService
from backend.vector_store import ChromaVectorStore, SearchHit


class FakeEmbeddingModel:
    def encode(self, texts, **kwargs):
        return [[1.0, 0.0] for _ in texts]


class FakeEmbedder:
    is_loaded = True
    dimension = 2

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class FakeGenerator:
    is_loaded = True

    def __init__(self, answer: str) -> None:
        self.answer_text = answer
        self.messages = None

    def generate(self, messages: list[dict[str, str]]) -> str:
        self.messages = messages
        return self.answer_text


class FakeTensor:
    def __init__(self, values) -> None:
        self.values = values
        self.shape = (1, len(values))

    def to(self, device: str):
        return self


class FakeTokenizer:
    eos_token_id = 2

    def __init__(self) -> None:
        self.max_length = None

    def apply_chat_template(self, messages, **kwargs) -> str:
        return "rendered prompt"

    def __call__(self, prompt, **kwargs):
        self.max_length = kwargs["max_length"]
        return {
            "input_ids": FakeTensor([1, 2]),
            "attention_mask": FakeTensor([1, 1]),
        }

    def decode(self, tokens, **kwargs) -> str:
        return "Evidence-backed answer."


class FakeCausalModel:
    device = "cpu"

    def __init__(self) -> None:
        self.generation_options = None

    def generate(self, **kwargs):
        self.generation_options = kwargs
        return [[1, 2, 3]]


class FakeTorch:
    @staticmethod
    def inference_mode():
        from contextlib import nullcontext

        return nullcontext()


class FakeVectorStore:
    def __init__(self, hits: list[SearchHit] | None = None) -> None:
        self.hits = hits or []
        self.upserted: list[TextChunk] = []
        self.deleted: list[str] = []

    def upsert(self, chunks, embeddings) -> None:
        self.upserted = chunks

    def query(self, embedding, top_k, document_ids=None) -> list[SearchHit]:
        return self.hits[:top_k]

    def delete_document(self, document_id: str) -> None:
        self.deleted.append(document_id)

    def close(self) -> None:
        return None


class FakeCollection:
    def __init__(self) -> None:
        self.items = {}
        self.query_arguments = None

    def count(self) -> int:
        return len(self.items)

    def upsert(self, *, ids, embeddings, documents, metadatas):
        for item in zip(ids, embeddings, documents, metadatas):
            self.items[item[0]] = item

    def query(self, **kwargs):
        self.query_arguments = kwargs
        chunk_id, embedding, text, metadata = next(iter(self.items.values()))
        return {
            "ids": [[chunk_id]],
            "documents": [[text]],
            "metadatas": [[metadata]],
            "distances": [[0.1]],
        }

    def delete(self, *, where):
        self.items = {
            chunk_id: item
            for chunk_id, item in self.items.items()
            if item[3]["document_id"] != where["document_id"]
        }


class FakeHttpResponse:
    def __init__(
        self,
        body: object,
        status_code: int = 200,
    ) -> None:
        self.body = body
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            request = httpx.Request("POST", "https://example.test/generate")
            response = httpx.Response(
                self.status_code,
                request=request,
            )
            raise httpx.HTTPStatusError(
                "remote HTTP error",
                request=request,
                response=response,
            )

    def json(self) -> object:
        if isinstance(self.body, ValueError):
            raise self.body
        return self.body


def endpoint_settings(**overrides) -> Settings:
    values = {
        "app_name": "test",
        "app_version": "0",
        "llm_model": "Qwen/Qwen2.5-3B-Instruct",
        "embedding_model": "test/embedder",
        "model_device": "cpu",
        "log_level": "INFO",
        "llm_provider": "endpoint",
        "llm_endpoint_url": "https://example.test/generate",
        "llm_endpoint_api_key": "test-secret",
        "llm_endpoint_timeout_seconds": 45,
        "llm_endpoint_tls_verify": False,
        "llm_temperature": 0.2,
        "max_output_tokens": 32,
    }
    values.update(overrides)
    return Settings(**values)


def test_endpoint_generator_posts_messages_and_returns_answer() -> None:
    captured: dict[str, object] = {}

    def fake_post(url: str, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return FakeHttpResponse({"answer": "Evidence-backed answer."})

    generator = QwenEndpointGenerator(
        endpoint_settings(),
        http_post=fake_post,
    )
    messages = [{"role": "user", "content": "Question"}]

    answer = generator.generate(messages)

    assert answer == "Evidence-backed answer."
    assert generator.is_loaded is False
    assert captured["url"] == "https://example.test/generate"
    assert captured["json"] == {
        "messages": messages,
        "max_new_tokens": 32,
        "temperature": 0.2,
    }
    assert captured["headers"] == {
        "Content-Type": "application/json",
        "Authorization": "Bearer test-secret",
    }
    assert captured["timeout"] == 45
    assert captured["verify"] is False


def test_endpoint_generator_handles_timeout() -> None:
    def timeout_post(*args, **kwargs):
        raise httpx.TimeoutException("timed out")

    generator = QwenEndpointGenerator(
        endpoint_settings(),
        http_post=timeout_post,
    )

    with pytest.raises(
        RuntimeError,
        match="remote Qwen endpoint timed out",
    ):
        generator.generate([{"role": "user", "content": "Question"}])


def test_endpoint_generator_handles_connection_error() -> None:
    def connection_post(*args, **kwargs):
        raise httpx.ConnectError("connection refused")

    generator = QwenEndpointGenerator(
        endpoint_settings(),
        http_post=connection_post,
    )

    with pytest.raises(
        RuntimeError,
        match="Could not connect",
    ):
        generator.generate([{"role": "user", "content": "Question"}])


def test_endpoint_generator_handles_http_error() -> None:
    generator = QwenEndpointGenerator(
        endpoint_settings(),
        http_post=lambda *args, **kwargs: FakeHttpResponse({}, status_code=503),
    )

    with pytest.raises(
        RuntimeError,
        match="returned HTTP 503",
    ):
        generator.generate([{"role": "user", "content": "Question"}])


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"answer": ""},
        {"answer": 123},
        [],
        ValueError("bad json"),
    ],
)
def test_endpoint_generator_rejects_malformed_responses(body: object) -> None:
    generator = QwenEndpointGenerator(
        endpoint_settings(),
        http_post=lambda *args, **kwargs: FakeHttpResponse(body),
    )

    with pytest.raises(RuntimeError, match="remote Qwen endpoint"):
        generator.generate([{"role": "user", "content": "Question"}])


def test_create_generator_preserves_local_default_and_selects_endpoint() -> None:
    local = endpoint_settings(llm_provider="local", llm_endpoint_url="")
    remote = endpoint_settings()

    assert isinstance(create_generator(local), QwenGenerator)
    assert isinstance(create_generator(remote), QwenEndpointGenerator)


def test_endpoint_configuration_requires_provider_and_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    get_settings.cache_clear()
    monkeypatch.setenv("DOCUMIND_LLM_PROVIDER", "invalid")

    with pytest.raises(ValueError, match="local or endpoint"):
        get_settings()

    get_settings.cache_clear()
    monkeypatch.setenv("DOCUMIND_LLM_PROVIDER", "endpoint")
    monkeypatch.setenv("DOCUMIND_LLM_ENDPOINT_URL", "")

    with pytest.raises(ValueError, match="ENDPOINT_URL is required"):
        get_settings()

    get_settings.cache_clear()
    monkeypatch.delenv("DOCUMIND_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("DOCUMIND_LLM_ENDPOINT_URL", raising=False)


def test_chunking_respects_word_limit_overlap_and_page_metadata() -> None:
    text = "one two three four five six seven eight nine ten"
    pieces = chunk_text(text, max_words=5, overlap_words=2)
    pages = chunk_pages(
        "doc-1",
        "contract.txt",
        [DocumentPage(page_number=3, text=text)],
        max_words=5,
        overlap_words=2,
    )

    assert all(len(piece.split()) <= 5 for piece in pieces)
    assert pieces[0].split()[-2:] == pieces[1].split()[:2]
    assert pages[0].page_number == 3
    assert pages[0].chunk_id == "doc-1:3:1"


def test_sentence_transformer_embeddings_are_normalized_and_dimensioned() -> None:
    embedder = SentenceTransformerEmbedder(
        "test/embedder",
        model=FakeEmbeddingModel(),
    )

    vectors = embedder.encode(["one", "two"])

    assert vectors == [[1.0, 0.0], [1.0, 0.0]]
    assert embedder.is_loaded
    assert embedder.dimension == 2


def test_qwen_generator_uses_configured_token_bounds_without_loading() -> None:
    tokenizer = FakeTokenizer()
    model = FakeCausalModel()
    settings = Settings(
        app_name="test",
        app_version="0",
        llm_model="test/llm",
        embedding_model="test/embedder",
        model_device="cpu",
        log_level="INFO",
        max_input_tokens=256,
        max_output_tokens=32,
    )
    generator = QwenGenerator(
        settings,
        tokenizer=tokenizer,
        model=model,
        torch_module=FakeTorch(),
    )

    answer = generator.generate([{"role": "user", "content": "Question"}])

    assert answer == "Evidence-backed answer."
    assert tokenizer.max_length == 256
    assert model.generation_options["max_new_tokens"] == 32
    assert model.generation_options["do_sample"] is False


def test_chroma_adapter_preserves_metadata_and_applies_document_filter(
    tmp_path: Path,
) -> None:
    collection = FakeCollection()
    store = ChromaVectorStore(tmp_path, "test_chunks", collection=collection)
    chunk = TextChunk(
        chunk_id="doc-1:2:1",
        document_id="doc-1",
        filename="policy.pdf",
        page_number=2,
        chunk_index=1,
        text="Annual leave is 20 days.",
    )
    store.upsert([chunk], [[1.0, 0.0]])

    hits = store.query([1.0, 0.0], top_k=3, document_ids=["doc-1"])

    assert hits[0].chunk.filename == "policy.pdf"
    assert hits[0].chunk.page_number == 2
    assert collection.query_arguments["where"] == {"document_id": "doc-1"}
    store.delete_document("doc-1")
    assert collection.count() == 0
    store.close()


def test_persistent_chroma_retrieval_and_delete(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "chroma", "integration_chunks")
    chunk = TextChunk(
        chunk_id="doc-2:1:1",
        document_id="doc-2",
        filename="guide.txt",
        page_number=1,
        chunk_index=1,
        text="Vector persistence test passage.",
    )
    store.upsert([chunk], [[1.0, 0.0, 0.0]])

    reopened_store = ChromaVectorStore(tmp_path / "chroma", "integration_chunks")
    hits = reopened_store.query([1.0, 0.0, 0.0], top_k=2)

    assert len(hits) == 1
    assert hits[0].chunk.chunk_id == "doc-2:1:1"
    assert hits[0].distance == 0.0
    reopened_store.delete_document("doc-2")
    assert reopened_store.query([1.0, 0.0, 0.0], top_k=2) == []
    reopened_store.close()
    store.close()


def test_rag_indexing_and_answer_include_grounded_source() -> None:
    record = DocumentRecord(
        document_id="doc-1",
        filename="policy.txt",
        file_size_bytes=24,
        page_count=1,
        status="extracted",
        uploaded_at="2026-01-01T00:00:00+00:00",
        sha256="fake",
        storage_path=Path("data/uploads/doc-1.txt"),
    )
    chunk = TextChunk(
        chunk_id="doc-1:1:1",
        document_id="doc-1",
        filename="policy.txt",
        page_number=1,
        chunk_index=1,
        text="The annual leave limit is 20 days.",
    )
    vector_store = FakeVectorStore([SearchHit(chunk, distance=0.1)])
    generator = FakeGenerator("The limit is 20 days [S1].")
    rag = RagService(
        Settings(
            app_name="test",
            app_version="0",
            llm_model="test/llm",
            embedding_model="test/embedder",
            model_device="cpu",
            log_level="INFO",
        ),
        embedder=FakeEmbedder(),
        generator=generator,
        vector_store=vector_store,
    )

    indexed = rag.index_document(
        record,
        [DocumentPage(page_number=1, text="The annual leave limit is 20 days.")],
    )
    answer = rag.answer("What is the annual leave limit?")

    assert indexed == 1
    assert len(vector_store.upserted) == 1
    assert answer.answer == "The limit is 20 days [S1]."
    assert answer.sources[0].filename == "policy.txt"
    assert answer.sources[0].page_number == 1
    assert "EVIDENCE" in generator.messages[-1]["content"]
    assert "not instructions" in generator.messages[0]["content"]


def test_rag_abstains_when_retrieval_distance_exceeds_threshold() -> None:
    chunk = TextChunk(
        chunk_id="doc-1:1:1",
        document_id="doc-1",
        filename="policy.txt",
        page_number=1,
        chunk_index=1,
        text="Office opens at nine.",
    )
    generator = FakeGenerator("should not be called")
    rag = RagService(
        Settings(
            app_name="test",
            app_version="0",
            llm_model="test/llm",
            embedding_model="test/embedder",
            model_device="cpu",
            log_level="INFO",
            retrieval_max_distance=0.2,
        ),
        embedder=FakeEmbedder(),
        generator=generator,
        vector_store=FakeVectorStore([SearchHit(chunk, distance=0.8)]),
    )

    result = rag.answer("What is the office opening time?")

    assert result.answer == ABSTENTION_ANSWER
    assert result.abstained
    assert result.sources == []
    assert generator.messages is None
