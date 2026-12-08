"""Tests for the initial system API endpoints."""

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app


def make_client() -> TestClient:
    settings = Settings(
        app_name="DocuMind Test",
        app_version="0.0.1",
        llm_model="test/llm",
        embedding_model="test/embeddings",
        model_device="cpu",
        log_level="INFO",
    )
    return TestClient(create_app(settings))


def test_health_reports_application_status() -> None:
    response = make_client().get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "application": "DocuMind Test",
        "version": "0.0.1",
    }


def test_model_info_reports_configuration_without_loading_models() -> None:
    response = make_client().get("/model-info")

    assert response.status_code == 200
    assert response.json() == {
        "llm_model": "test/llm",
        "llm_provider": "local",
        "embedding_model": "test/embeddings",
        "device": "cpu",
        "model_loaded": False,
        "embedding_model_loaded": False,
        "embedding_dimension": None,
        "loading_strategy": "on-demand",
    }
