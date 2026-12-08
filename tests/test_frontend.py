"""Tests for frontend API configuration and error messages."""

import requests
import pytest

from frontend.api import (
    get_api_timeout_seconds,
    get_max_upload_bytes,
    request_exception_message,
)


def test_api_timeout_defaults_to_120_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DOCUMIND_API_TIMEOUT_SECONDS", raising=False)

    assert get_api_timeout_seconds() == 120


def test_api_timeout_uses_positive_integer_environment_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOCUMIND_API_TIMEOUT_SECONDS", "45")

    assert get_api_timeout_seconds() == 45


@pytest.mark.parametrize("value", ["not-a-number", "0", "-1"])
def test_api_timeout_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("DOCUMIND_API_TIMEOUT_SECONDS", value)

    with pytest.raises(ValueError, match="positive integer"):
        get_api_timeout_seconds()


def test_upload_limit_defaults_to_twenty_mib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DOCUMIND_MAX_UPLOAD_BYTES", raising=False)

    assert get_max_upload_bytes() == 20 * 1024 * 1024


@pytest.mark.parametrize("value", ["not-a-number", "0", "-1"])
def test_upload_limit_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("DOCUMIND_MAX_UPLOAD_BYTES", value)

    with pytest.raises(ValueError, match="positive integer"):
        get_max_upload_bytes()


def test_timeout_error_suggests_retrying_and_configuration() -> None:
    message = request_exception_message(
        "Loading the document library", requests.Timeout("read timed out")
    )

    assert "waking up or processing" in message
    assert "DOCUMIND_API_TIMEOUT_SECONDS" in message
    assert "try again" in message


def test_connection_error_points_to_backend_url_and_service() -> None:
    message = request_exception_message(
        "Checking API health", requests.ConnectionError("connection refused")
    )

    assert "Backend URL" in message
    assert "service is running" in message


def test_unexpected_request_error_does_not_expose_raw_details() -> None:
    message = request_exception_message(
        "Sending a chat message",
        requests.RequestException("sensitive transport details"),
    )

    assert "sensitive transport details" not in message
    assert "check the backend status" in message
