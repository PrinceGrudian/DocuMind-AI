"""Shared frontend configuration and API request error handling."""

import os

import requests


def get_api_timeout_seconds() -> int:
    value = os.getenv("DOCUMIND_API_TIMEOUT_SECONDS", "120")
    try:
        timeout_seconds = int(value)
    except ValueError as exc:
        raise ValueError("must be a positive integer") from exc
    if timeout_seconds <= 0:
        raise ValueError("must be a positive integer")
    return timeout_seconds


def get_max_upload_bytes() -> int:
    value = os.getenv("DOCUMIND_MAX_UPLOAD_BYTES", str(20 * 1024 * 1024))
    try:
        max_upload_bytes = int(value)
    except ValueError as exc:
        raise ValueError("must be a positive integer") from exc
    if max_upload_bytes <= 0:
        raise ValueError("must be a positive integer")
    return max_upload_bytes


def request_exception_message(
    operation: str, exc: requests.RequestException
) -> str:
    if isinstance(exc, requests.Timeout):
        return (
            f"{operation} timed out. The backend may be waking up or processing "
            "a request. Please wait and try again; you can increase "
            "DOCUMIND_API_TIMEOUT_SECONDS if needed."
        )
    if isinstance(exc, requests.ConnectionError):
        return (
            f"Could not connect to the backend while {operation}. Check the "
            "Backend URL and confirm that the service is running."
        )
    return (
        f"{operation} failed. Please retry; if the issue persists, "
        "check the backend status."
    )
