"""Environment-backed application configuration."""

from dataclasses import dataclass
from functools import lru_cache
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Runtime settings shared by the API and its services."""

    app_name: str
    app_version: str
    llm_model: str
    embedding_model: str
    model_device: str
    log_level: str
    llm_provider: str = "local"
    llm_endpoint_url: str = ""
    llm_endpoint_api_key: str | None = None
    llm_endpoint_timeout_seconds: float = 120.0
    llm_endpoint_tls_verify: bool = True
    llm_temperature: float = 0.0
    upload_dir: Path = Path("data/uploads")
    database_path: Path = Path("database/documind.db")
    max_upload_bytes: int = 20 * 1024 * 1024
    chroma_path: Path = Path("data/chroma")
    chroma_collection: str = "documind_chunks"
    chunk_size_words: int = 250
    chunk_overlap_words: int = 40
    retrieval_top_k: int = 5
    retrieval_max_distance: float = 0.7
    max_input_tokens: int = 8192
    max_output_tokens: int = 512


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings from environment variables, using local defaults."""
    llm_provider = os.getenv(
        "DOCUMIND_LLM_PROVIDER", "local"
    ).strip().lower()
    try:
        llm_endpoint_timeout_seconds = float(
            os.getenv("DOCUMIND_LLM_ENDPOINT_TIMEOUT_SECONDS", "120")
        )
    except ValueError as exc:
        raise ValueError(
            "DOCUMIND_LLM_ENDPOINT_TIMEOUT_SECONDS must be a number"
        ) from exc
    try:
        llm_temperature = float(
            os.getenv("DOCUMIND_LLM_TEMPERATURE", "0.0")
        )
    except ValueError as exc:
        raise ValueError(
            "DOCUMIND_LLM_TEMPERATURE must be a number"
        ) from exc
    llm_endpoint_tls_verify_raw = os.getenv(
        "DOCUMIND_LLM_ENDPOINT_TLS_VERIFY", "true"
    ).strip().lower()
    if llm_endpoint_tls_verify_raw in {"1", "true", "yes", "on"}:
        llm_endpoint_tls_verify = True
    elif llm_endpoint_tls_verify_raw in {"0", "false", "no", "off"}:
        llm_endpoint_tls_verify = False
    else:
        raise ValueError(
            "DOCUMIND_LLM_ENDPOINT_TLS_VERIFY must be true or false"
        )

    settings = Settings(
        app_name=os.getenv("DOCUMIND_APP_NAME", "DocuMind AI"),
        app_version=os.getenv("DOCUMIND_APP_VERSION", "0.1.0"),
        llm_model=os.getenv(
            "DOCUMIND_LLM_MODEL", "Qwen/Qwen2.5-3B-Instruct"
        ),
        embedding_model=os.getenv(
            "DOCUMIND_EMBEDDING_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2",
        ),
        model_device=os.getenv("DOCUMIND_MODEL_DEVICE", "auto").lower(),
        log_level=os.getenv("DOCUMIND_LOG_LEVEL", "INFO").upper(),
        llm_provider=llm_provider,
        llm_endpoint_url=os.getenv(
            "DOCUMIND_LLM_ENDPOINT_URL", ""
        ).strip(),
        llm_endpoint_api_key=os.getenv(
            "DOCUMIND_LLM_ENDPOINT_API_KEY"
        ),
        llm_endpoint_timeout_seconds=llm_endpoint_timeout_seconds,
        llm_endpoint_tls_verify=llm_endpoint_tls_verify,
        llm_temperature=llm_temperature,
        upload_dir=Path(os.getenv("DOCUMIND_UPLOAD_DIR", "data/uploads")),
        database_path=Path(
            os.getenv("DOCUMIND_DATABASE_PATH", "database/documind.db")
        ),
        max_upload_bytes=int(
            os.getenv("DOCUMIND_MAX_UPLOAD_BYTES", str(20 * 1024 * 1024))
        ),
        chroma_path=Path(os.getenv("DOCUMIND_CHROMA_PATH", "data/chroma")),
        chroma_collection=os.getenv(
            "DOCUMIND_CHROMA_COLLECTION", "documind_chunks"
        ),
        chunk_size_words=int(os.getenv("DOCUMIND_CHUNK_SIZE_WORDS", "250")),
        chunk_overlap_words=int(
            os.getenv("DOCUMIND_CHUNK_OVERLAP_WORDS", "40")
        ),
        retrieval_top_k=int(os.getenv("DOCUMIND_RETRIEVAL_TOP_K", "5")),
        retrieval_max_distance=float(
            os.getenv("DOCUMIND_RETRIEVAL_MAX_DISTANCE", "0.7")
        ),
        max_input_tokens=int(os.getenv("DOCUMIND_MAX_INPUT_TOKENS", "8192")),
        max_output_tokens=int(os.getenv("DOCUMIND_MAX_OUTPUT_TOKENS", "512")),
    )
    if settings.log_level not in logging.getLevelNamesMapping():
        raise ValueError(f"Invalid DOCUMIND_LOG_LEVEL: {settings.log_level}")
    if settings.max_upload_bytes <= 0:
        raise ValueError("DOCUMIND_MAX_UPLOAD_BYTES must be greater than zero")
    if settings.model_device not in {"auto", "cpu", "cuda"}:
        raise ValueError("DOCUMIND_MODEL_DEVICE must be auto, cpu, or cuda")
    if settings.llm_provider not in {"local", "endpoint"}:
        raise ValueError("DOCUMIND_LLM_PROVIDER must be local or endpoint")
    if settings.llm_endpoint_timeout_seconds <= 0:
        raise ValueError(
            "DOCUMIND_LLM_ENDPOINT_TIMEOUT_SECONDS must be greater than zero"
        )
    if not 0 <= settings.llm_temperature <= 2:
        raise ValueError("DOCUMIND_LLM_TEMPERATURE must be between zero and two")
    if settings.llm_provider == "endpoint":
        if not settings.llm_endpoint_url:
            raise ValueError(
                "DOCUMIND_LLM_ENDPOINT_URL is required for endpoint provider"
            )
        if not settings.llm_endpoint_url.startswith(
            ("http://", "https://")
        ):
            raise ValueError(
                "DOCUMIND_LLM_ENDPOINT_URL must use http:// or https://"
            )
    if settings.chunk_size_words <= 0:
        raise ValueError("DOCUMIND_CHUNK_SIZE_WORDS must be greater than zero")
    if not 0 <= settings.chunk_overlap_words < settings.chunk_size_words:
        raise ValueError(
            "DOCUMIND_CHUNK_OVERLAP_WORDS must be non-negative and smaller "
            "than DOCUMIND_CHUNK_SIZE_WORDS"
        )
    if settings.retrieval_top_k <= 0:
        raise ValueError("DOCUMIND_RETRIEVAL_TOP_K must be greater than zero")
    if not 0 <= settings.retrieval_max_distance <= 2:
        raise ValueError(
            "DOCUMIND_RETRIEVAL_MAX_DISTANCE must be between zero and two"
        )
    if settings.max_input_tokens <= 0 or settings.max_output_tokens <= 0:
        raise ValueError("Model token limits must be greater than zero")
    return settings
