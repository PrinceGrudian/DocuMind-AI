"""Lazy local Qwen causal language model inference."""

from collections.abc import Callable
from threading import Lock
from typing import Protocol

from backend.config import Settings
from backend.model_errors import ModelUnavailableError


class Generator(Protocol):
    """Common interface for local and remote answer generators."""

    @property
    def is_loaded(self) -> bool: ...

    def generate(self, messages: list[dict[str, str]]) -> str: ...


class QwenGenerator:
    """Loads Hugging Face model weights on first generation, not at API startup."""

    def __init__(
        self,
        settings: Settings,
        tokenizer: object | None = None,
        model: object | None = None,
        torch_module: object | None = None,
    ) -> None:
        self.settings = settings
        self._tokenizer = tokenizer
        self._model = model
        self._torch = torch_module
        self._lock = Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def _load(self) -> tuple[object, object, object]:
        if self.is_loaded:
            return self._tokenizer, self._model, self._torch
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ModelUnavailableError(
                "torch and transformers are required for answer generation"
            ) from exc

        device = self.settings.model_device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        try:
            tokenizer = AutoTokenizer.from_pretrained(self.settings.llm_model)
            model = AutoModelForCausalLM.from_pretrained(
                self.settings.llm_model,
                torch_dtype=dtype,
            )
            model.to(device)
            model.eval()
        except (OSError, RuntimeError, ValueError) as exc:
            raise ModelUnavailableError(
                f"Could not load language model {self.settings.llm_model}"
            ) from exc
        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model
        return tokenizer, model, torch

    def generate(self, messages: list[dict[str, str]]) -> str:
        """Generate a deterministic answer within configured token limits."""
        with self._lock:
            tokenizer, model, torch = self._load()
            try:
                prompt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                inputs = tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.settings.max_input_tokens,
                )
                inputs = {
                    name: value.to(model.device)
                    for name, value in inputs.items()
                }
                input_length = inputs["input_ids"].shape[1]
                with torch.inference_mode():
                    output = model.generate(
                        **inputs,
                        max_new_tokens=self.settings.max_output_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                answer = tokenizer.decode(
                    output[0][input_length:],
                    skip_special_tokens=True,
                ).strip()
            except (OSError, RuntimeError, ValueError) as exc:
                raise ModelUnavailableError(
                    f"Generation failed using {self.settings.llm_model}"
                ) from exc
            if not answer:
                raise ModelUnavailableError("The language model returned no answer")
            return answer


class QwenEndpointGenerator:
    """HTTP adapter for a remotely hosted Qwen-compatible inference endpoint."""

    def __init__(
        self,
        settings: Settings,
        http_post: Callable[..., object] | None = None,
    ) -> None:
        self.settings = settings
        self._http_post = http_post
        self._lock = Lock()

    @property
    def is_loaded(self) -> bool:
        """Remote models are not loaded into local application memory."""
        return False

    def generate(self, messages: list[dict[str, str]]) -> str:
        """POST chat messages to the configured remote Qwen endpoint."""
        if not messages:
            raise ModelUnavailableError("Cannot generate without chat messages")
        if not self.settings.llm_endpoint_url:
            raise ModelUnavailableError(
                "Remote Qwen endpoint URL is not configured"
            )

        payload = {
            "messages": messages,
            "max_new_tokens": self.settings.max_output_tokens,
            "temperature": self.settings.llm_temperature,
        }
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.settings.llm_endpoint_api_key:
            headers["Authorization"] = (
                f"Bearer {self.settings.llm_endpoint_api_key}"
            )

        with self._lock:
            try:
                try:
                    import httpx
                except ImportError as exc:
                    raise ModelUnavailableError(
                        "httpx is required for remote inference"
                    ) from exc

                post = self._http_post
                if post is None:
                    post = httpx.post
                response = post(
                    self.settings.llm_endpoint_url,
                    json=payload,
                    headers=headers,
                    timeout=self.settings.llm_endpoint_timeout_seconds,
                    verify=self.settings.llm_endpoint_tls_verify,
                )
                response.raise_for_status()
                body = response.json()
            except httpx.TimeoutException as exc:
                raise ModelUnavailableError(
                    "The remote Qwen endpoint timed out"
                ) from exc
            except httpx.ConnectError as exc:
                raise ModelUnavailableError(
                    "Could not connect to the remote Qwen endpoint"
                ) from exc
            except httpx.HTTPStatusError as exc:
                status_code = getattr(exc.response, "status_code", "unknown")
                raise ModelUnavailableError(
                    f"The remote Qwen endpoint returned HTTP {status_code}"
                ) from exc
            except httpx.RequestError as exc:
                raise ModelUnavailableError(
                    "The remote Qwen endpoint request failed"
                ) from exc
            except ValueError as exc:
                raise ModelUnavailableError(
                    "The remote Qwen endpoint returned invalid JSON"
                ) from exc
            except (OSError, RuntimeError) as exc:
                raise ModelUnavailableError(
                    "The remote Qwen endpoint request failed"
                ) from exc

        if not isinstance(body, dict):
            raise ModelUnavailableError(
                "The remote Qwen endpoint returned an invalid response"
            )
        answer = body.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise ModelUnavailableError(
                "The remote Qwen endpoint response had no answer"
            )
        return answer.strip()


def create_generator(settings: Settings) -> Generator:
    """Select the configured local or HTTP-based Qwen provider."""
    if settings.llm_provider == "local":
        return QwenGenerator(settings)
    if settings.llm_provider == "endpoint":
        return QwenEndpointGenerator(settings)
    raise ValueError(
        f"Unsupported Qwen provider: {settings.llm_provider}"
    )
