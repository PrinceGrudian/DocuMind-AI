"""Lazy Sentence Transformers embedding generation."""

from threading import Lock

from backend.model_errors import ModelUnavailableError


class SentenceTransformerEmbedder:
    """Loads a sentence-transformer only when the first embedding is requested."""

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        model: object | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._model = model
        self._dimension: int | None = None
        self._lock = Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def dimension(self) -> int | None:
        return self._dimension

    def _load_model(self) -> object:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ModelUnavailableError(
                    "sentence-transformers is not installed; install requirements.txt"
                ) from exc
            try:
                device = None if self.device == "auto" else self.device
                self._model = SentenceTransformer(
                    self.model_name,
                    device=device,
                )
            except (OSError, RuntimeError, ValueError) as exc:
                raise ModelUnavailableError(
                    f"Could not load embedding model {self.model_name}"
                ) from exc
        return self._model

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Return normalized embedding vectors for the supplied texts."""
        if not texts:
            return []
        with self._lock:
            model = self._load_model()
            try:
                vectors = model.encode(
                    texts,
                    batch_size=32,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            except (OSError, RuntimeError, ValueError) as exc:
                raise ModelUnavailableError(
                    f"Embedding generation failed for {self.model_name}"
                ) from exc
            if hasattr(vectors, "tolist"):
                result = vectors.tolist()
            else:
                result = [list(vector) for vector in vectors]
            if len(result) != len(texts) or not result or not result[0]:
                raise ModelUnavailableError(
                    "Embedding model returned an unexpected vector shape"
                )
            self._dimension = len(result[0])
            return [[float(value) for value in vector] for vector in result]
