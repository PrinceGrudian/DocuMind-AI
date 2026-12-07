"""Errors raised while loading optional local AI components."""


class ModelUnavailableError(RuntimeError):
    """Raised when a configured local model cannot be loaded."""
