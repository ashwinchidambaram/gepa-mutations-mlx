"""Model abstraction layer — singleton registry for MLX/Ollama backends."""

from __future__ import annotations

from typing import Any

from gepa_mutations_mlx.models.base import LocalLM, ModelBackend

_backend_instance: ModelBackend | None = None


def get_backend(
    model_path: str = "mlx-community/Qwen3-8B-4bit",
    backend_type: str = "mlx",
    **kwargs: Any,
) -> ModelBackend:
    """Return a singleton backend, loading on first call.

    Critical for 16GB constraint — model loaded exactly once, shared everywhere.
    """
    global _backend_instance
    if _backend_instance is not None:
        return _backend_instance

    if backend_type == "mlx":
        from gepa_mutations_mlx.models.mlx_backend import MLXBackend
        backend = MLXBackend(model_path=model_path)
        backend.load()
    elif backend_type == "ollama":
        from gepa_mutations_mlx.models.ollama_backend import OllamaBackend
        backend = OllamaBackend(
            model=kwargs.get("ollama_model", model_path),
            base_url=kwargs.get("base_url", "http://localhost:11434"),
        )
    else:
        raise ValueError(f"Unknown backend_type: {backend_type!r}. Use 'mlx' or 'ollama'.")

    _backend_instance = backend
    return _backend_instance


def clear_backend() -> None:
    """Release the model from memory."""
    global _backend_instance
    _backend_instance = None


__all__ = ["get_backend", "clear_backend", "LocalLM", "ModelBackend"]
