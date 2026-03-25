"""Ollama HTTP backend for models unavailable in MLX format."""

from __future__ import annotations

import time
from typing import Any

import httpx


class OllamaBackend:
    """Ollama backend via OpenAI-compatible /v1/chat/completions endpoint."""

    def __init__(
        self,
        model: str = "qwen3:8b",
        base_url: str = "http://localhost:11434",
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")

    @property
    def model_name(self) -> str:
        return self._model

    def is_loaded(self) -> bool:
        """Check if Ollama is reachable."""
        try:
            resp = httpx.get(f"{self._base_url}/api/tags", timeout=5.0)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def generate(
        self,
        messages: list[dict],
        temperature: float = 0.6,
        top_p: float = 0.95,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> str:
        """POST to Ollama's OpenAI-compatible endpoint with retries."""
        url = f"{self._base_url}/v1/chat/completions"
        payload = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }

        last_error = None
        for attempt in range(3):
            try:
                resp = httpx.post(url, json=payload, timeout=300.0)
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"]
            except (httpx.HTTPError, KeyError, IndexError) as e:
                last_error = e
                if attempt < 2:
                    time.sleep(2 ** attempt)

        raise ConnectionError(
            f"Ollama request failed after 3 attempts: {last_error}"
        ) from last_error

    def __repr__(self) -> str:
        return f"OllamaBackend(model={self._model!r}, base_url={self._base_url!r})"
