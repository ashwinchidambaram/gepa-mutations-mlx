from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class ModelBackend(Protocol):
    """Protocol for model backends that handle inference."""

    @property
    def model_name(self) -> str:
        """Return the name of the underlying model."""
        ...

    def is_loaded(self) -> bool:
        """Return True if the model is loaded and ready for inference."""
        ...

    def generate(
        self,
        messages: list[dict],
        temperature: float,
        top_p: float,
        max_tokens: int,
        **kwargs: Any,
    ) -> str:
        """Generate a response given a list of chat messages."""
        ...


class LocalLM:
    """Wraps a ModelBackend to satisfy GEPA's LanguageModel protocol.

    GEPA expects a callable with signature:
        __call__(prompt: str | list[dict[str, Any]]) -> str
    """

    def __init__(
        self,
        backend: ModelBackend,
        temperature: float = 0.6,
        max_tokens: int = 2048,
        top_p: float = 0.95,
        top_k: int = 20,
    ) -> None:
        self.backend = backend
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.top_k = top_k

    def __call__(self, prompt: str | list[dict[str, Any]]) -> str:
        """Generate a response from a prompt string or list of chat messages.

        If prompt is a str, it is wrapped into a single user message.
        If prompt is a list of dicts, content fields that are themselves lists
        (e.g. multimodal content parts from GEPA's InstructionProposalSignature)
        are flattened to plain strings by joining text parts.
        """
        if isinstance(prompt, str):
            messages: list[dict] = [{"role": "user", "content": prompt}]
        else:
            messages = []
            for message in prompt:
                content = message.get("content")
                if isinstance(content, list):
                    # Flatten multimodal content parts to a single string.
                    # Each part may be a dict with a "text" key, or a plain string.
                    text_parts: list[str] = []
                    for part in content:
                        if isinstance(part, dict):
                            text = part.get("text", "")
                            if text:
                                text_parts.append(text)
                        elif isinstance(part, str):
                            text_parts.append(part)
                    messages.append(
                        {**message, "content": "\n".join(text_parts)}
                    )
                else:
                    messages.append(message)

        return self.backend.generate(
            messages,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            top_k=self.top_k,
        )

    def __repr__(self) -> str:
        return (
            f"LocalLM(model={self.backend.model_name!r}, "
            f"temperature={self.temperature}, "
            f"max_tokens={self.max_tokens}, "
            f"top_p={self.top_p}, "
            f"top_k={self.top_k})"
        )
