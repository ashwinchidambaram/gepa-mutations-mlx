"""dspy.LM adapter for local inference.

Provides get_dspy_lm() which returns an appropriate dspy.LM instance:
- For "ollama" backend: uses dspy's built-in ollama_chat support
- For "mlx" backend: wraps our MLXBackend in a minimal dspy.LM subclass

The adapter is only used for AIME benchmark (dspy.ChainOfThought(MathSolverSignature)).
"""

from __future__ import annotations

from typing import Any

import dspy


def get_dspy_lm(
    backend_type: str,
    mlx_model: str = "mlx-community/Qwen3-8B-4bit",
    ollama_model: str = "qwen3:8b",
    ollama_base_url: str = "http://localhost:11434",
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    max_tokens: int = 4096,
) -> dspy.LM:
    """Get an appropriate dspy.LM for the configured backend.

    For ollama backend: uses dspy.LM("ollama_chat/<model>") which is
    natively supported by dspy with <5ms overhead per call.

    For mlx backend: wraps our MLXBackend. This uses a lightweight
    subclass that routes through our local inference.
    """
    if backend_type == "ollama":
        return dspy.LM(
            f"ollama_chat/{ollama_model}",
            api_base=ollama_base_url,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )

    # MLX backend: wrap in a dspy.LM subclass
    return MLXDspyLM(
        model_path=mlx_model,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_tokens=max_tokens,
    )


class MLXDspyLM(dspy.LM):
    """Minimal dspy.LM subclass routing to our MLX backend.

    Overrides __call__ to intercept dspy's inference path and route
    through our local MLXBackend. This is used for AIME benchmark's
    dspy.ChainOfThought integration.
    """

    def __init__(
        self,
        model_path: str = "mlx-community/Qwen3-8B-4bit",
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        max_tokens: int = 4096,
    ) -> None:
        # Initialize parent with a model string that dspy won't try to route
        super().__init__(
            model=f"mlx/{model_path}",
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )
        self._model_path = model_path
        self._top_k = top_k
        self._backend = None

    def _get_backend(self):
        """Lazy-load the MLX backend singleton."""
        if self._backend is None:
            from gepa_mutations_mlx.models import get_backend
            self._backend = get_backend(self._model_path, "mlx")
        return self._backend

    def __call__(self, prompt: str | None = None, messages: list[dict] | None = None, **kwargs: Any) -> list[dict[str, Any]]:
        """Route dspy inference through our MLX backend.

        dspy.LM.__call__ expects to return a list of completion dicts,
        each with a "text" key for the generated content.
        """
        # Build messages from prompt or use provided messages
        if messages is None:
            messages = []
        if prompt and not messages:
            messages = [{"role": "user", "content": prompt}]

        # Get generation parameters (dspy may pass overrides in kwargs)
        temperature = kwargs.get("temperature", self.kwargs.get("temperature", 0.6))
        top_p = kwargs.get("top_p", self.kwargs.get("top_p", 0.95))
        max_tokens = kwargs.get("max_tokens", self.kwargs.get("max_tokens", 4096))

        backend = self._get_backend()
        result = backend.generate(
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            top_k=self._top_k,
        )

        # dspy expects list of completion dicts
        # Track in history for dspy's caching/inspection
        outputs = [result]
        self.history.append({
            "prompt": prompt,
            "messages": messages,
            "kwargs": kwargs,
            "outputs": outputs,
        })

        return outputs
