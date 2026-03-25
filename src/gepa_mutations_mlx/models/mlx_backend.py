"""MLX inference backend for Apple Silicon."""

from __future__ import annotations

import re
import threading
from typing import Any


class MLXBackend:
    """Direct MLX inference via mlx_lm.load() + mlx_lm.generate().

    CRITICAL DESIGN DECISIONS:
    1. Thinking tokens MUST be disabled via enable_thinking=False in apply_chat_template()
    2. top_k requires explicit make_sampler() — cannot be passed as kwarg to generate()
    3. Thread lock for safety (MLX is single-GPU, not thread-safe)
    """

    def __init__(self, model_path: str = "mlx-community/Qwen3-8B-4bit") -> None:
        self._model_path = model_path
        self._model = None
        self._tokenizer = None
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._model_path

    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load model and tokenizer. Call once, share everywhere."""
        if self._model is not None:
            return
        import mlx_lm
        loaded = mlx_lm.load(self._model_path)
        self._model = loaded[0]
        self._tokenizer = loaded[1]

    def generate(
        self,
        messages: list[dict],
        temperature: float = 0.6,
        top_p: float = 0.95,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> str:
        with self._lock:
            if not self.is_loaded():
                self.load()

            assert self._model is not None
            assert self._tokenizer is not None

            # 1. Apply chat template with thinking DISABLED
            formatted = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )

            # 2. Build sampler explicitly (top_k cannot be passed as kwarg)
            from mlx_lm.sample_utils import make_sampler
            top_k = kwargs.get("top_k", 20)
            sampler = make_sampler(temp=temperature, top_p=top_p, top_k=top_k)

            # 3. Generate
            import mlx_lm
            result = mlx_lm.generate(
                self._model,
                self._tokenizer,
                prompt=formatted,
                max_tokens=max_tokens,
                sampler=sampler,
            )

            # 4. Strip any residual <think>...</think> blocks (safety net)
            result = re.sub(r"<think>.*?</think>", "", result, flags=re.DOTALL).strip()

            return result

    def __repr__(self) -> str:
        loaded = "loaded" if self.is_loaded() else "not loaded"
        return f"MLXBackend(model={self._model_path!r}, {loaded})"
