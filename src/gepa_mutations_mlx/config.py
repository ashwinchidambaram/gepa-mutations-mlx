"""Experiment configuration for local Apple Silicon inference."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Environment-based settings for the experiment runner."""

    model_config = {"env_prefix": "", "env_file": ".env", "extra": "ignore"}

    # HuggingFace
    hf_token: str = ""

    # Local inference backend
    mlx_model: str = "mlx-community/Qwen3-8B-4bit"
    ollama_model: str = "qwen3:8b"
    ollama_base_url: str = "http://localhost:11434"
    backend_type: str = "mlx"
    use_local_budgets: bool = True

    # Model settings (paper defaults for Qwen3-8B; kept for reference)
    gepa_model: str = "qwen/qwen3-8b"
    gepa_temperature: float = 0.6
    gepa_top_p: float = 0.95
    gepa_top_k: int = 20
    gepa_max_context: int = 4096

    # Test evaluation
    test_eval_workers: int = 1


# Paper baseline scores for comparison (Table 1: Qwen3-8B test set)
PAPER_BASELINES = {
    "qwen3-8b": {
        "baseline": {
            "hotpotqa": 42.33, "ifbench": 36.90, "hover": 35.33,
            "pupa": 80.82, "aime": 27.33, "livebench": 48.70,
            "aggregate": 45.23,
        },
        "grpo": {
            "hotpotqa": 43.33, "ifbench": 35.88, "hover": 38.67,
            "pupa": 86.66, "aime": 38.00, "livebench": 51.26,
            "aggregate": 48.91,
        },
        "miprov2": {
            "hotpotqa": 55.33, "ifbench": 36.22, "hover": 47.33,
            "pupa": 81.55, "aime": 20.00, "livebench": 46.60,
            "aggregate": 47.84,
        },
        "gepa": {
            "hotpotqa": 62.33, "ifbench": 38.61, "hover": 52.33,
            "pupa": 91.85, "aime": 32.00, "livebench": 51.95,
            "aggregate": 54.85,
        },
        "gepa_merge": {
            "hotpotqa": 64.33, "ifbench": 28.23, "hover": 51.67,
            "pupa": 86.26, "aime": 32.00, "livebench": 51.95,
            "aggregate": 52.40,
        },
    },
}

# Paper rollout budgets (Table 1)
PAPER_ROLLOUTS = {
    "gepa": {
        "hotpotqa": 6871, "ifbench": 3593, "aime": 7051,
        "hover": 2426, "livebench": 1839, "pupa": 3936,
    },
    "grpo": {
        "hotpotqa": 24000, "ifbench": 24000, "aime": 24000,
        "hover": 24000, "livebench": 24000, "pupa": 24000,
    },
}

# Paper hyperparameters
PAPER_HYPERPARAMS = {
    "minibatch_size": 3,
    "module_selection": "round_robin",
    "merge_max_invocations": 5,
    "qwen3_8b": {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "max_context": 16384,
    },
}

BENCHMARK_MAX_TOKENS = {
    "hotpotqa": 2048, "hover": 2048, "aime": 4096,
    "ifbench": 2048, "pupa": 2048, "livebench": 4096,
}

LOCAL_ROLLOUTS = {
    "gepa": {"hotpotqa": 500, "hover": 400, "aime": 500},
}

LOCAL_BASELINES: dict[str, dict[str, float]] = {}


def model_id(settings: Settings) -> str:
    if settings.backend_type == "mlx":
        return f"mlx/{settings.mlx_model}"
    return f"ollama/{settings.ollama_model}"
