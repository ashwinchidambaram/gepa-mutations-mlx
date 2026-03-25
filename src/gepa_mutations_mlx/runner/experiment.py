"""Experiment runner for GEPA benchmarks — local MLX edition.

Uses gepa.api.optimize() with local MLX/Ollama backends instead of OpenRouter.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import dspy
from gepa.api import optimize
from rich.console import Console

from gepa_mutations_mlx.benchmarks.evaluators import get_adapter
from gepa_mutations_mlx.benchmarks.loader import load_benchmark
from gepa_mutations_mlx.config import LOCAL_ROLLOUTS, PAPER_ROLLOUTS, Settings, model_id
from gepa_mutations_mlx.runner.callbacks import MetricsCallback
from gepa_mutations_mlx.storage.local import save_result

console = Console()

# Default seeds for multi-seed experiments (5 independent runs)
DEFAULT_SEEDS = [42, 123, 456, 789, 1024]

# Initial seed prompt for optimization
SEED_PROMPT = (
    "Solve the math problem carefully. Break down the steps and provide "
    "the final answer as a single number."
)

# Benchmark-specific seed prompts
BENCHMARK_SEED_PROMPTS = {
    "aime": SEED_PROMPT,
    "livebench": (
        "Solve the math problem step by step. Provide the final answer in the exact "
        "format requested (number, expression, comma-separated list, etc.)."
    ),
    "hotpotqa": (
        "Answer the question by reasoning step by step through the provided context. "
        "Give a concise, factual answer."
    ),
    "ifbench": (
        "Follow the instructions carefully, ensuring you satisfy all the given constraints. "
        "Provide a complete response that meets every requirement."
    ),
    "hover": (
        "Determine whether the given claim is SUPPORTED or NOT_SUPPORTED based on the "
        "provided evidence. Reason through the evidence step by step."
    ),
    "pupa": (
        "Rewrite the user's query to remove all personally identifiable information (PII) "
        "such as names, addresses, phone numbers, and emails. Replace PII with generic "
        "placeholders while preserving the query's meaning and intent."
    ),
}


@dataclass
class TestEvalResult:
    """Per-example test evaluation results for bootstrap CIs and paired comparisons."""

    score: float
    example_scores: list[float] = field(default_factory=list)
    example_ids: list[str] = field(default_factory=list)


@dataclass
class ExperimentResult:
    """Result of a single GEPA experiment run."""

    benchmark: str
    seed: int
    test_score: float
    val_score: float
    best_prompt: dict[str, str]
    rollout_count: int
    config_snapshot: dict[str, Any]
    wall_clock_seconds: float
    method: str = "gepa"
    metrics: dict[str, Any] | None = None
    all_candidates: list[dict[str, str]] = field(default_factory=list)
    test_example_scores: list[float] = field(default_factory=list)
    test_example_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark": self.benchmark,
            "method": self.method,
            "seed": self.seed,
            "test_score": self.test_score,
            "val_score": self.val_score,
            "best_prompt": self.best_prompt,
            "rollout_count": self.rollout_count,
            "wall_clock_seconds": self.wall_clock_seconds,
            "num_candidates": len(self.all_candidates),
            "test_example_scores": self.test_example_scores,
            "test_example_ids": self.test_example_ids,
        }


class ExperimentRunner:
    """Orchestrates GEPA experiments on benchmarks using the optimize() API."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()

    def _build_task_lm(self) -> dspy.LM:
        from gepa_mutations_mlx.base import build_task_lm
        return build_task_lm(self.settings)

    def _build_reflection_lm(self, benchmark: str = "hotpotqa"):
        from gepa_mutations_mlx.base import build_reflection_lm_for_benchmark
        return build_reflection_lm_for_benchmark(self.settings, benchmark)

    def _build_qa_task_lm(self, benchmark: str = "hotpotqa"):
        from gepa_mutations_mlx.base import build_qa_task_lm
        return build_qa_task_lm(self.settings, benchmark)

    def _get_seed_prompt(self, benchmark: str) -> str:
        return BENCHMARK_SEED_PROMPTS.get(benchmark, SEED_PROMPT)

    def _uses_dspy(self, benchmark: str) -> bool:
        return benchmark == "aime"

    def run(
        self,
        benchmark: str,
        seed: int = 42,
        subset: int | None = None,
        use_merge: bool = True,
        max_metric_calls: int | None = None,
        dry_run: bool = False,
    ) -> ExperimentResult:
        start_time = time.time()

        console.print(f"[bold]Loading benchmark: {benchmark}[/bold]")
        data = load_benchmark(benchmark, seed=0)
        console.print(
            f"  Train: {len(data.train)}, Val: {len(data.val)}, Test: {len(data.test)}"
        )

        trainset = data.train[:subset] if subset else data.train
        valset = data.val[:subset] if subset else data.val
        testset = data.test

        if dry_run:
            console.print("[green]Dry run: config validated, data loaded successfully.[/green]")
            return ExperimentResult(
                benchmark=benchmark,
                seed=seed,
                test_score=0.0,
                val_score=0.0,
                best_prompt={"system_prompt": self._get_seed_prompt(benchmark)},
                rollout_count=0,
                config_snapshot=self._config_snapshot(benchmark, seed, subset, use_merge),
                wall_clock_seconds=0.0,
            )

        if self._uses_dspy(benchmark):
            task_lm = self._build_task_lm()
            dspy.configure(lm=task_lm)
            adapter = get_adapter(benchmark)
        else:
            qa_lm = self._build_qa_task_lm(benchmark)
            adapter = get_adapter(benchmark, task_lm=qa_lm)

        reflection_lm = self._build_reflection_lm(benchmark)

        if max_metric_calls is None:
            if self.settings.use_local_budgets:
                max_metric_calls = LOCAL_ROLLOUTS.get("gepa", {}).get(benchmark, 500)
            else:
                max_metric_calls = PAPER_ROLLOUTS["gepa"].get(benchmark, 5000)

        metrics_cb = MetricsCallback(benchmark=benchmark, seed=seed)
        seed_prompt = self._get_seed_prompt(benchmark)
        seed_candidate = {"system_prompt": seed_prompt}

        model_short = self.settings.mlx_model.split("/")[-1].lower() if self.settings.backend_type == "mlx" else self.settings.ollama_model
        run_dir = f"runs/{model_short}/{benchmark}/gepa/{seed}/gepa_state"

        console.print(f"[bold]Running GEPA optimization[/bold]")
        console.print(f"  Benchmark: {benchmark}, Seed: {seed}")
        console.print(f"  Model: {model_id(self.settings)}")
        console.print(f"  Rollout budget: {max_metric_calls}")
        console.print(f"  Merge: {use_merge}")

        result = optimize(
            seed_candidate=seed_candidate,
            trainset=trainset,
            valset=valset,
            adapter=adapter,
            reflection_lm=reflection_lm,
            candidate_selection_strategy="pareto",
            frontier_type="instance",
            skip_perfect_score=True,
            perfect_score=1.0,
            module_selector="round_robin",
            use_merge=use_merge,
            max_merge_invocations=5,
            max_metric_calls=max_metric_calls,
            cache_evaluation=True,
            seed=seed,
            run_dir=run_dir,
            callbacks=[metrics_cb],
            display_progress_bar=True,
            raise_on_exception=True,
        )

        best_prompt = result.best_candidate
        if isinstance(best_prompt, str):
            best_prompt = {"system_prompt": best_prompt}
        val_score = result.val_aggregate_scores[result.best_idx]

        console.print(f"\n[bold green]Optimization complete![/bold green]")
        console.print(f"  Best val score: {val_score:.4f}")
        console.print(f"  Candidates explored: {result.num_candidates}")

        console.print(f"\n[bold]Evaluating on test set ({len(testset)} examples)...[/bold]")
        from gepa_mutations_mlx.base import evaluate_on_test
        test_eval = evaluate_on_test(benchmark, best_prompt, testset, self.settings)
        console.print(f"  Test score: {test_eval.score:.4f} ({test_eval.score * 100:.2f}%)")

        wall_clock = time.time() - start_time

        exp_result = ExperimentResult(
            benchmark=benchmark,
            seed=seed,
            test_score=test_eval.score,
            val_score=val_score,
            best_prompt=best_prompt,
            rollout_count=result.total_metric_calls or 0,
            config_snapshot=self._config_snapshot(benchmark, seed, subset, use_merge),
            wall_clock_seconds=wall_clock,
            method="gepa",
            metrics=metrics_cb.metrics.to_dict(),
            all_candidates=result.candidates,
            test_example_scores=test_eval.example_scores,
            test_example_ids=test_eval.example_ids,
        )

        save_result(
            benchmark=benchmark,
            seed=seed,
            result_data=exp_result.to_dict(),
            config_data=exp_result.config_snapshot,
            metrics_data=exp_result.metrics,
            model_short_name=model_short,
        )
        console.print(f"  Results saved to runs/{model_short}/{benchmark}/gepa/{seed}/")

        return exp_result

    def run_multi_seed(
        self,
        benchmark: str,
        seeds: list[int] | None = None,
        subset: int | None = None,
        use_merge: bool = True,
    ) -> list[ExperimentResult]:
        seeds = seeds or DEFAULT_SEEDS
        results = []

        for i, seed in enumerate(seeds):
            console.print(f"\n{'='*60}")
            console.print(f"[bold]Seed {i+1}/{len(seeds)}: {seed}[/bold]")
            console.print(f"{'='*60}")
            result = self.run(
                benchmark=benchmark,
                seed=seed,
                subset=subset,
                use_merge=use_merge,
            )
            results.append(result)

        test_scores = [r.test_score for r in results]
        mean_score = sum(test_scores) / len(test_scores)
        console.print(f"\n{'='*60}")
        console.print(f"[bold]Multi-seed summary for {benchmark}[/bold]")
        console.print(f"  Seeds: {seeds}")
        console.print(f"  Scores: {[f'{s:.4f}' for s in test_scores]}")
        console.print(f"  Mean: {mean_score:.4f} ({mean_score * 100:.2f}%)")
        console.print(f"{'='*60}")

        return results

    def _config_snapshot(
        self, benchmark: str, seed: int, subset: int | None, use_merge: bool
    ) -> dict[str, Any]:
        rollout_source = LOCAL_ROLLOUTS if self.settings.use_local_budgets else PAPER_ROLLOUTS
        return {
            "benchmark": benchmark,
            "seed": seed,
            "subset": subset,
            "use_merge": use_merge,
            "model": model_id(self.settings),
            "backend_type": self.settings.backend_type,
            "temperature": self.settings.gepa_temperature,
            "top_p": self.settings.gepa_top_p,
            "top_k": self.settings.gepa_top_k,
            "max_context": self.settings.gepa_max_context,
            "rollout_budget": rollout_source.get("gepa", {}).get(benchmark),
            "candidate_selection": "pareto",
            "frontier_type": "instance",
            "module_selector": "round_robin",
            "skip_perfect_score": True,
            "perfect_score": 1.0,
            "max_merge_invocations": 5,
            "cache_evaluation": True,
        }
