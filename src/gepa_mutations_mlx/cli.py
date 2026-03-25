"""CLI entry point for gepa-mutations-mlx."""

from __future__ import annotations

from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(name="gepa-mutations-mlx", help="Run GEPA experiments locally on Apple Silicon.")
console = Console()


@app.command()
def run(
    benchmark: str = typer.Argument(
        help="Benchmark to run (hotpotqa, ifbench, aime, livebench, hover, pupa)"
    ),
    seed: int = typer.Option(42, help="Random seed for the experiment"),
    seeds: Optional[str] = typer.Option(
        None, help="Comma-separated seeds for multi-seed runs (e.g. 42,123,456)"
    ),
    subset: Optional[int] = typer.Option(None, help="Use only N examples (for quick testing)"),
    no_merge: bool = typer.Option(False, help="Run without merge strategy"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate config without running"),
    max_metric_calls: Optional[int] = typer.Option(
        None, help="Override rollout budget"
    ),
    backend: str = typer.Option("mlx", help="Backend: mlx or ollama"),
    model: Optional[str] = typer.Option(None, help="Override model path"),
):
    """Run a GEPA experiment on a benchmark."""
    from gepa_mutations_mlx.config import Settings
    from gepa_mutations_mlx.runner.experiment import ExperimentRunner

    settings = Settings()
    if backend:
        settings.backend_type = backend
    if model:
        if backend == "ollama":
            settings.ollama_model = model
        else:
            settings.mlx_model = model

    runner = ExperimentRunner(settings=settings)

    if seeds:
        seed_list = [int(s.strip()) for s in seeds.split(",")]
        results = runner.run_multi_seed(
            benchmark=benchmark,
            seeds=seed_list,
            subset=subset,
            use_merge=not no_merge,
        )
        _print_results_table(results)
    else:
        result = runner.run(
            benchmark=benchmark,
            seed=seed,
            subset=subset,
            use_merge=not no_merge,
            max_metric_calls=max_metric_calls,
            dry_run=dry_run,
        )
        if not dry_run:
            console.print(f"\nTest score: {result.test_score * 100:.2f}%")


@app.command(name="run-mutation")
def run_mutation_cmd(
    mutation: str = typer.Argument(help="Mutation name: best_of_k, contrastive_reflection, failure_stratified_k"),
    benchmark: str = typer.Argument(help="Benchmark name"),
    seed: int = typer.Option(42, help="Random seed"),
    subset: Optional[int] = typer.Option(None, help="Use only N examples"),
    max_metric_calls: Optional[int] = typer.Option(None, help="Override rollout budget"),
    k: int = typer.Option(3, help="K value for best-of-K mutations"),
    backend: str = typer.Option("mlx", help="Backend: mlx or ollama"),
    model: Optional[str] = typer.Option(None, help="Override model path"),
):
    """Run a mutation experiment."""
    from gepa_mutations_mlx.base import MutationConfig, run_mutation
    from gepa_mutations_mlx.config import Settings

    settings = Settings()
    if backend:
        settings.backend_type = backend
    if model:
        if backend == "ollama":
            settings.ollama_model = model
        else:
            settings.mlx_model = model

    config = MutationConfig(
        mutation_name=mutation,
        benchmark=benchmark,
        seed=seed,
        subset=subset,
        max_metric_calls=max_metric_calls,
        mutation_candidates=k,
    )

    if mutation == "best_of_k":
        from best_of_k.runner import run_best_of_k
        run_best_of_k(config=config, k=k, settings=settings)
    elif mutation == "contrastive_reflection":
        from contrastive_reflection.runner import run_contrastive_reflection
        run_contrastive_reflection(
            benchmark=benchmark, seed=seed, subset=subset,
            max_metric_calls=max_metric_calls, settings=settings,
        )
    elif mutation == "failure_stratified_k":
        from failure_stratified_k.runner import run_failure_stratified_k
        run_failure_stratified_k(config=config, k=k, settings=settings)
    else:
        run_mutation(config, settings)


@app.command()
def status():
    """Check status of running/completed experiments."""
    from gepa_mutations_mlx.storage.local import list_runs

    runs = list_runs()
    if not runs:
        console.print("No completed runs found.")
        return

    table = Table(title="Completed Experiment Runs")
    table.add_column("Benchmark", style="cyan")
    table.add_column("Method", style="green")
    table.add_column("Seed", style="yellow")
    table.add_column("Model", style="blue")
    table.add_column("Path", style="dim")

    for r in runs:
        table.add_row(
            r["benchmark"], r["method"], str(r["seed"]),
            r.get("model_short_name", ""),  r["path"],
        )

    console.print(table)


@app.command()
def compare(
    benchmark: Optional[str] = typer.Argument(None, help="Benchmark to compare (or all)"),
    method: str = typer.Option("gepa", help="Method to compare"),
    use_local_baselines: bool = typer.Option(True, help="Compare against local baselines"),
):
    """Compare experiment results against baselines."""
    from gepa_mutations_mlx.config import LOCAL_BASELINES, PAPER_BASELINES
    from gepa_mutations_mlx.storage.local import list_runs, load_result

    runs = list_runs(benchmark=benchmark, method=method)
    if not runs:
        console.print("No results found to compare.")
        return

    by_benchmark: dict[str, list[dict]] = {}
    for r in runs:
        bm = r["benchmark"]
        by_benchmark.setdefault(bm, []).append(r)

    paper = PAPER_BASELINES.get("qwen3-8b", {})
    baselines_source = "Local" if (use_local_baselines and LOCAL_BASELINES) else "Paper"

    table = Table(title=f"Results vs {baselines_source} Baselines")
    table.add_column("Benchmark", style="cyan")
    table.add_column("Seeds", style="yellow")
    table.add_column("Our Mean", style="bold green")
    table.add_column("Baseline", style="blue")
    table.add_column("Diff", style="magenta")

    for bm, bm_runs in sorted(by_benchmark.items()):
        scores = []
        seed_strs = []
        for r in bm_runs:
            result = load_result(r["benchmark"], r["seed"], r["method"])
            scores.append(result.get("test_score", 0.0))
            seed_strs.append(str(r["seed"]))

        mean_score = sum(scores) / len(scores) * 100

        if use_local_baselines and LOCAL_BASELINES:
            baseline_score = LOCAL_BASELINES.get(bm, 0.0)
        else:
            baseline_score = paper.get("gepa", {}).get(bm, 0.0)
        diff = mean_score - baseline_score

        table.add_row(
            bm, ",".join(seed_strs),
            f"{mean_score:.2f}%", f"{baseline_score:.2f}%", f"{diff:+.2f}pp",
        )

    console.print(table)


@app.command(name="model-info")
def model_info(
    backend: str = typer.Option("mlx", help="Backend: mlx or ollama"),
):
    """Show loaded model and memory usage."""
    from gepa_mutations_mlx.config import Settings, model_id

    settings = Settings()
    settings.backend_type = backend
    console.print(f"Model: {model_id(settings)}")
    console.print(f"Backend: {settings.backend_type}")

    if backend == "mlx":
        try:
            import mlx.core as mx
            console.print(f"MLX device: {mx.default_device()}")
            # Memory stats if available
            try:
                mem = mx.get_active_memory() / (1024**3)
                peak = mx.get_peak_memory() / (1024**3)
                console.print(f"Active memory: {mem:.2f} GB")
                console.print(f"Peak memory: {peak:.2f} GB")
            except AttributeError:
                console.print("[dim]Memory stats not available in this MLX version[/dim]")
        except ImportError:
            console.print("[red]MLX not installed[/red]")
    elif backend == "ollama":
        from gepa_mutations_mlx.models.ollama_backend import OllamaBackend
        ob = OllamaBackend(model=settings.ollama_model, base_url=settings.ollama_base_url)
        if ob.is_loaded():
            console.print("[green]Ollama is reachable[/green]")
        else:
            console.print("[red]Ollama is not reachable[/red]")


@app.command(name="smoke-test")
def smoke_test(
    benchmark: str = typer.Argument(help="Benchmark to test"),
    subset: int = typer.Option(5, help="Number of examples for quick validation"),
    backend: str = typer.Option("mlx", help="Backend: mlx or ollama"),
):
    """Quick validation: run a tiny subset with no optimization."""
    from gepa_mutations_mlx.config import Settings
    from gepa_mutations_mlx.runner.experiment import ExperimentRunner

    settings = Settings()
    settings.backend_type = backend

    runner = ExperimentRunner(settings=settings)
    result = runner.run(
        benchmark=benchmark,
        seed=42,
        subset=subset,
        max_metric_calls=5,
    )
    console.print(f"\nSmoke test complete. Score: {result.test_score * 100:.2f}%")


@app.command()
def baseline(
    benchmark: str = typer.Argument(help="Benchmark to baseline"),
    seeds: str = typer.Option("42,123,456", help="Comma-separated seeds (min 3)"),
    subset: Optional[int] = typer.Option(None, help="Subset size"),
    backend: str = typer.Option("mlx", help="Backend: mlx or ollama"),
):
    """Run vanilla GEPA baseline on specified benchmark (3+ seeds)."""
    from gepa_mutations_mlx.config import Settings
    from gepa_mutations_mlx.runner.experiment import ExperimentRunner

    settings = Settings()
    settings.backend_type = backend
    seed_list = [int(s.strip()) for s in seeds.split(",")]

    if len(seed_list) < 3:
        console.print("[red]Minimum 3 seeds required for valid CIs[/red]")
        raise typer.Exit(1)

    runner = ExperimentRunner(settings=settings)
    results = runner.run_multi_seed(
        benchmark=benchmark,
        seeds=seed_list,
        subset=subset,
    )

    mean = sum(r.test_score for r in results) / len(results) * 100
    console.print(f"\nBaseline mean: {mean:.2f}%")
    console.print("Save this as LOCAL_BASELINES in config.py for mutation comparisons.")


@app.command()
def calibrate(
    benchmark: str = typer.Argument(help="Benchmark to calibrate"),
    n: int = typer.Option(50, help="Number of examples to evaluate"),
    backend: str = typer.Option("mlx", help="Backend: mlx or ollama"),
):
    """Run seed prompt on N examples (no optimization) to measure quantization penalty."""
    from gepa_mutations_mlx.benchmarks.loader import load_benchmark
    from gepa_mutations_mlx.config import Settings
    from gepa_mutations_mlx.base import evaluate_on_test
    from gepa_mutations_mlx.runner.experiment import BENCHMARK_SEED_PROMPTS, SEED_PROMPT

    settings = Settings()
    settings.backend_type = backend

    console.print(f"[bold]Calibrating {benchmark} with {n} examples...[/bold]")
    data = load_benchmark(benchmark, seed=0)
    testset = data.test[:n]

    seed_prompt = BENCHMARK_SEED_PROMPTS.get(benchmark, SEED_PROMPT)
    prompt = {"system_prompt": seed_prompt}

    result = evaluate_on_test(benchmark, prompt, testset, settings)
    console.print(f"\nCalibration score: {result.score * 100:.2f}% on {n} examples")
    console.print(f"This is the baseline performance of the quantized model with the seed prompt.")


def _print_results_table(results) -> None:
    """Print a summary table for multi-seed results."""
    table = Table(title="Multi-Seed Results")
    table.add_column("Seed", style="yellow")
    table.add_column("Test Score", style="green")
    table.add_column("Val Score", style="blue")
    table.add_column("Rollouts", style="dim")
    table.add_column("Time (s)", style="dim")

    for r in results:
        table.add_row(
            str(r.seed),
            f"{r.test_score * 100:.2f}%",
            f"{r.val_score * 100:.2f}%",
            str(r.rollout_count),
            f"{r.wall_clock_seconds:.0f}",
        )

    test_scores = [r.test_score for r in results]
    mean = sum(test_scores) / len(test_scores)
    table.add_row("---", "---", "---", "---", "---")
    table.add_row("Mean", f"{mean * 100:.2f}%", "", "", "")

    console.print(table)


if __name__ == "__main__":
    app()
