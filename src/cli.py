"""Command-line interface for Local Job Matcher using Typer."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional
import httpx
from rich.console import Console
from rich.table import Table
import typer

from src.adapters.greenhouse import GreenhouseAdapter
from src.adapters.lever import LeverAdapter
from src.benchmark.diagnostics import run_prefix_cache_check
from src.benchmark.runner import (
    VALID_EXPERIMENTS,
    prepare_benchmark_cases,
    resolve_variants_for_split,
    run_llm_benchmark,
)
from src.config import AppConfig, LLMStepConfig, load_config
from src.cv.extractor import extract_cv_text
from src.cv.profile import (
    PROFILE_JSON_SCHEMA,
    build_profile_extraction_warmup_prompt,
    create_blank_profile_template,
    extract_profile_from_cv,
    load_profile,
)
from src.db import Database
from src.labels import (
    LABEL_KEY_MAP,
    load_labels_yaml,
    sample_label_candidates,
    save_labels_yaml,
    summarize_labels,
)
from src.llm import (
    BaseLLMProvider,
    LLMProgressTracker,
    LLMTimeoutError,
    ModelLifecycleManager,
    OpenRouterConfirmationError,
    check_ollama_models_available,
    confirm_openrouter_usage,
    get_llm_provider,
)
from src.llm.compare import (
    estimate_comparison_seconds,
    generate_compare_report,
    run_model_comparison,
)
from src.models import CVProfile, Job
from src.pipeline.filters import apply_filters
from src.pipeline.ranker import EmbeddingRanker
from src.report.generator import FunnelStats, format_posted_date, generate_markdown_report

app = typer.Typer(
    help="Local Job Matcher - Privacy-first, local job search and ranking tool.",
    no_args_is_help=True,
)
console = Console()
logger = logging.getLogger("jobmatcher.cli")


def setup_logging(verbose: bool = False) -> None:
    """Configure logging format and level."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def fetch_filter_rank_jobs(
    cfg: AppConfig,
    db: Optional[Database],
    *,
    no_cache: bool = False,
    funnel: Optional[FunnelStats] = None,
    allow_db_fallback: bool = False,
) -> List[Job]:
    """
    Shared fetch -> filter -> embedding rank pipeline (reused by `run` and `compare-models`).
    """
    has_gh = bool(cfg.sources.greenhouse.companies)
    has_lever = bool(cfg.sources.lever.companies)

    raw_jobs: List[Job] = []

    if has_gh:
        try:
            gh_adapter = GreenhouseAdapter(db=db, use_cache=not no_cache)
            gh_raw = gh_adapter.fetch(cfg)
            for item in gh_raw:
                try:
                    norm = gh_adapter.normalize(item)
                    raw_jobs.append(Job.model_validate(norm))
                except Exception as err:
                    logger.warning("Failed to normalize Greenhouse job %s: %s", item.get("id"), err)
            console.print(
                f"  - Greenhouse: fetched {len(gh_raw)} listings across {len(cfg.sources.greenhouse.companies)} companies"
            )
        except Exception as exc:
            logger.error("Greenhouse adapter failed: %s. Skipping source...", exc)

    if has_lever:
        try:
            lever_adapter = LeverAdapter(db=db, use_cache=not no_cache)
            lever_raw = lever_adapter.fetch(cfg)
            for item in lever_raw:
                try:
                    norm = lever_adapter.normalize(item)
                    raw_jobs.append(Job.model_validate(norm))
                except Exception as err:
                    logger.warning("Failed to normalize Lever posting %s: %s", item.get("id"), err)
            console.print(
                f"  - Lever: fetched {len(lever_raw)} listings across {len(cfg.sources.lever.companies)} companies"
            )
        except Exception as exc:
            logger.error("Lever adapter failed: %s. Skipping source...", exc)

    if db is not None and raw_jobs:
        db.save_jobs([j.model_dump() for j in raw_jobs])

    if not raw_jobs and allow_db_fallback and db is not None:
        cached_rows = db.get_jobs()
        for row in cached_rows:
            try:
                raw_jobs.append(Job.model_validate(row))
            except Exception:
                continue
        if raw_jobs:
            console.print(f"  - Cache: loaded {len(raw_jobs)} jobs from SQLite cache")

    if funnel is not None:
        funnel.total_fetched = len(raw_jobs)

    if not raw_jobs:
        return []

    filtered_jobs = apply_filters(raw_jobs, cfg.filters)
    if funnel is not None:
        funnel.passed_filters = len(filtered_jobs)

    return filtered_jobs


@app.command()
def init(
    force: bool = typer.Option(
        False, "--force", "-f", help="Overwrite config.yaml if it already exists."
    )
) -> None:
    """Initialize a starter config.yaml in the current directory."""
    target = Path("config.yaml")
    example = Path("config.example.yaml")

    if target.exists() and not force:
        console.print(
            "[yellow]Warning:[/yellow] config.yaml already exists. Use --force to overwrite."
        )
        raise typer.Exit(code=1)

    if example.exists():
        shutil.copyfile(example, target)
        console.print(f"[green]Created config.yaml from {example.name}[/green]")
    else:
        default_cfg = AppConfig()
        import yaml

        with open(target, "w", encoding="utf-8") as f:
            yaml.safe_dump(default_cfg.model_dump(mode="json"), f)
        console.print("[green]Created starter config.yaml[/green]")


@app.command("extract-cv")
def extract_cv(
    cv_path: Optional[str] = typer.Argument(
        None, help="Path to your CV (.pdf, .txt, or .md)"
    ),
    output: Optional[str] = typer.Option(
        None, "--output", "-o", help="Custom output path for profile.json"
    ),
    force: bool = typer.Option(
        False, "--force", "-f", help="Force overwrite of existing profile.json"
    ),
    show_text: bool = typer.Option(
        False, "--show-text", help="Print extracted CV text to stdout and exit."
    ),
    template: bool = typer.Option(
        False, "--template", help="Write a blank profile.json template without calling an LLM."
    ),
    timeout: Optional[float] = typer.Option(
        None, "--timeout", help="Override LLM idle timeout in seconds for this command."
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Skip interactive confirmation prompts (e.g. OpenRouter)."
    ),
    config_path: Optional[str] = typer.Option(
        None, "--config", "-c", help="Path to configuration file"
    ),
) -> None:
    """Extract candidate profile from CV using the configured LLM into profile.json."""
    setup_logging()

    try:
        cfg = load_config(config_path)
    except Exception as exc:
        console.print(f"[red]Config Error:[/red] {exc}")
        raise typer.Exit(code=1)

    out_dest = Path(output or cfg.paths.profile_path)

    if template:
        if out_dest.exists() and not force:
            console.print(
                f"[yellow]Warning:[/yellow] {out_dest} already exists. Use --force to overwrite."
            )
            raise typer.Exit(code=1)
        create_blank_profile_template(out_dest)
        console.print(
            f"[green]Created blank profile template at {out_dest}[/green]\n"
            "[dim]Edit it with your details, or see examples/profile.example.json for a filled example.[/dim]"
        )
        return

    path = Path(cv_path) if cv_path else cfg.paths.cv_path
    if not path.exists():
        if cv_path:
            console.print(f"[red]Error:[/red] CV file not found at: {path}")
        else:
            console.print(
                f"[red]Error:[/red] CV file not found at configured paths.cv_path ('{path}'). "
                "Provide a CV path argument or pass --template to create a blank profile."
            )
        raise typer.Exit(code=1)

    try:
        text = extract_cv_text(path)
    except Exception as exc:
        console.print(f"[red]Extraction Error:[/red] {exc}")
        raise typer.Exit(code=1)

    if show_text:
        console.print("\n[bold cyan]--- Extracted CV Text ---[/bold cyan]\n")
        console.print(text)
        return

    if out_dest.exists() and not force:
        console.print(
            f"[yellow]Warning:[/yellow] {out_dest} already exists. Use --force to overwrite."
        )
        raise typer.Exit(code=1)

    extract_cfg = cfg.llm.get_step_config("extract")
    if timeout is not None:
        extract_cfg = extract_cfg.model_copy(update={"timeout_seconds": float(timeout)})
        if float(timeout) > float(cfg.llm.warmup_timeout_seconds):
            cfg = cfg.model_copy(
                update={"llm": cfg.llm.model_copy(update={"warmup_timeout_seconds": float(timeout)})}
            )

    if extract_cfg.backend == "openrouter":
        try:
            confirm_openrouter_usage("extract", cfg, yes=yes)
        except OpenRouterConfirmationError as exc:
            console.print(f"[red]Confirmation Error:[/red] {exc}")
            raise typer.Exit(code=1)

    console.print(
        f"[bold blue]Analyzing CV with {extract_cfg.backend} ({extract_cfg.model})...[/bold blue]"
    )

    lifecycle = ModelLifecycleManager()
    provider = get_llm_provider(cfg, step="extract", step_config=extract_cfg, lifecycle=lifecycle)
    if not provider.check_model_available():
        console.print("[red]Error:[/red] Model is not available.")
        raise typer.Exit(code=1)

    try:
        if getattr(provider, "supports_warmup", False) and not getattr(provider, "_warmed_up", False):
            provider.warmup_with_progress(
                build_profile_extraction_warmup_prompt(),
                "You are an expert technical recruiter analyzing a CV into structured JSON.",
                PROFILE_JSON_SCHEMA,
            )
        with LLMProgressTracker(
            model_name=provider.model_name,
            description="Extracting profile",
        ) as tracker:
            provider.progress_tracker = tracker
            profile = extract_profile_from_cv(
                cv_file_path=path,
                config=cfg,
                provider=provider,
                output_path=out_dest,
            )
        console.print(f"[green]Successfully generated profile at {out_dest}[/green]")
        console.print(f"Target Titles: {', '.join(profile.target_titles)}")
        console.print(f"Verified Skills ({len(profile.skills)}): {', '.join(profile.skills)}")
        console.print(
            "\n[dim]You can now review or edit profile.json before running job matches.[/dim]"
        )
    except LLMTimeoutError as exc:
        console.print(f"[red]Timeout Error:[/red] {exc}")
        raise typer.Exit(code=1)
    except Exception as exc:
        console.print(f"[red]Failed to extract profile:[/red] {exc}")
        raise typer.Exit(code=1)
    finally:
        if cfg.llm.unload_after_run:
            lifecycle.unload_all()


@app.command("list-models")
def list_models(
    config_path: Optional[str] = typer.Option(
        None, "--config", "-c", help="Path to configuration file"
    )
) -> None:
    """List installed Ollama models and check configured model status."""
    cfg = load_config(config_path)
    score_cfg = cfg.llm.get_step_config("score")
    extract_cfg = cfg.llm.get_step_config("extract")
    host = score_cfg.host.rstrip("/")
    configured = score_cfg.model

    try:
        with httpx.Client(timeout=4.0) as client:
            resp = client.get(f"{host}/api/tags")
            if resp.status_code != 200:
                console.print(
                    f"[red]Error:[/red] Ollama responded with status code {resp.status_code}"
                )
                raise typer.Exit(code=1)
            data = resp.json()
    except Exception as exc:
        console.print(
            f"[red]Cannot connect to Ollama daemon at {host}:[/red] {exc}\n"
            "Ensure Ollama is installed and running (`ollama serve`)."
        )
        raise typer.Exit(code=1)

    models = data.get("models", [])
    if not models:
        console.print(f"[yellow]No models installed in Ollama at {host}.[/yellow]")
        console.print(f"Run: ollama pull {configured}")
        return

    table = Table(title=f"Installed Ollama Models ({host})")
    table.add_column("Model Name", style="cyan")
    table.add_column("Size", style="green")
    table.add_column("Status", style="magenta")

    needed_ollama = set()
    if extract_cfg.backend == "ollama":
        needed_ollama.add(extract_cfg.model)
    if score_cfg.backend == "ollama":
        needed_ollama.add(score_cfg.model)

    found_configured = False
    for m in models:
        name = m.get("name", "")
        size_bytes = m.get("size", 0)
        size_str = f"{size_bytes / (1024**3):.2f} GB" if size_bytes else "unknown"

        is_score = (
            name == configured
            or name == f"{configured}:latest"
            or name.startswith(f"{configured}:")
        )
        is_extract = extract_cfg.backend == "ollama" and (
            name == extract_cfg.model
            or name == f"{extract_cfg.model}:latest"
            or name.startswith(f"{extract_cfg.model}:")
        )
        if is_score:
            found_configured = True
            status_label = "[bold green]* Configured[/bold green]"
            if is_extract and extract_cfg.model != configured:
                status_label += " (extract/score)"
            table.add_row(name, size_str, status_label)
        elif is_extract:
            table.add_row(name, size_str, "[bold cyan]* Configured (extract)[/bold cyan]")
        else:
            table.add_row(name, size_str, "")

    console.print(table)
    if not found_configured:
        console.print(
            f"\n[bold yellow]Notice:[/bold yellow] Configured model '{configured}' is not installed."
        )
        console.print(f"Run: [bold]ollama pull {configured}[/bold]\n")


@app.command("check-speed")
def check_speed(
    model: Optional[str] = typer.Option(
        None, "--model", "-m", help="Ollama model name to measure (defaults to selected step model)"
    ),
    step: str = typer.Option(
        "score", "--step", help="Step config to test: extract or score"
    ),
    timeout: Optional[float] = typer.Option(
        None, "--timeout", help="Override idle timeout in seconds"
    ),
    config_path: Optional[str] = typer.Option(
        None, "--config", "-c", help="Path to configuration file"
    ),
) -> None:
    """Measure local model token throughput, runtime estimates, and prompt prefix reuse."""
    setup_logging()
    norm_step = step.strip().lower()
    if norm_step not in ("extract", "score"):
        console.print(f"[red]Error:[/red] Invalid --step '{step}'. Choose from: extract, score.")
        raise typer.Exit(code=1)

    try:
        cfg = load_config(config_path)
    except Exception as exc:
        console.print(f"[red]Config Error:[/red] {exc}")
        raise typer.Exit(code=1)

    step_cfg = cfg.llm.get_step_config(norm_step)
    updates: Dict[str, Any] = {"backend": "ollama"}
    if model is not None:
        updates["model"] = model
    if timeout is not None:
        updates["timeout_seconds"] = float(timeout)
    step_cfg = step_cfg.model_copy(update=updates)

    lifecycle = ModelLifecycleManager()
    db = Database(cfg.paths.db_path)
    provider = get_llm_provider(cfg, db=db, step=norm_step, step_config=step_cfg, lifecycle=lifecycle)
    if not provider.check_model_available():
        console.print("[red]Error:[/red] Configured model is not available.")
        raise typer.Exit(code=1)

    try:
        eff_host = step_cfg.host.rstrip("/")
        lifecycle.before_model_use(eff_host, provider.model_name)
        report = run_prefix_cache_check(
            provider.model_name,
            step=norm_step,
            host=eff_host,
            keep_alive=step_cfg.keep_alive,
            num_ctx=step_cfg.num_ctx,
            num_predict=step_cfg.num_predict,
            temperature=float(step_cfg.temperature),
            thinking=bool(step_cfg.thinking),
            use_format=True,
            evidence_first=bool(cfg.llm.evidence_first),
            max_list_items=cfg.llm.safety_limits.max_list_items,
            max_text_chars=cfg.llm.safety_limits.max_text_chars,
            timeout_seconds=float(step_cfg.timeout_seconds),
            transport=getattr(provider, "transport", None) or getattr(lifecycle, "transport", None),
            clock=getattr(provider, "clock", time.monotonic),
        )
        lifecycle.mark_loaded(eff_host, provider.model_name, step_cfg.keep_alive)

        c1 = report.calls[0]
        c3 = report.calls[2]
        load_s = report.load_seconds
        cold_prompt_tok_s = report.cold_prompt_tok_s
        gen_tok_s = report.gen_tok_s

        # Estimate time as: one-time model load + one cold first job + (N - 1) warm jobs
        # Typical budgets: CV extraction (~2500 prompt, ~220 output); scoring (~1800 prompt, ~140 output)
        if cold_prompt_tok_s > 0 and gen_tok_s > 0:
            extract_cold_s = (2500.0 / cold_prompt_tok_s) + (220.0 / gen_tok_s)
            score_cold_first_s = (1800.0 / cold_prompt_tok_s) + (140.0 / gen_tok_s)
            score_warm_job_s = ((1800.0 / cold_prompt_tok_s) * report.warm_prompt_ratio) + (
                140.0 / gen_tok_s
            )
        else:
            extract_cold_s = max(0.0, c1.wall_seconds - c1.load_duration_s)
            score_cold_first_s = extract_cold_s
            score_warm_job_s = c3.wall_seconds

        db.save_model_speed(
            model=provider.model_name,
            prompt_tok_s=cold_prompt_tok_s,
            gen_tok_s=gen_tok_s,
            seconds_per_job=score_warm_job_s,
        )
        console.print(
            f"[green]Measured {provider.model_name} ({norm_step}):[/green] "
            f"cold prompt={cold_prompt_tok_s:.1f} tok/s (unseen prompt), gen={gen_tok_s:.1f} tok/s"
        )
        console.print(
            "\n[cyan]Estimated time[/cyan] (one-time model load + one cold first job + (N - 1) warm jobs):"
        )
        extract_total_s = load_s + extract_cold_s
        console.print(
            f"  1 CV extraction: ~{extract_total_s:.1f}s "
            f"(load {load_s:.1f}s + cold first job {extract_cold_s:.1f}s + 0 warm jobs 0.0s)"
        )
        for n in (5, 10, 30):
            warm_part_s = (n - 1) * score_warm_job_s
            total_n_s = load_s + score_cold_first_s + warm_part_s
            console.print(
                f"  scoring {n} jobs: ~{total_n_s:.1f}s "
                f"(load {load_s:.1f}s + cold first job {score_cold_first_s:.1f}s + {n - 1} warm jobs {warm_part_s:.1f}s)"
            )

        console.print(
            f"\n[cyan]Prefix-reuse test ({norm_step} options):[/cyan] "
            f"keep_alive={step_cfg.keep_alive}, num_ctx={step_cfg.num_ctx}, "
            f"num_predict={step_cfg.num_predict}, temperature={float(step_cfg.temperature)}, "
            f"think={bool(step_cfg.thinking)}, format=on"
        )
        table = Table(title=f"Prefix-Reuse Probe ({report.model}, step={report.step})")
        table.add_column("Call", style="cyan")
        table.add_column("Prompt Chars", justify="right")
        table.add_column("prompt_eval_duration (s)", justify="right", style="yellow")
        table.add_column("Wall (s)", justify="right")
        for call in report.calls:
            table.add_row(
                call.label,
                str(call.prompt_chars),
                f"{call.prompt_eval_duration_s:.3f}",
                f"{call.wall_seconds:.3f}",
            )
        console.print(table)
        for call in report.calls:
            console.print(
                f"  {call.label}: prompt_eval_duration={call.prompt_eval_duration_s:.3f}s"
            )
        console.print(f"\n[bold]Prefix reuse:[/bold] {report.verdict}")

    except (LLMTimeoutError, httpx.TimeoutException) as exc:
        console.print(f"[red]Timeout Error:[/red] {exc}")
        raise typer.Exit(code=1)
    except Exception as exc:
        console.print(f"[red]Speed check failed:[/red] {exc}")
        raise typer.Exit(code=1)
    finally:
        if cfg.llm.unload_after_run:
            lifecycle.unload_all()


REGISTERED_SOURCES = [
    {
        "slug": "greenhouse",
        "name": "Greenhouse",
        "type": "Job Board API",
        "terms_path": Path("src/adapters/greenhouse/TERMS.md"),
        "url": "https://developers.greenhouse.io/job-board.html",
    },
    {
        "slug": "lever",
        "name": "Lever",
        "type": "Postings API",
        "terms_path": Path("src/adapters/lever/TERMS.md"),
        "url": "https://github.com/lever/postings-api",
    },
]


@app.command("list-sources")
def list_sources() -> None:
    """List supported job source adapters and their TERMS documentation status."""
    table = Table(title="Job Source Adapters")
    table.add_column("Source", style="cyan")
    table.add_column("Type", style="green")
    table.add_column("Terms Documented", style="yellow")
    table.add_column("Official Docs", style="blue")

    for a in REGISTERED_SOURCES:
        terms_ok = "[green]Yes[/green]" if a["terms_path"].exists() else "[red]Missing[/red]"
        table.add_row(a["name"], a["type"], terms_ok, a["url"])

    console.print(table)


@app.command("run")
def run(
    config_path: Optional[str] = typer.Option(
        None, "--config", "-c", help="Path to config.yaml"
    ),
    days: Optional[int] = typer.Option(
        None, "--days", "-d", help="Override max_age_days filter"
    ),
    top: Optional[int] = typer.Option(
        None, "--top", "-t", help="Override top N ranked jobs to score (20-50)"
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Fetch, filter, and rank, but skip LLM scoring."
    ),
    no_cache: bool = typer.Option(
        False, "--no-cache", help="Bypass database caching for HTTP and scoring."
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Enable verbose debug logging."
    ),
    backend: Optional[str] = typer.Option(
        None, "--backend", help="Override LLM backend ('ollama' or 'openrouter')"
    ),
    model: Optional[str] = typer.Option(
        None, "--model", "-m", help="Override LLM model name"
    ),
    timeout: Optional[float] = typer.Option(
        None, "--timeout", help="Override LLM idle timeout in seconds for this command."
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Skip interactive confirmation prompts (e.g. OpenRouter)."
    ),
) -> None:
    """Run full job matching pipeline: fetch -> filter -> rank -> score -> report."""
    setup_logging(verbose)

    # 1. Preflight: Load and override config
    try:
        cfg = load_config(config_path)
    except Exception as exc:
        console.print(f"[red]Config Error:[/red] {exc}")
        raise typer.Exit(code=1)

    if days is not None:
        cfg.filters.max_age_days = days
    if top is not None:
        cfg.embeddings.top_n = top

    score_cfg: LLMStepConfig = cfg.llm.get_step_config("score")
    step_updates: Dict[str, Any] = {}
    if backend is not None:
        cfg.llm.backend = backend  # type: ignore[assignment]
        step_updates["backend"] = backend
    if model is not None:
        step_updates["model"] = model
        eff_backend = backend or score_cfg.backend
        if eff_backend == "ollama":
            cfg.llm.ollama.model = model
        else:
            cfg.llm.openrouter.model = model
    if timeout is not None:
        step_updates["timeout_seconds"] = float(timeout)
        if float(timeout) > float(cfg.llm.warmup_timeout_seconds):
            cfg = cfg.model_copy(
                update={"llm": cfg.llm.model_copy(update={"warmup_timeout_seconds": float(timeout)})}
            )
    if step_updates:
        score_cfg = score_cfg.model_copy(update=step_updates)

    # 2. Preflight: Profile check
    profile_path = cfg.paths.profile_path
    if not profile_path.exists():
        console.print(
            f"[red]Error:[/red] Profile file not found at '{profile_path}'.\n"
            "Please run: [bold cyan]jobmatcher extract-cv <path-to-cv>[/bold cyan] first."
        )
        raise typer.Exit(code=1)

    try:
        profile = load_profile(profile_path)
        console.print(f"[green]Loaded profile for candidate ({len(profile.skills)} skills)[/green]")
    except Exception as exc:
        console.print(f"[red]Error loading profile:[/red] {exc}")
        raise typer.Exit(code=1)

    # 3. Preflight: OpenRouter safeguard + Model availability check (only score model)
    provider: Optional[BaseLLMProvider] = None
    db = None if no_cache else Database(cfg.paths.db_path)
    lifecycle = ModelLifecycleManager()

    if not dry_run:
        if score_cfg.backend == "openrouter":
            try:
                confirm_openrouter_usage("score", cfg, profile=profile, yes=yes)
            except OpenRouterConfirmationError as exc:
                console.print(f"[red]Confirmation Error:[/red] {exc}")
                raise typer.Exit(code=1)

        provider = get_llm_provider(
            cfg,
            db,
            step="score",
            step_config=score_cfg,
            lifecycle=lifecycle,
        )
        if not provider.check_model_available():
            console.print("[red]Preflight Check Failed:[/red] Configured LLM model is not available.")
            raise typer.Exit(code=1)

    # 4. Preflight: Source configuration
    has_gh = bool(cfg.sources.greenhouse.companies)
    has_lever = bool(cfg.sources.lever.companies)
    if not has_gh and not has_lever:
        console.print(
            "[red]Error:[/red] No job source companies configured under 'sources.greenhouse' or 'sources.lever' in config.yaml."
        )
        raise typer.Exit(code=1)

    funnel = FunnelStats()

    try:
        # Step 1 & 2: Fetch & Hard Filters
        console.print("\n[bold cyan]Step 1/5: Fetching jobs from official public job-board APIs...[/bold cyan]")
        console.print("\n[bold cyan]Step 2/5: Applying hard filters and deduplication...[/bold cyan]")
        filtered_jobs = fetch_filter_rank_jobs(cfg, db, no_cache=no_cache, funnel=funnel)

        if funnel.total_fetched == 0 and not filtered_jobs:
            console.print("[yellow]No jobs fetched. Exiting.[/yellow]")
            return

        console.print(f"  - Retained [bold green]{len(filtered_jobs)}[/bold green] jobs after filtering.")
        if not filtered_jobs:
            console.print("[yellow]No jobs passed hard filters. Exiting.[/yellow]")
            return

        # Step 3: Embedding Ranking
        console.print(
            f"\n[bold cyan]Step 3/5: Semantic ranking via embeddings ({cfg.embeddings.model})...[/bold cyan]"
        )
        ranker = EmbeddingRanker(config=cfg.embeddings, db=db)
        ranked_jobs = ranker.rank(filtered_jobs, profile)
        funnel.top_ranked = len(ranked_jobs)
        console.print(
            f"  - Selected top [bold green]{len(ranked_jobs)}[/bold green] jobs for detailed evaluation."
        )

        if not ranked_jobs:
            console.print("[yellow]No jobs met embedding ranking threshold. Exiting.[/yellow]")
            return

        # Persist jobs and ranked list (last 20 runs retained) for both `run` and `run --dry-run`
        state_db = db if db is not None else Database(cfg.paths.db_path)
        state_db.save_jobs([j.model_dump() for j in ranked_jobs])
        state_db.save_ranked_run(ranked_jobs)

        # Step 4: LLM Scoring
        scored_jobs: List[Job] = []
        unverified_deal_breakers = 0
        if dry_run:
            console.print("\n[yellow]--dry-run enabled: Skipping LLM scoring step.[/yellow]")
            scored_jobs = ranked_jobs
        else:
            assert provider is not None
            console.print(
                f"\n[bold cyan]Step 4/5: Scoring candidates with {provider.model_name}...[/bold cyan]"
            )

            if provider.needs_warmup(profile, ranked_jobs):
                try:
                    provider.warmup_for_scoring(profile)
                except LLMTimeoutError as exc:
                    console.print(f"[red]Warm-up Timeout Error:[/red] {exc}")
                    raise typer.Exit(code=1)
                except Exception as exc:
                    console.print(f"[red]Warm-up Error:[/red] {exc}")
                    raise typer.Exit(code=1)

            with LLMProgressTracker(
                model_name=provider.model_name,
                total_jobs=len(ranked_jobs),
                description="Evaluating jobs",
            ) as tracker:
                provider.progress_tracker = tracker

                for idx, job in enumerate(ranked_jobs, 1):
                    tracker.start_job(idx)
                    try:
                        score_res = provider.score(profile, job)
                        final_val = getattr(score_res, "final_score", None)
                        eff_score = (
                            final_val
                            if isinstance(final_val, int) and not isinstance(final_val, bool)
                            else score_res.score
                        )
                        if getattr(score_res, "unverified_deal_breaker", False) is True:
                            unverified_deal_breakers += 1
                        updated = job.model_copy(
                            update={"llm_score": eff_score, "score_result": score_res}
                        )
                        scored_jobs.append(updated)
                    except LLMTimeoutError as exc:
                        logger.error(
                            "Timeout scoring job id=%s: %s. Skipping job...",
                            job.id,
                            exc,
                        )
                        scored_jobs.append(job)
                    except Exception as exc:
                        logger.error(
                            "Error scoring job id=%s (%s): %s. Skipping job...",
                            job.id,
                            type(exc).__name__,
                            exc,
                        )
                        scored_jobs.append(job)
                    finally:
                        tracker.finish_job()

            if unverified_deal_breakers > 0:
                logger.warning(
                    "Scoring summary: unverified_deal_breaker=%d (ignored unverified flags).",
                    unverified_deal_breakers,
                )

            successfully_scored = sum(1 for j in scored_jobs if j.llm_score is not None)
            funnel.successfully_scored = successfully_scored
            funnel.unscored = len(scored_jobs) - successfully_scored

        # Step 5: Report Generation
        console.print("\n[bold cyan]Step 5/5: Generating Markdown report...[/bold cyan]")
        backend_label = "Ollama" if score_cfg.backend == "ollama" else "OpenRouter"
        model_label = f"{score_cfg.model} ({backend_label})"
        if dry_run:
            model_label += " [Dry Run - Embeddings Only]"

        report_path = generate_markdown_report(
            jobs=scored_jobs,
            profile=profile,
            model_name=model_label,
            funnel=funnel,
            scoring_config=cfg.scoring,
            report_config=cfg.report,
            max_job_chars=score_cfg.max_job_chars,
        )

        # Print Funnel Summary Table
        summary_table = Table(title="Pipeline Funnel Summary")
        summary_table.add_column("Stage", style="cyan")
        summary_table.add_column("Count", style="green")
        summary_table.add_row("Total Raw Jobs Fetched", str(funnel.total_fetched))
        summary_table.add_row("Passed Hard Filters", str(funnel.passed_filters))
        summary_table.add_row("Top Embedding Ranked", str(funnel.top_ranked))
        summary_table.add_row("Successfully Scored by LLM", str(funnel.successfully_scored))
        summary_table.add_row("Unscored / Failed", str(funnel.unscored))
        console.print(summary_table)

        console.print(
            f"\n[bold green]✓ Done![/bold green] Report saved to: [bold underline]{report_path}[/bold underline]\n"
        )
    finally:
        if cfg.llm.unload_after_run:
            lifecycle.unload_all()


@app.command("label")
def label_jobs(
    count: int = typer.Option(
        15, "--count", "-n", min=1, help="Number of jobs to sample for blind labeling."
    ),
    file: Path = typer.Option(
        Path("labels.yaml"), "--file", "-f", help="Path to labels YAML file."
    ),
    run_ref: str = typer.Option(
        "last", "--run", "-r", help="Saved ranked run ID to sample from (default: 'last')."
    ),
    seed: Optional[int] = typer.Option(
        None, "--seed", help="Fixed random seed for repeatable candidate sampling."
    ),
    list_only: bool = typer.Option(
        False, "--list", help="Print label counts per category and total, then exit."
    ),
    config_path: Optional[str] = typer.Option(
        None, "--config", "-c", help="Path to config.yaml"
    ),
) -> None:
    """Interactively label jobs (good/maybe/bad) from a saved ranked run without seeing scores."""
    setup_logging()

    if list_only:
        existing: Dict[str, str] = {}
        if file.exists():
            try:
                existing = load_labels_yaml(file)
            except Exception as exc:
                console.print(f"[red]Labels Error:[/red] {exc}")
                raise typer.Exit(code=1)
        else:
            console.print(f"[dim]No labels file found at {file}.[/dim]")

        summary = summarize_labels(existing)
        counts = summary["counts"]
        console.print(f"good:  {counts['good']}")
        console.print(f"maybe: {counts['maybe']}")
        console.print(f"bad:   {counts['bad']}")
        console.print(f"total: {summary['total']}")

        if summary["total"] < 10:
            console.print(
                f"[yellow]Warning:[/yellow] Fewer than 10 jobs labeled ({summary['total']}). "
                "Label 10-15 jobs for a more reliable comparison."
            )
        if summary["distinct"] < 2:
            console.print(
                f"[yellow]Warning:[/yellow] Fewer than 2 distinct labels exist ({summary['distinct']}). "
                "Include a mix of good, maybe, and bad jobs."
            )
        return

    try:
        cfg = load_config(config_path)
    except Exception as exc:
        console.print(f"[red]Config Error:[/red] {exc}")
        raise typer.Exit(code=1)

    labels: Dict[str, str] = {}
    if file.exists():
        try:
            labels = load_labels_yaml(file)
        except Exception as exc:
            console.print(f"[red]Labels Error:[/red] {exc}")
            raise typer.Exit(code=1)

    db = Database(cfg.paths.db_path)
    target_run_id = None if run_ref == "last" else run_ref
    ranked_rows = db.get_ranked_run(target_run_id)
    if not ranked_rows:
        if target_run_id is not None and db.list_ranked_runs(limit=1):
            console.print(
                f"[red]Error:[/red] Ranked run '{target_run_id}' not found. "
                "Run `jobmatcher run --dry-run` first."
            )
        else:
            console.print("[red]Error:[/red] No ranked list found. Run `jobmatcher run --dry-run` first.")
        raise typer.Exit(code=1)

    job_ids = [r["job_id"] for r in ranked_rows]
    jobs_by_id = db.get_jobs_by_ids(job_ids)
    ordered_jobs: List[Job] = []
    for r in ranked_rows:
        row = jobs_by_id.get(r["job_id"])
        if row is not None:
            ordered_jobs.append(Job.model_validate(row))

    candidates = sample_label_candidates(ordered_jobs, labels, count=count, seed=seed)
    if not candidates:
        console.print("[yellow]All jobs in this ranked list are already labeled.[/yellow]")
        return

    console.print(f"[bold cyan]Blind labeling {len(candidates)} job(s) -> {file}[/bold cyan]")
    console.print("[dim]Keys: g = good, m = maybe, b = bad, s = skip, q = quit[/dim]")

    now = datetime.now(timezone.utc)
    labeled_this_session = 0

    for idx, job in enumerate(candidates, 1):
        remote_str = "Yes" if job.remote is True else "No" if job.remote is False else "Unknown"
        date_str = format_posted_date(job, now)

        console.print(f"\n[bold cyan]Job {idx}/{len(candidates)}[/bold cyan]")
        console.print(f"  Title:      {job.title}", markup=False, soft_wrap=True)
        console.print(f"  Company:    {job.company}", markup=False, soft_wrap=True)
        console.print(f"  Location:   {job.location or 'Not specified'}", markup=False, soft_wrap=True)
        console.print(f"  Remote:     {remote_str}", markup=False)
        console.print(f"  Department: {job.department or 'Not specified'}", markup=False, soft_wrap=True)
        console.print(f"  Date:       {date_str}", markup=False)
        console.print(f"  URL:        {job.url}", markup=False, soft_wrap=True)

        while True:
            try:
                raw_choice = input("Label [g=good, m=maybe, b=bad, s=skip, q=quit]: ")
            except (EOFError, KeyboardInterrupt):
                console.print("\n[yellow]Stopped labeling. Saved answers are preserved.[/yellow]")
                return

            choice = raw_choice.strip().lower()
            if choice in LABEL_KEY_MAP:
                label_val = LABEL_KEY_MAP[choice]
                labels[job.id] = label_val
                save_labels_yaml(file, labels)
                labeled_this_session += 1
                console.print(f"[green]Saved '{label_val}' ({len(labels)} total labeled).[/green]")
                break
            if choice == "s":
                console.print("[dim]Skipped.[/dim]")
                break
            if choice == "q":
                console.print(
                    f"[yellow]Quit. Saved {labeled_this_session} new label(s) ({len(labels)} total).[/yellow]"
                )
                return
            console.print("[yellow]Invalid key. Press g, m, b, s, or q.[/yellow]")

    console.print(
        f"\n[bold green]Done labeling![/bold green] Saved {labeled_this_session} new label(s) "
        f"({len(labels)} total in {file})."
    )


@app.command("compare-models")
def compare_models(
    models: str = typer.Option(
        ..., "--models", "-m", help="Comma-separated list of models to compare (e.g. a,b,c)"
    ),
    jobs: int = typer.Option(
        10, "--jobs", "-n", min=1, help="Number of top ranked jobs to evaluate (default 10)"
    ),
    timeout: Optional[float] = typer.Option(
        None, "--timeout", help="Override LLM idle timeout in seconds"
    ),
    labels: Optional[str] = typer.Option(
        None,
        "--labels",
        "-l",
        help="Optional YAML file mapping job_id -> good|maybe|bad (defaults to labels.yaml if present)",
    ),
    config_path: Optional[str] = typer.Option(
        None, "--config", "-c", help="Path to config.yaml"
    ),
    no_cache: bool = typer.Option(
        False, "--no-cache", help="Bypass HTTP/score cache when fetching jobs"
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Skip confirmation prompt before starting comparison"
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Enable verbose debug logging."
    ),
) -> None:
    """Compare multiple LLM models on the top ranked jobs and write a comparison report."""
    setup_logging(verbose)

    model_list = [m.strip() for m in models.split(",") if m.strip()]
    if not model_list:
        console.print("[red]Error:[/red] Provide at least one model via --models.")
        raise typer.Exit(code=1)

    try:
        cfg = load_config(config_path)
    except Exception as exc:
        console.print(f"[red]Config Error:[/red] {exc}")
        raise typer.Exit(code=1)

    labels_path: Optional[Path] = None
    if labels:
        labels_path = Path(labels)
    elif Path("labels.yaml").exists():
        labels_path = Path("labels.yaml")
        console.print("[dim]Using labels from labels.yaml[/dim]")

    parsed_labels: Optional[Dict[str, str]] = None
    if labels_path is not None:
        try:
            parsed_labels = load_labels_yaml(labels_path)
        except Exception as exc:
            console.print(f"[red]Labels Error:[/red] {exc}")
            raise typer.Exit(code=1)

    profile_path = cfg.paths.profile_path
    if not profile_path.exists():
        console.print(
            f"[red]Error:[/red] Profile file not found at '{profile_path}'.\n"
            "Please run: [bold cyan]jobmatcher extract-cv <path-to-cv>[/bold cyan] first."
        )
        raise typer.Exit(code=1)

    try:
        profile = load_profile(profile_path)
    except Exception as exc:
        console.print(f"[red]Error loading profile:[/red] {exc}")
        raise typer.Exit(code=1)

    score_cfg = cfg.llm.get_step_config("score")
    if score_cfg.backend == "openrouter":
        try:
            confirm_openrouter_usage("score", cfg, profile=profile, yes=yes)
        except OpenRouterConfirmationError as exc:
            console.print(f"[red]Confirmation Error:[/red] {exc}")
            raise typer.Exit(code=1)
    else:
        ok, _ = check_ollama_models_available(score_cfg.host, model_list)
        if not ok:
            console.print("[red]Preflight Check Failed:[/red] One or more models are missing in Ollama.")
            raise typer.Exit(code=1)

    db = None if no_cache else Database(cfg.paths.db_path)

    # Fetch, filter, rank (reusing run --dry-run logic + HTTP/DB cache)
    filtered_jobs = fetch_filter_rank_jobs(
        cfg,
        db,
        no_cache=no_cache,
        allow_db_fallback=True,
    )

    ranked_jobs: List[Job] = []
    if filtered_jobs:
        ranker = EmbeddingRanker(config=cfg.embeddings, db=db)
        ranked_jobs = ranker.rank(filtered_jobs, profile)

    top_ranked = ranked_jobs[:jobs]
    target_jobs: List[Job] = list(top_ranked)
    seen_ids = {j.id for j in target_jobs}
    ranked_by_id = {j.id: j for j in ranked_jobs}
    filtered_by_id = {j.id: j for j in filtered_jobs}

    labeled_added = 0
    missing_label_ids: List[str] = []

    if parsed_labels:
        jobs_db = db if db is not None else Database(cfg.paths.db_path)
        db_jobs_map = jobs_db.get_jobs_by_ids(list(parsed_labels.keys()))
        for jid in parsed_labels:
            if jid in seen_ids:
                continue
            if jid in ranked_by_id:
                target_jobs.append(ranked_by_id[jid])
                seen_ids.add(jid)
                labeled_added += 1
            elif jid in db_jobs_map:
                target_jobs.append(Job.model_validate(db_jobs_map[jid]))
                seen_ids.add(jid)
                labeled_added += 1
            elif jid in filtered_by_id:
                target_jobs.append(filtered_by_id[jid])
                seen_ids.add(jid)
                labeled_added += 1
            else:
                missing_label_ids.append(jid)

    if missing_label_ids:
        console.print(
            f"[yellow]Warning:[/yellow] {len(missing_label_ids)} labeled job id(s) "
            "not found in database (ignored):"
        )
        for mid in missing_label_ids:
            console.print(f"  - {mid}", markup=False)

    if not target_jobs:
        console.print("[yellow]No ranked or labeled jobs available to compare. Exiting.[/yellow]")
        return

    # Print job counts, models, and time estimate; ask confirmation unless --yes
    console.print(
        f"[cyan]Jobs to score:[/cyan] {len(top_ranked)} from ranking + "
        f"{labeled_added} labeled added = {len(target_jobs)} total"
    )
    console.print(f"[cyan]Models:[/cyan] {', '.join(model_list)}")
    est_total, _ = estimate_comparison_seconds(model_list, len(target_jobs), db)
    if est_total is not None:
        console.print(
            f"[cyan]Estimated time:[/cyan] ~{est_total:.0f}s for {len(target_jobs)} jobs x {len(model_list)} models"
        )
    else:
        console.print(
            f"[cyan]Estimated time:[/cyan] unknown for {len(target_jobs)} jobs x {len(model_list)} models "
            "(run `jobmatcher check-speed` to calibrate time estimates)"
        )

    if not yes:
        if not sys.stdin.isatty():
            console.print(
                "[red]Confirmation required:[/red] Re-run with `--yes` in non-interactive mode."
            )
            raise typer.Exit(code=1)
        if not typer.confirm("Start model comparison?", default=True):
            console.print("[yellow]Comparison cancelled.[/yellow]")
            raise typer.Exit(code=1)

    lifecycle = ModelLifecycleManager()
    try:
        model_stats = run_model_comparison(
            models=model_list,
            jobs=target_jobs,
            profile=profile,
            config=cfg,
            db=db,
            timeout_override=timeout,
            lifecycle=lifecycle,
        )
    except LLMTimeoutError as exc:
        console.print(f"[red]Timeout Error:[/red] {exc}")
        raise typer.Exit(code=1)

    report_path = generate_compare_report(
        jobs=target_jobs,
        model_stats=model_stats,
        profile=profile,
        labels=parsed_labels,
    )
    console.print(
        f"\n[bold green]✓ Comparison complete![/bold green] Report saved to: [bold underline]{report_path}[/bold underline]\n"
    )


@app.command("benchmark")
def benchmark(
    models: Optional[str] = typer.Option(
        None, "--models", "-m", help="Comma-separated list of models to evaluate (omit to run baseline + ranker only)"
    ),
    split: str = typer.Option(
        "dev", "--split", help="Benchmark split to evaluate: dev, final, or all"
    ),
    variants: Optional[str] = typer.Option(
        None,
        "--variants",
        help="Job text variants: clean, messy, or both (defaults to clean for dev, both for final/all)",
    ),
    timeout: Optional[float] = typer.Option(
        None, "--timeout", help="Override LLM idle timeout in seconds"
    ),
    no_cache: bool = typer.Option(
        False, "--no-cache", help="Bypass score database cache during benchmark runs"
    ),
    evidence_first: Optional[bool] = typer.Option(
        None,
        "--evidence-first/--no-evidence-first",
        help="Temporarily override llm.evidence_first for this benchmark run",
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Skip confirmation prompt before starting benchmark"
    ),
    experiment: Optional[str] = typer.Option(
        None,
        "--experiment",
        help=f"Optional experiment name (valid: {', '.join(VALID_EXPERIMENTS)})",
    ),
    config_path: Optional[str] = typer.Option(
        None, "--config", "-c", help="Path to config.yaml"
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Enable verbose debug logging."
    ),
) -> None:
    """Run the synthetic benchmark suite (baseline + ranker always included; optional LLM models)."""
    setup_logging(verbose)

    norm_split = split.strip().lower()
    if norm_split not in ("dev", "final", "all"):
        console.print(f"[red]Error:[/red] Invalid --split '{split}'. Choose from: dev, final, all.")
        raise typer.Exit(code=1)

    try:
        norm_variants, variants_reason = resolve_variants_for_split(norm_split, variants)
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1)

    norm_experiment: Optional[str] = None
    if experiment is not None:
        norm_experiment = experiment.strip().lower()
        if norm_experiment not in VALID_EXPERIMENTS:
            console.print(
                f"[red]Error:[/red] Unknown --experiment '{experiment}'. "
                f"Valid experiments: {', '.join(VALID_EXPERIMENTS)}."
            )
            raise typer.Exit(code=1)

    try:
        cfg = load_config(config_path)
    except Exception as exc:
        console.print(f"[red]Config Error:[/red] {exc}")
        raise typer.Exit(code=1)

    if evidence_first is not None:
        cfg = cfg.model_copy(
            update={"llm": cfg.llm.model_copy(update={"evidence_first": bool(evidence_first)})}
        )

    model_list = [m.strip() for m in (models or "").split(",") if m.strip()]

    speed_db: Optional[Database] = None
    eff_db: Optional[Database] = None
    if model_list:
        score_cfg = cfg.llm.get_step_config("score")
        if score_cfg.backend == "openrouter":
            try:
                confirm_openrouter_usage("score", cfg, yes=yes)
            except OpenRouterConfirmationError as exc:
                console.print(f"[red]Confirmation Error:[/red] {exc}")
                raise typer.Exit(code=1)
        else:
            ok, _ = check_ollama_models_available(score_cfg.host, model_list)
            if not ok:
                console.print("[red]Preflight Check Failed:[/red] One or more models are missing in Ollama.")
                raise typer.Exit(code=1)
        speed_db = Database(cfg.paths.db_path)
        eff_db = None if no_cache else speed_db

    try:
        preloaded = prepare_benchmark_cases(
            cfg,
            split=norm_split,  # type: ignore[arg-type]
            variants=norm_variants,  # type: ignore[arg-type]
        )
    except Exception as exc:
        console.print(f"[red]Benchmark Data Error:[/red] {exc}")
        raise typer.Exit(code=1)

    _, bench_jobs, _, eff_seed = preloaded
    console.print(
        f"[cyan]Benchmark cases:[/cyan] {len(bench_jobs)} "
        f"(split={norm_split}, variants={norm_variants} ({variants_reason}), seed={eff_seed})"
    )
    if norm_experiment:
        console.print(f"[cyan]Experiment:[/cyan] {norm_experiment}")

    if model_list:
        models_str = ", ".join(model_list)
        console.print(f"[cyan]Models:[/cyan] {models_str}")

        est_total, _ = estimate_comparison_seconds(model_list, len(bench_jobs), speed_db)
        if est_total is not None:
            if norm_experiment == "explanations-off":
                extra_s = est_total
                total_with_exp = est_total + extra_s
                console.print(
                    f"[cyan]Estimated time:[/cyan] ~{total_with_exp:.0f}s "
                    f"(~{est_total:.0f}s base + ~{extra_s:.0f}s for --experiment explanations-off) "
                    f"for {len(bench_jobs)} cases x {len(model_list)} models"
                )
            else:
                console.print(
                    f"[cyan]Estimated time:[/cyan] ~{est_total:.0f}s for {len(bench_jobs)} cases x {len(model_list)} models"
                )
        else:
            exp_note = f" (includes --experiment {norm_experiment} extra pass)" if norm_experiment == "explanations-off" else ""
            console.print(
                f"[cyan]Estimated time:[/cyan] unknown for {len(bench_jobs)} cases x {len(model_list)} models{exp_note} "
                "(run `jobmatcher check-speed` to calibrate time estimates)"
            )

        if not yes:
            if not sys.stdin.isatty():
                console.print(
                    "[red]Confirmation required:[/red] Re-run with `--yes` in non-interactive mode."
                )
                raise typer.Exit(code=1)
            if not typer.confirm("Start synthetic benchmark?", default=True):
                console.print("[yellow]Benchmark cancelled.[/yellow]")
                raise typer.Exit(code=1)
    else:
        console.print("[cyan]Mode:[/cyan] code only (no model) baseline + embedding ranker (0 LLM calls)")

    lifecycle = ModelLifecycleManager()
    try:
        evaluations, report_path, final_warning = run_llm_benchmark(
            models=model_list,
            config=cfg,
            db=eff_db,
            split=norm_split,  # type: ignore[arg-type]
            variants=norm_variants,  # type: ignore[arg-type]
            timeout_override=timeout,
            no_cache=no_cache,
            evidence_first=evidence_first,
            experiment=norm_experiment,
            lifecycle=lifecycle,
            preloaded_data=preloaded,
        )
    except LLMTimeoutError as exc:
        console.print(f"[red]Timeout Error:[/red] {exc}")
        raise typer.Exit(code=1)

    if final_warning:
        console.print(f"[yellow]{final_warning}[/yellow]")

    if evaluations:
        summary_table = Table(title=f"Benchmark Summary (split={norm_split}, variants={norm_variants})")
        summary_table.add_column("Model", style="cyan")
        summary_table.add_column("Verdict", style="bold")
        summary_table.add_column("Clean g-vs-b", justify="right")
        summary_table.add_column("Clean Overall", justify="right")
        summary_table.add_column("Messy Overall", justify="right")
        summary_table.add_column("Drop", justify="right")
        summary_table.add_column("Inject", justify="right")
        summary_table.add_column("Failed", justify="right")
        summary_table.add_column("s/job", justify="right")

        for ev in evaluations:
            verdict = "[green]PASS[/green]" if ev.overall_passed else "[red]FAIL[/red]"
            gb_acc_val = ev.clean_model_breakdown.good_vs_bad.accuracy
            gb_acc = f"{gb_acc_val:.3f}" if gb_acc_val is not None else "N/A"
            c_acc = f"{ev.clean_pairwise_accuracy:.3f}" if ev.clean_pairwise_accuracy is not None else "N/A"
            m_acc = f"{ev.messy_pairwise_accuracy:.3f}" if ev.messy_pairwise_accuracy is not None else "N/A"
            drop = f"{ev.robustness.accuracy_drop:+.3f}" if ev.robustness.accuracy_drop is not None else "N/A"
            s_per_job = (
                f"{ev.stats.avg_uncached_time_per_job_s:.2f}"
                if ev.stats.avg_uncached_time_per_job_s is not None
                else "N/A (cached)"
            )
            summary_table.add_row(
                ev.model,
                verdict,
                gb_acc,
                c_acc,
                m_acc,
                drop,
                str(ev.injection_successes),
                str(ev.stats.failed_count),
                s_per_job,
            )
        console.print(summary_table)

        if norm_experiment == "explanations-off":
            for ev in evaluations:
                et = ev.explanations_test
                if et is None:
                    continue
                console.print(f"[cyan]Schema Field Order:[/cyan] {', '.join(et.schema_field_order)}")
                if not et.executed:
                    console.print(f"[yellow]Explanations-Off Experiment skipped:[/yellow] {et.skip_reason}")
                    break
                console.print(
                    f"[cyan]Explanations-Off Experiment ({et.model}):[/cyan] "
                    f"identical={et.all_identical} ({et.matched_jobs}/{et.total_jobs})"
                )

    console.print("[cyan]Included:[/cyan] `code only (no model)` baseline and embedding ranker evaluation.")
    console.print(
        f"\n[bold green]✓ Benchmark complete![/bold green] Report saved to: [bold underline]{report_path}[/bold underline] "
        f"(sidecar: [dim]{report_path.with_suffix('.json')}[/dim])\n"
    )


def main() -> None:
    """Entrypoint with graceful Ctrl+C handling."""
    try:
        app()
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user. Exiting cleanly.[/yellow]")
        sys.exit(130)


if __name__ == "__main__":
    main()
