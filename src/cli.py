"""Command-line interface for Local Job Matcher using Typer."""

from __future__ import annotations

import logging
from pathlib import Path
import shutil
import sys
from typing import List, Optional
import httpx
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
import typer

from src.adapters.greenhouse import GreenhouseAdapter
from src.adapters.lever import LeverAdapter
from src.config import AppConfig, load_config
from src.cv.extractor import extract_cv_text
from src.cv.profile import extract_profile_from_cv, load_profile
from src.db import Database
from src.llm import get_llm_provider
from src.llm.base import BaseLLMProvider
from src.llm.openrouter_provider import warn_openrouter_privacy
from src.models import CVProfile, Job
from src.pipeline.filters import apply_filters
from src.pipeline.ranker import EmbeddingRanker
from src.report.generator import FunnelStats, generate_markdown_report

app = typer.Typer(
    help="Local Job Matcher - Privacy-first, local job search and ranking tool.",
    no_args_is_help=True,
)
console = Console()


def setup_logging(verbose: bool = False) -> None:
    """Configure logging format and level."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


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
        # Generate default config YAML
        default_cfg = AppConfig()
        import yaml

        with open(target, "w", encoding="utf-8") as f:
            yaml.dump(default_cfg.model_dump(), f)
        console.print("[green]Created starter config.yaml[/green]")


@app.command("extract-cv")
def extract_cv(
    cv_path: str = typer.Argument(..., help="Path to your CV (.pdf, .txt, or .md)"),
    output: Optional[str] = typer.Option(
        None, "--output", "-o", help="Custom output path for profile.json"
    ),
    force: bool = typer.Option(
        False, "--force", "-f", help="Force overwrite of existing profile.json"
    ),
    show_text: bool = typer.Option(
        False, "--show-text", help="Print extracted CV text to stdout and exit."
    ),
    config_path: Optional[str] = typer.Option(
        None, "--config", "-c", help="Path to configuration file"
    ),
) -> None:
    """Extract candidate profile from CV using the configured LLM into profile.json."""
    setup_logging()
    path = Path(cv_path)
    if not path.exists():
        console.print(f"[red]Error:[/red] CV file not found at: {path}")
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

    try:
        cfg = load_config(config_path)
    except Exception as exc:
        console.print(f"[red]Config Error:[/red] {exc}")
        raise typer.Exit(code=1)

    out_dest = Path(output or cfg.paths.profile_path)
    if out_dest.exists() and not force:
        console.print(
            f"[yellow]Warning:[/yellow] {out_dest} already exists. Use --force to overwrite."
        )
        raise typer.Exit(code=1)

    if cfg.llm.backend == "openrouter":
        warn_openrouter_privacy()

    console.print(
        f"[bold blue]Analyzing CV with {cfg.llm.backend} ({cfg.llm.ollama.model if cfg.llm.backend == 'ollama' else cfg.llm.openrouter.model})...[/bold blue]"
    )

    provider = get_llm_provider(cfg)
    if not provider.check_model_available():
        console.print(f"[red]Error:[/red] Model is not available.")
        raise typer.Exit(code=1)

    try:
        profile = extract_profile_from_cv(
            cv_file_path=path,
            config=cfg,
            provider=provider,
            output_path=out_dest,
        )
        console.print(
            f"[green]Successfully generated profile at {out_dest}[/green]"
        )
        console.print(f"Target Titles: {', '.join(profile.target_titles)}")
        console.print(f"Verified Skills ({len(profile.skills)}): {', '.join(profile.skills)}")
        console.print(
            "\n[dim]You can now review or edit profile.json before running job matches.[/dim]"
        )
    except Exception as exc:
        console.print(f"[red]Failed to extract profile:[/red] {exc}")
        raise typer.Exit(code=1)


@app.command("list-models")
def list_models(
    config_path: Optional[str] = typer.Option(
        None, "--config", "-c", help="Path to configuration file"
    )
) -> None:
    """List installed Ollama models and check configured model status."""
    cfg = load_config(config_path)
    host = cfg.llm.ollama.host.rstrip("/")
    configured = cfg.llm.ollama.model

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

    found_configured = False
    for m in models:
        name = m.get("name", "")
        size_bytes = m.get("size", 0)
        size_str = f"{size_bytes / (1024**3):.2f} GB" if size_bytes else "unknown"

        is_current = (
            name == configured
            or name == f"{configured}:latest"
            or name.startswith(f"{configured}:")
        )
        if is_current:
            found_configured = True
            table.add_row(name, size_str, "[bold green]* Configured[/bold green]")
        else:
            table.add_row(name, size_str, "")

    console.print(table)
    if not found_configured:
        console.print(
            f"\n[bold yellow]Notice:[/bold yellow] Configured model '{configured}' is not installed."
        )
        console.print(f"Run: [bold]ollama pull {configured}[/bold]\n")


REGISTERED_SOURCES = [
    {
        "slug": "greenhouse",
        "name": "Greenhouse",
        "type": "ATS Job Board",
        "terms_path": Path("src/adapters/greenhouse/TERMS.md"),
        "url": "https://developers.greenhouse.io/job-board.html",
    },
    {
        "slug": "lever",
        "name": "Lever",
        "type": "ATS Postings API",
        "terms_path": Path("src/adapters/lever/TERMS.md"),
        "url": "https://github.com/lever/postings-api",
    },
]


@app.command("list-sources")
def list_sources() -> None:
    """List supported ATS adapters and their TERMS documentation status."""
    table = Table(title="ATS & Job Source Adapters")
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
    if backend is not None:
        cfg.llm.backend = backend  # type: ignore
    if model is not None:
        if cfg.llm.backend == "ollama":
            cfg.llm.ollama.model = model
        else:
            cfg.llm.openrouter.model = model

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

    # 3. Preflight: Model availability check (if not dry run)
    provider: Optional[BaseLLMProvider] = None
    db = None if no_cache else Database(cfg.paths.db_path)

    if not dry_run:
        provider = get_llm_provider(cfg, db)
        if not provider.check_model_available():
            console.print("[red]Preflight Check Failed:[/red] Configured LLM model is not available.")
            raise typer.Exit(code=1)

    # 4. Preflight: Source configuration
    has_gh = bool(cfg.ats.greenhouse.companies)
    has_lever = bool(cfg.ats.lever.companies)
    if not has_gh and not has_lever:
        console.print(
            "[red]Error:[/red] No ATS companies configured under 'ats.greenhouse' or 'ats.lever' in config.yaml."
        )
        raise typer.Exit(code=1)

    funnel = FunnelStats()

    # Step 1: Fetch
    console.print("\n[bold cyan]Step 1/5: Fetching jobs from official ATS endpoints...[/bold cyan]")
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
            console.print(f"  - Greenhouse: fetched {len(gh_raw)} listings across {len(cfg.ats.greenhouse.companies)} companies")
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
            console.print(f"  - Lever: fetched {len(lever_raw)} listings across {len(cfg.ats.lever.companies)} companies")
        except Exception as exc:
            logger.error("Lever adapter failed: %s. Skipping source...", exc)

    funnel.total_fetched = len(raw_jobs)
    if not raw_jobs:
        console.print("[yellow]No jobs fetched. Exiting.[/yellow]")
        return

    # Step 2: Hard Filters
    console.print("\n[bold cyan]Step 2/5: Applying hard filters and deduplication...[/bold cyan]")
    filtered_jobs = apply_filters(raw_jobs, cfg.filters)
    funnel.passed_filters = len(filtered_jobs)
    console.print(f"  - Retained [bold green]{len(filtered_jobs)}[/bold green] jobs after filtering.")

    if not filtered_jobs:
        console.print("[yellow]No jobs passed hard filters. Exiting.[/yellow]")
        return

    # Step 3: Embedding Ranking
    console.print(f"\n[bold cyan]Step 3/5: Semantic ranking via embeddings ({cfg.embeddings.model})...[/bold cyan]")
    ranker = EmbeddingRanker(config=cfg.embeddings, db=db)
    ranked_jobs = ranker.rank(filtered_jobs, profile)
    funnel.top_ranked = len(ranked_jobs)
    console.print(f"  - Selected top [bold green]{len(ranked_jobs)}[/bold green] jobs for detailed evaluation.")

    if not ranked_jobs:
        console.print("[yellow]No jobs met embedding ranking threshold. Exiting.[/yellow]")
        return

    # Step 4: LLM Scoring
    scored_jobs: List[Job] = []
    if dry_run:
        console.print("\n[yellow]--dry-run enabled: Skipping LLM scoring step.[/yellow]")
        scored_jobs = ranked_jobs
    else:
        assert provider is not None
        console.print(f"\n[bold cyan]Step 4/5: Scoring candidates with {provider.model_name}...[/bold cyan]")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            score_task = progress.add_task("Evaluating jobs...", total=len(ranked_jobs))

            for job in ranked_jobs:
                try:
                    score_res = provider.score(profile, job)
                    updated = job.model_copy(
                        update={"llm_score": score_res.score, "score_result": score_res}
                    )
                    scored_jobs.append(updated)
                except Exception as exc:
                    logger.error(
                        "Error scoring job %s (%s): %s. Skipping job...",
                        job.id,
                        job.title,
                        exc,
                    )
                    # Keep unscored in the list with llm_score=None
                    scored_jobs.append(job)
                progress.advance(score_task)

        # Count funnel metrics
        successfully_scored = sum(1 for j in scored_jobs if j.llm_score is not None)
        funnel.successfully_scored = successfully_scored
        funnel.unscored = len(scored_jobs) - successfully_scored

    # Step 5: Report Generation
    console.print("\n[bold cyan]Step 5/5: Generating Markdown report...[/bold cyan]")
    model_label = (
        f"{cfg.llm.ollama.model} (Ollama)"
        if cfg.llm.backend == "ollama"
        else f"{cfg.llm.openrouter.model} (OpenRouter)"
    )
    if dry_run:
        model_label += " [Dry Run - Embeddings Only]"

    report_path = generate_markdown_report(
        jobs=scored_jobs,
        profile=profile,
        model_name=model_label,
        funnel=funnel,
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

    console.print(f"\n[bold green]✓ Done![/bold green] Report saved to: [bold underline]{report_path}[/bold underline]\n")


def main() -> None:
    """Entrypoint with graceful Ctrl+C handling."""
    try:
        app()
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user. Exiting cleanly.[/yellow]")
        sys.exit(130)


if __name__ == "__main__":
    main()
