"""Execution orchestrator for `jobmatcher benchmark`."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import httpx

from src.benchmark.diagnostics import (
    ExplanationsTestResult,
    FewShotJobOverlap,
    collect_quote_diagnostics,
    compare_explanations_test_runs,
    estimate_field_token_breakdown,
    evaluate_baseline_benchmark,
    find_few_shot_job_overlaps,
)
from src.benchmark.loader import BenchmarkSplit, ExpectedCase, load_benchmark_dataset
from src.benchmark.metrics import (
    ModelBenchmarkEvaluation,
    evaluate_model_benchmark,
    evaluate_ranker_benchmark,
)
from src.benchmark.report import generate_benchmark_report
from src.benchmark.state import DEFAULT_FINAL_STATE_PATH, check_and_record_final_split
from src.benchmark.variants import VariantMode, build_benchmark_jobs
from src.config import AppConfig
from src.db import Database
from src.llm.base import BaseLLMProvider
from src.llm.compare import run_model_comparison
from src.llm.lifecycle import ModelLifecycleManager
from src.llm.prompts import scoring_v2
from src.llm.prompts.scoring_v2 import (
    compute_prompt_version,
    get_scoring_schema_field_order,
    schema_allows_explanations_test,
)
from src.models import Job
from src.pipeline.ranker import EmbeddingRanker

VALID_EXPERIMENTS: Tuple[str, ...] = ("explanations-off",)


def resolve_variants_for_split(
    split: str,
    variants: Optional[str] = None,
) -> Tuple[VariantMode, str]:
    """
    Resolve `--variants` based on `--split`:
      - `dev` -> `clean` (fast clean screen)
      - `final` or `all` -> `both` (clean + messy evaluation)
    Returns `(resolved_variants, reason_label)`.
    """
    norm_split = split.strip().lower()
    if variants is None:
        if norm_split == "dev":
            return "clean", "default for split='dev'"
        return "both", f"default for split='{norm_split}'"
    norm_variants = variants.strip().lower()
    if norm_variants not in ("clean", "messy", "both"):
        raise ValueError(
            f"Invalid --variants '{variants}'. Choose from: clean, messy, both."
        )
    return norm_variants, "user-specified"  # type: ignore[return-value]


def prepare_benchmark_cases(
    config: AppConfig,
    *,
    benchmarks_dir: Path = Path("benchmarks"),
    split: BenchmarkSplit = "dev",
    variants: Optional[VariantMode] = None,
):
    """Load benchmark profile, clean jobs, expected labels, and expand requested variants."""
    eff_variants, _ = resolve_variants_for_split(split, variants)
    eff_seed = config.benchmark.variant_seed
    score_cfg = config.llm.get_step_config("score")
    profile, base_jobs, expected_map = load_benchmark_dataset(
        benchmarks_dir=benchmarks_dir,
        split=split,
    )
    bench_jobs = build_benchmark_jobs(
        base_jobs,
        variants=eff_variants,
        seed=eff_seed,
        max_job_chars=score_cfg.max_job_chars,
    )
    return profile, bench_jobs, expected_map, eff_seed


def run_llm_benchmark(
    models: List[str],
    config: AppConfig,
    db: Optional[Database] = None,
    *,
    benchmarks_dir: Path = Path("benchmarks"),
    split: BenchmarkSplit = "dev",
    variants: Optional[VariantMode] = None,
    timeout_override: Optional[float] = None,
    no_cache: bool = False,
    evidence_first: Optional[bool] = None,
    experiment: Optional[str] = None,
    lifecycle: Optional[ModelLifecycleManager] = None,
    transport: Optional[httpx.BaseTransport] = None,
    provider_factory: Optional[Callable[[str], BaseLLMProvider]] = None,
    embedding_model_instance: Any = None,
    clock: Callable[[], float] = time.monotonic,
    is_tty: Optional[bool] = None,
    output_dir: str | Path = "output",
    final_state_path: Path = DEFAULT_FINAL_STATE_PATH,
    timestamp: Optional[datetime] = None,
    preloaded_data: Optional[Tuple[Any, List[Job], Dict[str, ExpectedCase], int]] = None,
) -> Tuple[List[ModelBenchmarkEvaluation], Path, Optional[str]]:
    """
    Execute the synthetic benchmark across `models` (or no-model baseline + ranker only when
    `models` is empty), always computing `code only (no model)` baseline, `EmbeddingRanker`
    evaluation, quote diagnostics, per-job timings, warnings, and writing both
    `output/benchmark-<timestamp>.md` and `output/benchmark-<timestamp>.json`.
    """
    norm_experiment: Optional[str] = None
    if experiment is not None:
        norm_experiment = experiment.strip().lower()
        if norm_experiment not in VALID_EXPERIMENTS:
            raise ValueError(
                f"Unknown experiment '{experiment}'. Valid experiments: {', '.join(VALID_EXPERIMENTS)}."
            )

    eff_config = config
    if evidence_first is not None:
        eff_config = config.model_copy(
            update={
                "llm": config.llm.model_copy(
                    update={"evidence_first": bool(evidence_first)}
                )
            }
        )

    eff_variants, variants_reason = resolve_variants_for_split(split, variants)

    if preloaded_data is not None:
        profile, bench_jobs, expected_map, eff_seed = preloaded_data
    else:
        profile, bench_jobs, expected_map, eff_seed = prepare_benchmark_cases(
            eff_config,
            benchmarks_dir=benchmarks_dir,
            split=split,
            variants=eff_variants,
        )

    # Populate embedding similarities identically to `run` (db=None so variants stay independent)
    ranker = EmbeddingRanker(
        config=eff_config.embeddings,
        db=None,
        model_instance=embedding_model_instance,
    )
    similarities = ranker.compute_similarities(bench_jobs, profile)
    bench_jobs = [
        job.model_copy(update={"embedding_score": similarities.get(job.id, job.embedding_score)})
        for job in bench_jobs
    ]
    ranked_for_eval = sorted(
        bench_jobs,
        key=lambda j: j.embedding_score if j.embedding_score is not None else -1.0,
        reverse=True,
    )
    ranker_eval = evaluate_ranker_benchmark(
        ranked_jobs=ranked_for_eval,
        expected_map=expected_map,
        model_name=eff_config.embeddings.model,
    )

    score_cfg = eff_config.llm.get_step_config("score")
    safety_limits = eff_config.llm.safety_limits
    prompt_version = compute_prompt_version(
        evidence_first=bool(eff_config.llm.evidence_first),
        max_list_items=safety_limits.max_list_items,
        max_text_chars=safety_limits.max_text_chars,
    )
    schema = scoring_v2.build_scoring_schema(
        evidence_first=bool(eff_config.llm.evidence_first),
        max_list_items=safety_limits.max_list_items,
        max_text_chars=safety_limits.max_text_chars,
    )
    schema_field_order = get_scoring_schema_field_order(schema)

    final_warning: Optional[str] = None
    if models and split in ("final", "all"):
        final_warning = check_and_record_final_split(
            prompt_version=prompt_version,
            models=models,
            state_path=final_state_path,
            now=timestamp,
        )

    few_shot_overlaps: List[FewShotJobOverlap] = find_few_shot_job_overlaps(
        bench_jobs,
        min_consecutive_words=6,
        max_job_chars=score_cfg.max_job_chars,
    )

    run_explanations_exp = norm_experiment == "explanations-off"
    explanations_skip_reason: Optional[str] = None
    evaluations: List[ModelBenchmarkEvaluation] = []
    if models:
        eff_db = None if no_cache else db
        model_stats = run_model_comparison(
            models=models,
            jobs=bench_jobs,
            profile=profile,
            config=eff_config,
            db=eff_db,
            timeout_override=timeout_override,
            lifecycle=lifecycle,
            transport=transport,
            provider_factory=provider_factory,
            clock=clock,
            is_tty=is_tty,
        )

        allowed_expl = False
        if run_explanations_exp:
            allowed_expl, skip_msg = schema_allows_explanations_test(schema_field_order)
            if not allowed_expl:
                explanations_skip_reason = skip_msg

        for ms in model_stats:
            ev = evaluate_model_benchmark(
                stats=ms,
                jobs=bench_jobs,
                expected_map=expected_map,
                bench_cfg=eff_config.benchmark,
                variants_mode=eff_variants,
                scoring_config=eff_config.scoring,
                profile=profile,
                max_job_chars=score_cfg.max_job_chars,
            )
            ev.field_token_breakdown = estimate_field_token_breakdown(
                ms.raw_outputs.values(),
                avg_api_gen_tokens=ms.avg_gen_tokens,
            )
            ev.quote_diagnostics = collect_quote_diagnostics(
                ms.model,
                ms,
                bench_jobs,
                profile,
                max_job_chars=score_cfg.max_job_chars,
                scoring_config=eff_config.scoring,
            )
            ev.few_shot_overlaps = list(few_shot_overlaps)

            if run_explanations_exp:
                if not allowed_expl:
                    ev.explanations_test = ExplanationsTestResult(
                        model=ms.model,
                        schema_field_order=list(schema_field_order),
                        executed=False,
                        skip_reason=explanations_skip_reason,
                    )
                else:
                    no_expl_stats_list = run_model_comparison(
                        models=[ms.model],
                        jobs=bench_jobs,
                        profile=profile,
                        config=eff_config,
                        db=eff_db,
                        timeout_override=timeout_override,
                        omit_explanations=True,
                        lifecycle=lifecycle,
                        transport=transport,
                        provider_factory=provider_factory,
                        clock=clock,
                        is_tty=is_tty,
                    )
                    ev.explanations_test = compare_explanations_test_runs(
                        ms.model,
                        schema_field_order,
                        bench_jobs,
                        ms,
                        no_expl_stats_list[0],
                    )
            evaluations.append(ev)

    # Always compute code-only baseline (zero LLM calls)
    baseline_eval = evaluate_baseline_benchmark(
        bench_jobs,
        expected_map,
        profile,
        eff_config.scoring,
        max_job_chars=score_cfg.max_job_chars,
    )

    report_path = generate_benchmark_report(
        evaluations,
        split=split,
        variants=eff_variants,
        variants_reason=variants_reason,
        prompt_version=prompt_version,
        job_count=len(bench_jobs),
        seed=eff_seed,
        schema_field_order=schema_field_order,
        final_warning=final_warning,
        baseline_eval=baseline_eval,
        ranker_eval=ranker_eval,
        experiment=norm_experiment,
        explanations_skip_reason=explanations_skip_reason,
        few_shot_overlaps=few_shot_overlaps,
        output_dir=output_dir,
        timestamp=timestamp,
    )

    return evaluations, report_path, final_warning
