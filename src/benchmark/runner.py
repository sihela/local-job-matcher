"""Execution orchestrators for `jobmatcher benchmark` (LLM, --baseline, and --ranker modes)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import httpx

from src.benchmark.diagnostics import (
    BaselineBenchmarkEvaluation,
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
    RankerBenchmarkEvaluation,
    evaluate_model_benchmark,
    evaluate_ranker_benchmark,
)
from src.benchmark.report import (
    generate_benchmark_report,
    generate_ranker_benchmark_report,
)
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


def prepare_benchmark_cases(
    config: AppConfig,
    *,
    benchmarks_dir: Path = Path("benchmarks"),
    split: BenchmarkSplit = "dev",
    variants: VariantMode = "both",
    seed: Optional[int] = None,
):
    """Load benchmark profile, clean jobs, expected labels, and expand requested variants."""
    eff_seed = config.benchmark.variant_seed if seed is None else seed
    score_cfg = config.llm.get_step_config("score")
    profile, base_jobs, expected_map = load_benchmark_dataset(
        benchmarks_dir=benchmarks_dir,
        split=split,
    )
    bench_jobs = build_benchmark_jobs(
        base_jobs,
        variants=variants,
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
    variants: VariantMode = "both",
    seed: Optional[int] = None,
    timeout_override: Optional[float] = None,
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
    baseline: bool = False,
    debug_quotes: bool = False,
    timing_detail: bool = False,
    explanations_test: bool = False,
) -> Tuple[List[ModelBenchmarkEvaluation], Path, Optional[str]]:
    """
    Execute the synthetic LLM benchmark across `models` (and/or `--baseline` code-only
    scoring), compute embedding similarities for `final_score`, check thresholds,
    track `--split final` held-out state, and write `output/benchmark-<timestamp>.md`.
    """
    if preloaded_data is not None:
        profile, bench_jobs, expected_map, eff_seed = preloaded_data
    else:
        profile, bench_jobs, expected_map, eff_seed = prepare_benchmark_cases(
            config,
            benchmarks_dir=benchmarks_dir,
            split=split,
            variants=variants,
            seed=seed,
        )

    # Populate embedding similarities identically to `run` (db=None so variants stay independent)
    ranker = EmbeddingRanker(
        config=config.embeddings,
        db=None,
        model_instance=embedding_model_instance,
    )
    similarities = ranker.compute_similarities(bench_jobs, profile)
    bench_jobs = [
        job.model_copy(update={"embedding_score": similarities.get(job.id, job.embedding_score)})
        for job in bench_jobs
    ]

    score_cfg = config.llm.get_step_config("score")
    safety_limits = config.llm.safety_limits
    prompt_version = compute_prompt_version(
        evidence_first=bool(config.llm.evidence_first),
        max_list_items=safety_limits.max_list_items,
        max_text_chars=safety_limits.max_text_chars,
    )
    schema = scoring_v2.build_scoring_schema(
        evidence_first=bool(config.llm.evidence_first),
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

    few_shot_overlaps: List[FewShotJobOverlap] = []
    if debug_quotes:
        few_shot_overlaps = find_few_shot_job_overlaps(
            bench_jobs,
            min_consecutive_words=6,
            max_job_chars=score_cfg.max_job_chars,
        )

    explanations_skip_reason: Optional[str] = None
    evaluations: List[ModelBenchmarkEvaluation] = []
    if models:
        # When --debug-quotes is enabled, bypass score cache so raw rejected quotes are captured.
        eff_db = None if debug_quotes else db
        model_stats = run_model_comparison(
            models=models,
            jobs=bench_jobs,
            profile=profile,
            config=config,
            db=eff_db,
            timeout_override=timeout_override,
            lifecycle=lifecycle,
            transport=transport,
            provider_factory=provider_factory,
            clock=clock,
            is_tty=is_tty,
        )

        allowed_expl = False
        if explanations_test:
            allowed_expl, skip_msg = schema_allows_explanations_test(schema_field_order)
            if not allowed_expl:
                explanations_skip_reason = skip_msg

        for ms in model_stats:
            ev = evaluate_model_benchmark(
                stats=ms,
                jobs=bench_jobs,
                expected_map=expected_map,
                bench_cfg=config.benchmark,
                variants_mode=variants,
                scoring_config=config.scoring,
            )
            ev.field_token_breakdown = estimate_field_token_breakdown(
                ms.raw_outputs.values(),
                avg_api_gen_tokens=ms.avg_gen_tokens,
            )
            if debug_quotes:
                ev.quote_diagnostics = collect_quote_diagnostics(
                    ms.model,
                    ms,
                    bench_jobs,
                    profile,
                    max_job_chars=score_cfg.max_job_chars,
                )
                ev.few_shot_overlaps = list(few_shot_overlaps)

            if explanations_test:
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
                        config=config,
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

    baseline_eval: Optional[BaselineBenchmarkEvaluation] = None
    if baseline:
        baseline_eval = evaluate_baseline_benchmark(
            bench_jobs,
            expected_map,
            profile,
            config.scoring,
            max_job_chars=score_cfg.max_job_chars,
        )

    report_path = generate_benchmark_report(
        evaluations,
        split=split,
        variants=variants,
        prompt_version=prompt_version,
        job_count=len(bench_jobs),
        seed=eff_seed,
        schema_field_order=schema_field_order,
        final_warning=final_warning,
        baseline_eval=baseline_eval,
        debug_quotes=debug_quotes,
        timing_detail=timing_detail,
        explanations_test=explanations_test,
        explanations_skip_reason=explanations_skip_reason,
        few_shot_overlaps=few_shot_overlaps,
        output_dir=output_dir,
        timestamp=timestamp,
    )

    return evaluations, report_path, final_warning


def run_ranker_benchmark(
    config: AppConfig,
    *,
    benchmarks_dir: Path = Path("benchmarks"),
    split: BenchmarkSplit = "dev",
    variants: VariantMode = "clean",
    seed: Optional[int] = None,
    model_instance: Any = None,
    output_dir: str | Path = "output",
    timestamp: Optional[datetime] = None,
) -> Tuple[RankerBenchmarkEvaluation, Path]:
    """
    Evaluate `EmbeddingRanker` alone on the synthetic benchmark dataset (no LLM calls)
    and write `output/benchmark-<timestamp>.md`.
    """
    profile, bench_jobs, expected_map, eff_seed = prepare_benchmark_cases(
        config,
        benchmarks_dir=benchmarks_dir,
        split=split,
        variants=variants,
        seed=seed,
    )

    ranker_cfg = config.embeddings.model_copy(
        update={"min_score": -1.0, "top_n": max(20, min(200, len(bench_jobs)))}
    )
    # Note: EmbeddingRanker caches embeddings by job_id; pass db=None so variant texts stay independent
    ranker = EmbeddingRanker(config=ranker_cfg, db=None, model_instance=model_instance)
    ranked = ranker.rank(bench_jobs, profile)

    evaluation = evaluate_ranker_benchmark(
        ranked_jobs=ranked,
        expected_map=expected_map,
        model_name=ranker_cfg.model,
    )
    report_path = generate_ranker_benchmark_report(
        evaluation,
        split=split,
        variants=variants,
        seed=eff_seed,
        output_dir=output_dir,
        timestamp=timestamp,
    )
    return evaluation, report_path
