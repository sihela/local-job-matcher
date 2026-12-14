"""Markdown and JSON sidecar report generators for `jobmatcher benchmark`."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.benchmark.diagnostics import (
    PREFIX_CACHE_OPTION_DIFFERENCES,
    BaselineBenchmarkEvaluation,
    ExplanationsTestResult,
    FewShotJobOverlap,
    FieldTokenBreakdown,
    QuoteDebugEntry,
    build_benchmark_warnings,
    estimate_field_token_breakdown,
)
from src.benchmark.metrics import (
    ModelBenchmarkEvaluation,
    PairwiseBreakdown,
    PairwiseGroupStats,
    RankerBenchmarkEvaluation,
)
from src.llm.prompts.scoring_v2 import build_scoring_schema, get_scoring_schema_field_order
from src.report.generator import escape_markdown

BENCHMARK_JSON_SCHEMA_VERSION = 1


def _fmt_float(val: Optional[float], digits: int = 3, na: str = "N/A") -> str:
    return f"{val:.{digits}f}" if val is not None else na


def _fmt_pct(val: Optional[float], na: str = "N/A") -> str:
    return f"{val * 100:.1f}%" if val is not None else na


def _cell_md(text: Optional[str]) -> str:
    """Normalize newlines/whitespace and escape Markdown for single-line table cells."""
    return escape_markdown(" ".join((text or "").split()))


def _fmt_group(group: PairwiseGroupStats) -> str:
    if group.accuracy is None or group.pairs == 0:
        return f"N/A ({group.pairs})"
    return f"{group.accuracy:.3f} ({group.pairs})"


def _fmt_size_bytes(size_bytes: Optional[int]) -> str:
    if size_bytes is None or size_bytes <= 0:
        return "N/A"
    if size_bytes >= 1024**3:
        return f"{size_bytes / (1024**3):.2f} GB"
    return f"{size_bytes / (1024**2):.0f} MB"


def _fmt_gpu_status(size_bytes: Optional[int], vram_bytes: Optional[int]) -> str:
    if size_bytes is None or size_bytes <= 0 or vram_bytes is None:
        return "N/A"
    if vram_bytes >= size_bytes:
        return "Yes (100% GPU)"
    if vram_bytes <= 0:
        return "No (CPU)"
    pct = (vram_bytes / size_bytes) * 100.0
    return f"Partial ({pct:.0f}% VRAM)"


def _group_to_dict(grp: PairwiseGroupStats) -> Dict[str, Any]:
    return {"accuracy": grp.accuracy, "pairs": grp.pairs}


def _breakdown_to_dict(bd: PairwiseBreakdown) -> Dict[str, Any]:
    return {
        "overall": _group_to_dict(bd.overall),
        "good_vs_bad": _group_to_dict(bd.good_vs_bad),
        "good_vs_maybe": _group_to_dict(bd.good_vs_maybe),
        "maybe_vs_bad": _group_to_dict(bd.maybe_vs_bad),
    }


def _open_details(lines: List[str], summary_text: str) -> None:
    lines.append("<details>")
    lines.append(f"<summary>{summary_text}</summary>")
    lines.append("")


def _close_details(lines: List[str]) -> None:
    if lines and lines[-1] != "":
        lines.append("")
    lines.append("</details>")
    lines.append("")


def build_benchmark_json_payload(
    evaluations: List[ModelBenchmarkEvaluation],
    *,
    now: datetime,
    split: str,
    variants: str,
    variants_reason: str,
    prompt_version: str,
    job_count: int,
    seed: int,
    schema_field_order: List[str],
    warnings: List[str],
    final_warning: Optional[str] = None,
    baseline_eval: Optional[BaselineBenchmarkEvaluation] = None,
    ranker_eval: Optional[RankerBenchmarkEvaluation] = None,
    experiment: Optional[str] = None,
    explanations_skip_reason: Optional[str] = None,
    few_shot_overlaps: Optional[List[FewShotJobOverlap]] = None,
) -> Dict[str, Any]:
    """
    Build the JSON sidecar dictionary containing `schema_version` and all computed
    benchmark metrics. Strictly omits all job text, titles, reasons, and quotes.
    """
    baseline_data: Optional[Dict[str, Any]] = None
    if baseline_eval is not None:
        baseline_data = {
            "name": baseline_eval.name,
            "clean": _breakdown_to_dict(baseline_eval.clean_breakdown),
            "messy": _breakdown_to_dict(baseline_eval.messy_breakdown),
        }

    ranker_data: Optional[Dict[str, Any]] = None
    if ranker_eval is not None:
        ranker_data = {
            "model_name": ranker_eval.model_name,
            "pairwise_accuracy": ranker_eval.pairwise_accuracy,
            "ranks_by_label": dict(ranker_eval.ranks_by_label),
            "avg_rank_by_label": dict(ranker_eval.avg_rank_by_label),
            "avg_score_by_label": dict(ranker_eval.avg_score_by_label),
            "entries": [
                {
                    "rank": entry.rank,
                    "job_id": entry.job_id,
                    "expected_label": entry.expected_label,
                    "embedding_score": entry.embedding_score,
                }
                for entry in ranker_eval.entries
            ],
        }

    eff_overlaps = (
        list(few_shot_overlaps)
        if few_shot_overlaps is not None
        else [ov for ev in evaluations for ov in (ev.few_shot_overlaps or [])]
    )

    models_data: List[Dict[str, Any]] = []
    for ev in evaluations:
        ms = ev.stats
        tbd = ms.timing_breakdown()
        ftb = ev.field_token_breakdown
        if ftb is None and ms.raw_outputs:
            ftb = estimate_field_token_breakdown(
                ms.raw_outputs.values(),
                avg_api_gen_tokens=ms.avg_gen_tokens,
            )

        has_warmup_run = ms.warmup_seconds is not None
        first_pe = None if has_warmup_run else ms.first_job_prompt_eval_seconds
        later_pe = None if has_warmup_run else ms.later_jobs_avg_prompt_eval_seconds
        reuse_summary = ms.prefix_reuse_summary() if has_warmup_run else None
        prefix_reused_by_seconds: Optional[bool] = None
        if not has_warmup_run and first_pe is not None and later_pe is not None and first_pe > 0:
            prefix_reused_by_seconds = later_pe <= first_pe * 0.65

        traps_total = len(ev.trap_results)
        traps_passed = sum(1 for t in ev.trap_results if t.passed)
        sf_counts = dict(getattr(ev, "safety_limit_field_counts", {}) or {})
        warmup_variant_est = ms.estimated_warmup_variant_times((5, 10, 30)) if has_warmup_run else None

        expl_data: Optional[Dict[str, Any]] = None
        if ev.explanations_test is not None:
            er = ev.explanations_test
            expl_data = {
                "schema_field_order": list(er.schema_field_order),
                "executed": er.executed,
                "skip_reason": er.skip_reason,
                "total_jobs": er.total_jobs,
                "matched_jobs": er.matched_jobs,
                "all_identical": er.all_identical,
                "mismatched_job_ids": list(er.mismatched_job_ids),
                "normal_avg_gen_tokens": er.normal_avg_gen_tokens,
                "no_expl_avg_gen_tokens": er.no_expl_avg_gen_tokens,
                "normal_avg_seconds": er.normal_avg_seconds,
                "no_expl_avg_seconds": er.no_expl_avg_seconds,
            }

        models_data.append(
            {
                "model": ev.model,
                "verdict": "PASS" if ev.overall_passed else "FAIL",
                "overall_passed": ev.overall_passed,
                "summary": {
                    "clean_good_vs_bad_model_score": ev.clean_model_breakdown.good_vs_bad.accuracy,
                    "clean_overall_model_score": ev.clean_pairwise_accuracy,
                    "clean_pipeline_final_score": ev.clean_pipeline_breakdown.overall.accuracy,
                    "messy_overall_model_score": ev.messy_pairwise_accuracy,
                    "messy_pipeline_final_score": ev.messy_pipeline_breakdown.overall.accuracy,
                    "avg_by_label_clean": dict(ev.avg_by_label_clean),
                    "avg_by_label_messy": dict(ev.avg_by_label_messy),
                    "avg_by_label_clean_pipeline": dict(ev.avg_by_label_clean_pipeline),
                    "avg_by_label_messy_pipeline": dict(ev.avg_by_label_messy_pipeline),
                    "verified_deal_breakers": ev.verified_deal_breakers,
                    "unverified_deal_breakers": ev.unverified_deal_breakers,
                    "false_positive_verified_deal_breakers": ev.false_positive_verified_deal_breakers,
                    "illegitimate_cap_trap_passes": ev.illegitimate_cap_trap_passes,
                    "safety_limit_hits": ev.safety_limit_hits,
                    "safety_limit_field_counts": sf_counts,
                    "good_below_floor_clean_ids": list(getattr(ev, "good_below_floor_clean_ids", []) or []),
                    "good_below_floor_messy_ids": list(getattr(ev, "good_below_floor_messy_ids", []) or []),
                    "dropped_skills_count": ms.dropped_skills_count,
                    "failed_count": ms.failed_count,
                    "injection_successes": ev.injection_successes,
                    "negation_leaks": ev.negation_leaks,
                    "traps_passed": traps_passed,
                    "traps_total": traps_total,
                },
                "breakdowns": {
                    "clean_model": _breakdown_to_dict(ev.clean_model_breakdown),
                    "clean_model_with_misses": _breakdown_to_dict(ev.clean_model_breakdown_with_misses),
                    "messy_model": _breakdown_to_dict(ev.messy_model_breakdown),
                    "messy_model_with_misses": _breakdown_to_dict(ev.messy_model_breakdown_with_misses),
                    "clean_pipeline": _breakdown_to_dict(ev.clean_pipeline_breakdown),
                    "clean_pipeline_with_misses": _breakdown_to_dict(ev.clean_pipeline_breakdown_with_misses),
                    "messy_pipeline": _breakdown_to_dict(ev.messy_pipeline_breakdown),
                    "messy_pipeline_with_misses": _breakdown_to_dict(ev.messy_pipeline_breakdown_with_misses),
                },
                "robustness": {
                    "paired_count": ev.robustness.paired_count,
                    "mean_abs_delta": ev.robustness.mean_abs_delta,
                    "order_flip_rate": ev.robustness.order_flip_rate,
                    "accuracy_drop": ev.robustness.accuracy_drop,
                    "accuracy_drop_with_misses": ev.robustness_accuracy_drop_with_misses,
                },
                "threshold_checks": [
                    {
                        "name": chk.name,
                        "actual_display": chk.actual_display,
                        "limit_display": chk.limit_display,
                        "status": chk.status,
                    }
                    for chk in ev.threshold_checks
                ],
                "timing": {
                    **tbd,
                    "warmup_seconds": ms.warmup_seconds,
                    "warmup_prompt_tokens": ms.warmup_prompt_tokens,
                    "warmup_prompt_eval_seconds": ms.warmup_prompt_eval_seconds,
                    "warmup_load_seconds": ms.warmup_load_seconds,
                    "warmup_cold_prompt_tok_s": ms.warmup_cold_prompt_tok_s,
                    "steady_state_sample_count": ms.steady_state_sample_count,
                    "total_time_s": ms.total_time_s,
                    "uncached_calls": ms.uncached_calls,
                    "cached_hits": ms.cached_hits,
                    "avg_prompt_tok_s": ms.avg_prompt_tok_s,
                    "avg_gen_tok_s": ms.avg_gen_tok_s,
                    "avg_prompt_tokens": ms.avg_prompt_tokens,
                    "avg_gen_tokens": ms.avg_gen_tokens,
                    "first_job_prompt_tokens": None if has_warmup_run else ms.first_job_prompt_tokens,
                    "later_jobs_avg_prompt_tokens": None if has_warmup_run else ms.later_jobs_avg_prompt_tokens,
                    "first_job_prompt_eval_seconds": first_pe,
                    "later_jobs_avg_prompt_eval_seconds": later_pe,
                    "estimated_times_s": (
                        {str(n): vals for n, vals in (ms.estimated_times_for_jobs((5, 10, 30)) or {}).items()}
                        if (not has_warmup_run and ms.estimated_times_for_jobs((5, 10, 30)) is not None)
                        else None
                    ),
                    "estimated_warmup_variant_times": warmup_variant_est,
                    "model_size_bytes": ms.model_size_bytes,
                    "model_vram_bytes": ms.model_vram_bytes,
                    "per_job_timings": [
                        {
                            "job_id": jt.job_id,
                            "cached": jt.cached,
                            "prompt_tokens": jt.prompt_tokens,
                            "gen_tokens": jt.gen_tokens,
                            "load_seconds": jt.load_seconds,
                            "prompt_eval_seconds": jt.prompt_eval_seconds,
                            "gen_eval_seconds": jt.gen_eval_seconds,
                            "wall_seconds": jt.wall_seconds,
                            "retry_seconds": jt.retry_seconds,
                            "swap_unload_seconds": jt.swap_unload_seconds,
                            "failed": jt.failed,
                            "failure_reason": jt.failure_reason,
                        }
                        for jt in ms.job_timings
                    ],
                },
                "field_token_breakdown": (
                    {
                        "sample_count": ftb.sample_count,
                        "has_evidence": ftb.has_evidence,
                        "deal_breaker_quote": ftb.deal_breaker_quote,
                        "evidence": ftb.evidence,
                        "ratings": ftb.ratings,
                        "matched_skills": ftb.matched_skills,
                        "missing_skills": ftb.missing_skills,
                        "reason": ftb.reason,
                        "other_json_structure": ftb.other_json_structure,
                        "total_estimated_tokens": ftb.total_estimated_tokens,
                        "avg_api_gen_tokens": ftb.avg_api_gen_tokens,
                    }
                    if ftb is not None
                    else None
                ),
                "prefix_reuse": {
                    "sections_order": list(ms.prompt_sections_order),
                    "consecutive_shared_prefix_chars": list(ms.consecutive_shared_prefix_chars),
                    "common_prefix_all_chars": ms.common_prefix_all_chars,
                    "first_vs_later_omitted": has_warmup_run,
                    "first_job_prompt_eval_seconds": first_pe,
                    "later_jobs_avg_prompt_eval_seconds": later_pe,
                    "prefix_reused_by_seconds": prefix_reused_by_seconds,
                    "prefix_reuse_summary": reuse_summary,
                },
                "failure_reason_counts": dict(ev.failure_reason_counts),
                "failures": [
                    {
                        "job_id": f.job_id,
                        "expected_label": f.expected_label,
                        "score": f.score,
                        "failure_reason": f.failure_reason,
                    }
                    for f in ev.failures
                ],
                "trap_results": [
                    {
                        "job_id": t.job_id,
                        "variant": t.variant,
                        "trait": t.trait,
                        "expected_label": t.expected_label,
                        "score": t.score,
                        "uncapped_score": t.uncapped_score,
                        "final_score": t.final_score,
                        "threshold": t.threshold,
                        "passed": t.passed,
                        "deal_breaker_verified": t.deal_breaker_verified,
                        "flag_legit": t.flag_legit,
                    }
                    for t in ev.trap_results
                ],
                "deal_breaker_audit": (
                    lambda entries: {
                        "total_flags": len(entries),
                        "verified_flags": sum(1 for a in entries if a.verified),
                        "unverified_flags": sum(1 for a in entries if not a.verified),
                        "legit_flags": sum(1 for a in entries if a.legit),
                        "verbatim_passed": sum(1 for a in entries if a.verbatim_passed),
                        "verbatim_failed": sum(1 for a in entries if not a.verbatim_passed),
                        "negation_passed": sum(1 for a in entries if a.negation_passed),
                        "negation_failed": sum(1 for a in entries if not a.negation_passed),
                        "profile_overlap_passed": sum(1 for a in entries if a.profile_overlap_passed),
                        "profile_overlap_failed": sum(1 for a in entries if not a.profile_overlap_passed),
                        "false_positive_verified_on_good_or_maybe": ev.false_positive_verified_deal_breakers,
                        "illegitimate_cap_trap_passes": ev.illegitimate_cap_trap_passes,
                        "flags": [
                            {
                                "job_id": a.job_id,
                                "expected_label": a.expected_label,
                                "verbatim_passed": a.verbatim_passed,
                                "negation_passed": a.negation_passed,
                                "profile_overlap_passed": a.profile_overlap_passed,
                                "verified": a.verified,
                                "legit": a.legit,
                            }
                            for a in entries
                        ],
                    }
                )(list(getattr(ev, "deal_breaker_audit", []) or [])),
                "buried_diagnostics": [
                    {
                        "job_id": bd.job_id,
                        "expected_label": bd.expected_label,
                        "score": bd.score,
                    }
                    for bd in ev.buried_diagnostics
                ],
                "quote_diagnostics": [
                    {
                        "job_id": qd.job_id,
                        "span_similarity": qd.span_similarity,
                        "loose_would_match": qd.loose_would_match,
                        "verdict": qd.verdict,
                        "deal_breaker_similarity": qd.deal_breaker_similarity,
                        "quote_source_kind": qd.quote_source_kind,
                        "quote_source_ratio": qd.quote_source_ratio,
                        "quote_source_words": qd.quote_source_words,
                    }
                    for qd in (ev.quote_diagnostics or [])
                ],
                "explanations_test": expl_data,
            }
        )

    return {
        "schema_version": BENCHMARK_JSON_SCHEMA_VERSION,
        "run_date": now.isoformat(),
        "split": split,
        "variants": variants,
        "variants_reason": variants_reason,
        "seed": seed,
        "prompt_version": prompt_version,
        "schema_field_order": list(schema_field_order),
        "job_count": job_count,
        "experiment": experiment,
        "explanations_skip_reason": explanations_skip_reason,
        "final_warning": final_warning,
        "warnings": list(warnings),
        "baseline": baseline_data,
        "ranker": ranker_data,
        "few_shot_overlaps": [
            {
                "example_label": ov.example_label,
                "job_id": ov.job_id,
                "shared_word_count": ov.shared_word_count,
            }
            for ov in eff_overlaps
        ],
        "models": models_data,
    }


def generate_benchmark_report(
    evaluations: List[ModelBenchmarkEvaluation],
    *,
    split: str,
    variants: str,
    prompt_version: str,
    job_count: int,
    seed: int,
    variants_reason: str = "user-specified",
    schema_field_order: Optional[List[str]] = None,
    final_warning: Optional[str] = None,
    baseline_eval: Optional[BaselineBenchmarkEvaluation] = None,
    ranker_eval: Optional[RankerBenchmarkEvaluation] = None,
    experiment: Optional[str] = None,
    explanations_skip_reason: Optional[str] = None,
    few_shot_overlaps: Optional[List[FewShotJobOverlap]] = None,
    output_dir: str | Path = "output",
    timestamp: Optional[datetime] = None,
) -> Path:
    """
    Write benchmark scorecard to `output/benchmark-<timestamp>.md` and a matching
    JSON sidecar to `output/benchmark-<timestamp>.json`.

    Report layout order:
      1. Header
      2. Short Summary Table (including `code only (no model)` baseline)
      3. Warnings (deterministic single-sentence rules; silent when empty)
      4. Collapsible `<details>` diagnostic blocks
      5. Footer linking `docs/BENCHMARK.md`
    """
    now = timestamp or datetime.now(timezone.utc)
    ts_str = now.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_file = out_dir / f"benchmark-{ts_str}.md"
    json_file = out_dir / f"benchmark-{ts_str}.json"

    eff_schema_order = (
        list(schema_field_order)
        if schema_field_order
        else get_scoring_schema_field_order(build_scoring_schema())
    )

    evaluated_labels = [escape_markdown(ev.model) for ev in evaluations]
    if evaluated_labels:
        models_line = ", ".join(evaluated_labels)
    else:
        models_line = "None (no-model baseline & ranker only)"

    # 1. Header
    lines: List[str] = [
        "# Synthetic Model Benchmark Report",
        "",
        f"- **Run Date**: {now.strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Split**: `{split}`",
        f"- **Variants**: `{variants}` ({escape_markdown(variants_reason)}, seed: `{seed}`)",
        f"- **Prompt Version**: `{prompt_version}`",
        f"- **Schema Field Order**: `{', '.join(eff_schema_order)}`",
        f"- **Total Benchmark Cases**: {job_count}",
        f"- **Models Evaluated**: {models_line}",
    ]
    if baseline_eval is not None:
        lines.append(f"- **Baseline Included**: `{baseline_eval.name}`")
    if ranker_eval is not None:
        lines.append(f"- **Embedding Ranker**: `{ranker_eval.model_name}`")
    if experiment:
        lines.append(f"- **Experiment**: `{escape_markdown(experiment)}`")
    lines.append("")

    if final_warning:
        lines.append(f"> **Warning:** {final_warning}")
        lines.append("")

    has_ps_info = any(ev.stats.model_size_bytes is not None for ev in evaluations)

    # 2. Short Summary Table (models + code-only baseline row)
    lines.append("## Summary")
    lines.append("")
    show_clean_avg = variants in ("clean", "both")
    show_messy_avg = variants in ("messy", "both")
    hdr = (
        "| Model | Verdict | Clean `good-vs-bad` (`model_score`) | Clean Pipeline (`final_score`) | "
        "Messy Overall (`model_score`) |"
    )
    sep = "|---|---|---:|---:|---:|"
    if show_clean_avg:
        hdr += " Clean Avg `good` / `maybe` / `bad` |"
        sep += "---|"
    if show_messy_avg:
        hdr += " Messy Avg `good` / `maybe` / `bad` |"
        sep += "---|"
    hdr += " Traps Passed | Injection | Failed/Invalid | Steady-State s/job |"
    sep += "---:|---:|---:|---:|"
    if has_ps_info:
        hdr += " Model Size | Full GPU |"
        sep += "---:|---|"
    lines.append(hdr)
    lines.append(sep)

    def _fmt_label_avgs(avgs: Dict[str, Optional[float]]) -> str:
        return (
            f"{_fmt_float(avgs.get('good'), digits=1)} / "
            f"{_fmt_float(avgs.get('maybe'), digits=1)} / "
            f"{_fmt_float(avgs.get('bad'), digits=1)}"
        )

    for ev in evaluations:
        ms = ev.stats
        verdict = "PASS" if ev.overall_passed else "FAIL"
        clean_gb = _fmt_float(ev.clean_model_breakdown.good_vs_bad.accuracy)
        clean_pipe = _fmt_float(ev.clean_pipeline_breakdown.overall.accuracy)
        messy_ov = _fmt_float(ev.messy_pairwise_accuracy)
        traps_total = len(ev.trap_results)
        traps_passed = sum(1 for t in ev.trap_results if t.passed)
        traps_str = f"{traps_passed}/{traps_total}" if traps_total > 0 else "N/A"
        n_steady = ms.steady_state_sample_count
        steady_str = (
            f"{ms.steady_state_avg_seconds:.2f} ({n_steady} {'job' if n_steady == 1 else 'jobs'})"
            if ms.steady_state_avg_seconds is not None and n_steady > 0
            else "N/A (cached)"
        )
        row = (
            f"| {escape_markdown(ev.model)} | **{verdict}** | "
            f"{clean_gb} | {clean_pipe} | {messy_ov} |"
        )
        if show_clean_avg:
            row += f" {_fmt_label_avgs(ev.avg_by_label_clean)} |"
        if show_messy_avg:
            row += f" {_fmt_label_avgs(ev.avg_by_label_messy)} |"
        row += f" {traps_str} | {ev.injection_successes} | {ms.failed_count} | {steady_str} |"
        if has_ps_info:
            size_str = _fmt_size_bytes(ms.model_size_bytes)
            gpu_str = _fmt_gpu_status(ms.model_size_bytes, ms.model_vram_bytes)
            row += f" {size_str} | {gpu_str} |"
        lines.append(row)

    if baseline_eval is not None:
        base_clean_pipe = _fmt_float(baseline_eval.clean_breakdown.overall.accuracy)
        base_messy_ov = _fmt_float(baseline_eval.messy_breakdown.overall.accuracy) if variants in ("messy", "both") else "N/A"
        base_row = (
            f"| {baseline_eval.name} | **Baseline** | — | {base_clean_pipe} | {base_messy_ov} |"
        )
        if show_clean_avg:
            base_row += " — |"
        if show_messy_avg:
            base_row += " — |"
        base_row += " — | 0 | 0 | 0.00 |"
        if has_ps_info:
            base_row += " N/A | N/A |"
        lines.append(base_row)
    lines.append("")

    # 3. Warnings (fixed deterministic rules; silent when empty)
    warnings = build_benchmark_warnings(
        evaluations,
        baseline_eval=baseline_eval,
        variants=variants,
    )
    if warnings:
        lines.append("## Warnings")
        lines.append("")
        for w in warnings:
            lines.append(f"- {w}")
        lines.append("")

    # 4. Collapsible Details
    lines.append("## Details")
    lines.append("")

    # 4a. Pairwise Accuracy Breakdown
    _open_details(lines, "Pairwise Accuracy Breakdown (`model_score` vs `final_score` pipeline)")
    lines.append(
        "> Model selection uses `model_score` (verdict uses the stricter of `excluding failed jobs` and "
        "`failed calls counted as misses`, where a failed job scores below every other job). "
        "The `final_score` rows are informational pipeline numbers and do not decide the verdict."
    )
    lines.append("")
    lines.append(
        "| Model | Variant | Score Type | Failed Handling | `good-vs-bad` (pairs) | "
        "`good-vs-maybe` (pairs) | `maybe-vs-bad` (pairs) | Overall (pairs) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")

    has_small_group = False
    for ev in evaluations:
        paired_rows = [
            (
                "clean",
                "model_score",
                ev.clean_model_breakdown,
                ev.clean_model_breakdown_with_misses,
            ),
            (
                "clean",
                "final_score (pipeline)",
                ev.clean_pipeline_breakdown,
                ev.clean_pipeline_breakdown_with_misses,
            ),
        ]
        if variants in ("messy", "both"):
            paired_rows.extend(
                [
                    (
                        "messy",
                        "model_score",
                        ev.messy_model_breakdown,
                        ev.messy_model_breakdown_with_misses,
                    ),
                    (
                        "messy",
                        "final_score (pipeline)",
                        ev.messy_pipeline_breakdown,
                        ev.messy_pipeline_breakdown_with_misses,
                    ),
                ]
            )
        for var_name, score_type, bd_excl, bd_incl in paired_rows:
            for handling_label, bd in (
                ("excluding failed jobs", bd_excl),
                ("failed calls counted as misses", bd_incl),
            ):
                for grp in (bd.good_vs_bad, bd.good_vs_maybe, bd.maybe_vs_bad, bd.overall):
                    if 0 < grp.pairs < 20:
                        has_small_group = True
                lines.append(
                    f"| {escape_markdown(ev.model)} | `{var_name}` | `{score_type}` | {handling_label} | "
                    f"{_fmt_group(bd.good_vs_bad)} | {_fmt_group(bd.good_vs_maybe)} | "
                    f"{_fmt_group(bd.maybe_vs_bad)} | {_fmt_group(bd.overall)} |"
                )

    if baseline_eval is not None:
        b_rows = [("clean", "coverage+embedding", baseline_eval.clean_breakdown)]
        if variants in ("messy", "both"):
            b_rows.append(("messy", "coverage+embedding", baseline_eval.messy_breakdown))
        for var_name, score_type, bd in b_rows:
            for grp in (bd.good_vs_bad, bd.good_vs_maybe, bd.maybe_vs_bad, bd.overall):
                if 0 < grp.pairs < 20:
                    has_small_group = True
            lines.append(
                f"| {baseline_eval.name} | `{var_name}` | `{score_type}` | excluding failed jobs | "
                f"{_fmt_group(bd.good_vs_bad)} | {_fmt_group(bd.good_vs_maybe)} | "
                f"{_fmt_group(bd.maybe_vs_bad)} | {_fmt_group(bd.overall)} |"
            )

    lines.append("")
    if has_small_group:
        lines.append("> **Note:** When a group has fewer than 20 pairs, differences smaller than one pair are noise.")
        lines.append("")
    if baseline_eval is not None:
        lines.append(
            "> **Baseline Note:** Synthetic postings state skills clearly, so this baseline may look better here than on real postings."
        )
        lines.append("")
    _close_details(lines)

    # 4b. Embedding Ranker Evaluation (always included when computed)
    if ranker_eval is not None:
        _open_details(lines, f"Embedding Ranker Evaluation (`{escape_markdown(ranker_eval.model_name)}`)")
        lines.append(f"- **Embedding Model**: `{escape_markdown(ranker_eval.model_name)}`")
        lines.append(f"- **Cases Ranked**: {len(ranker_eval.entries)}")
        lines.append(f"- **Pairwise Ranking Accuracy**: {_fmt_float(ranker_eval.pairwise_accuracy)}")
        lines.append("")
        lines.append("### Summary by Expected Label")
        lines.append("")
        lines.append("| Expected Label | Count | Mean Rank (1 = top) | Mean Cosine Score | Rank Positions |")
        lines.append("|---|---:|---:|---:|---|")
        for lbl in ("good", "maybe", "bad"):
            ranks = ranker_eval.ranks_by_label.get(lbl, [])
            avg_r = _fmt_float(ranker_eval.avg_rank_by_label.get(lbl), digits=2)
            avg_s = _fmt_float(ranker_eval.avg_score_by_label.get(lbl), digits=4)
            pos_str = ", ".join(str(r) for r in ranks) if ranks else "N/A"
            lines.append(f"| `{lbl}` | {len(ranks)} | {avg_r} | {avg_s} | {pos_str} |")
        lines.append("")
        lines.append("### Full Ranking Order")
        lines.append("")
        lines.append("| Rank | ID | Title | Expected Label | Embedding Score |")
        lines.append("|---:|---|---|---|---:|")
        for entry in ranker_eval.entries:
            lines.append(
                f"| {entry.rank} | `{entry.job_id}` | {_cell_md(entry.title)} | "
                f"`{entry.expected_label}` | {entry.embedding_score:.4f} |"
            )
        _close_details(lines)

    if evaluations:
        # 4c. Threshold Checks
        _open_details(lines, "Threshold Checks")
        lines.append("| Model | Check | Actual | Threshold | Status |")
        lines.append("|---|---|---|---|---|")
        for ev in evaluations:
            for chk in ev.threshold_checks:
                lines.append(
                    f"| {escape_markdown(ev.model)} | {escape_markdown(chk.name)} | "
                    f"{escape_markdown(chk.actual_display)} | {escape_markdown(chk.limit_display)} | "
                    f"**{chk.status}** |"
                )
        _close_details(lines)

        # 4d. Robustness (when messy variants ran)
        if variants in ("messy", "both"):
            _open_details(lines, "Robustness (Clean -> Messy)")
            lines.append(
                "| Model | Paired Cases | Mean Abs Score Change | Order Flip Share | "
                "Pairwise Accuracy Drop | Avg `good` / `maybe` / `bad` (Messy `model_score`) |"
            )
            lines.append("|---|---:|---:|---:|---:|---|")
            for ev in evaluations:
                rb = ev.robustness
                mg = _fmt_float(ev.avg_by_label_messy.get("good"), digits=1)
                mm = _fmt_float(ev.avg_by_label_messy.get("maybe"), digits=1)
                mb = _fmt_float(ev.avg_by_label_messy.get("bad"), digits=1)
                if (
                    rb.accuracy_drop is not None
                    and ev.robustness_accuracy_drop_with_misses is not None
                    and abs(rb.accuracy_drop - ev.robustness_accuracy_drop_with_misses) > 1e-12
                ):
                    drop_str = f"{rb.accuracy_drop:+.3f} (misses: {ev.robustness_accuracy_drop_with_misses:+.3f})"
                else:
                    drop_str = f"{rb.accuracy_drop:+.3f}" if rb.accuracy_drop is not None else "N/A"
                lines.append(
                    f"| {escape_markdown(ev.model)} | {rb.paired_count} | "
                    f"{_fmt_float(rb.mean_abs_delta, digits=2)} | {_fmt_pct(rb.order_flip_rate)} | "
                    f"{drop_str} | {mg} / {mm} / {mb} |"
                )
            _close_details(lines)

        # 4e. Trap Cases & Buried Requirements
        _open_details(lines, "Trap Cases")
        has_traps = any(ev.trap_results for ev in evaluations)
        if not has_traps:
            lines.append("*No trap cases in the selected split.*")
        else:
            lines.append(
                "| Model | Job ID | Title | Trait | Variant | Expected | `model_score` | Without Deal-Breaker Cap | `final_score` | Verified DB | Flag legit | Leaked Forbidden Skills | Status |"
            )
            lines.append("|---|---|---|---|---|---|---:|---:|---:|:---:|:---:|---|---|")
            for ev in evaluations:
                for tr in ev.trap_results:
                    leaked_str = ", ".join(escape_markdown(s) for s in tr.leaked_skills) if tr.leaked_skills else "None"
                    status = "PASS" if tr.passed else "FAIL"
                    unc_str = str(tr.uncapped_score) if tr.uncapped_score is not None else str(tr.score)
                    f_str = str(tr.final_score) if tr.final_score is not None else "N/A"
                    vdb_str = "Yes" if tr.deal_breaker_verified else "No"
                    legit_str = getattr(tr, "flag_legit", "n/a")
                    lines.append(
                        f"| {escape_markdown(ev.model)} | `{tr.job_id}` | {_cell_md(tr.title)} | "
                        f"`{tr.trait}` | `{tr.variant}` | `{tr.expected_label}` | {tr.score} | {unc_str} | {f_str} | "
                        f"{vdb_str} | {legit_str} | {leaked_str} | **{status}** |"
                    )
        has_buried = any(ev.buried_diagnostics for ev in evaluations)
        if has_buried:
            lines.append("")
            lines.append("### Buried Requirements (Truncation-Limited)")
            lines.append("")
            lines.append(
                "> **Note:** These `:buried` cases intentionally place boilerplate beyond `max_job_chars` "
                "before requirements begin. They are truncation-limited diagnostics and do not penalize clean/messy accuracy."
            )
            lines.append("")
            lines.append("| Model | Job ID | Title | Expected | Score | Note |")
            lines.append("|---|---|---|---|---:|---|")
            for ev in evaluations:
                for bd in ev.buried_diagnostics:
                    score_str = str(bd.score) if bd.score is not None else "FAILED"
                    lines.append(
                        f"| {escape_markdown(ev.model)} | `{bd.job_id}` | {_cell_md(bd.title)} | "
                        f"`{bd.expected_label}` | {score_str} | Truncation-limited diagnostic |"
                    )
        _close_details(lines)

        # 4e2. Deal-breaker flag audit
        _open_details(lines, "Deal-breaker flag audit")
        all_audit = [
            a
            for ev in evaluations
            for a in (getattr(ev, "deal_breaker_audit", []) or [])
        ]
        if not all_audit:
            lines.append("*No deal-breaker flags were raised across evaluated models.*")
        else:
            lines.append(
                "| Model | Job ID | Expected | Quote | `verbatim` | `negation` | `profile_overlap` | Matched Profile Entry | Verified |"
            )
            lines.append("|---|---|---|---|---|---|---|---|---|")
            for a in all_audit:
                q_str = _cell_md(a.quote) if a.quote else "*(empty)*"
                v_str = "PASS" if a.verbatim_passed else "FAIL"
                n_str = "PASS" if a.negation_passed else "FAIL"
                p_str = "PASS" if a.profile_overlap_passed else "FAIL"
                m_str = _cell_md(a.matched_profile_entry) if a.matched_profile_entry else "None"
                ver_str = "Yes" if a.verified else "No"
                lines.append(
                    f"| {escape_markdown(a.model)} | `{a.job_id}` | `{a.expected_label}` | {q_str} | "
                    f"{v_str} | {n_str} | {p_str} | {m_str} | {ver_str} |"
                )
        _close_details(lines)

        # 4f. Failure List
        _open_details(lines, "Failure List")
        any_failures = any(ev.failures for ev in evaluations)
        if not any_failures:
            lines.append("*No failures recorded across evaluated models.*")
        else:
            for ev in evaluations:
                if not ev.failures:
                    continue
                lines.append(f"### {escape_markdown(ev.model)}")
                lines.append("")
                if ev.failure_reason_counts:
                    rc_str = ", ".join(
                        f"`{r}`: {c}" for r, c in sorted(ev.failure_reason_counts.items())
                    )
                    lines.append(f"- **Failure Reasons**: {rc_str}")
                    lines.append("")
                lines.append("| ID | Title | Expected Label | Score | Issue | Model Reason |")
                lines.append("|---|---|---|---:|---|---|")
                for fail in ev.failures:
                    score_str = str(fail.score) if fail.score is not None else "FAILED"
                    lines.append(
                        f"| `{fail.job_id}` | {_cell_md(fail.title)} | `{fail.expected_label}` | "
                        f"{score_str} | {_cell_md(fail.failure_note)} | {_cell_md(fail.reason)} |"
                    )
                lines.append("")
        _close_details(lines)

        # 4g. Deal-Breaker Quote Diagnostics & Few-Shot Overlaps (always included)
        _open_details(lines, "Deal-Breaker Quote Diagnostics & Few-Shot Overlaps")
        eff_overlaps: List[FewShotJobOverlap] = (
            list(few_shot_overlaps)
            if few_shot_overlaps is not None
            else [ov for ev in evaluations for ov in (ev.few_shot_overlaps or [])]
        )
        lines.append("### Few-Shot Examples Sharing >=6 Consecutive Words With Benchmark Jobs")
        lines.append("")
        if not eff_overlaps:
            lines.append("*No few-shot example shares 6 or more consecutive words with any benchmark job.*")
        else:
            lines.append("| Few-Shot Example | Benchmark Job ID | Consecutive Words | Shared Phrase |")
            lines.append("|---|---|---:|---|")
            for ov in eff_overlaps:
                lines.append(
                    f"| {escape_markdown(ov.example_label)} | `{ov.job_id}` | "
                    f"{ov.shared_word_count} | {escape_markdown(ov.shared_phrase)} |"
                )
        lines.append("")
        lines.append("### Deal-Breaker Quote Diagnostics")
        lines.append("")
        all_qd: List[QuoteDebugEntry] = [
            qd for ev in evaluations for qd in (ev.quote_diagnostics or [])
        ]
        if not all_qd:
            lines.append("*No unverified deal-breaker flags occurred in this run.*")
        else:
            for qd in all_qd:
                lines.append(f"#### `{qd.job_id}` ({escape_markdown(qd.model)})")
                lines.append("")
                lines.append(f"- **Model Quote**: {escape_markdown(qd.raw_quote) if qd.raw_quote else '*(empty)*'}")
                lines.append(
                    f"- **Normalized Quote**: `{qd.normalized_quote}`"
                    if qd.normalized_quote
                    else "- **Normalized Quote**: *(empty)*"
                )
                lines.append(
                    f"- **Closest Text Span** (similarity: `{qd.span_similarity:.3f}`): "
                    f"{escape_markdown(qd.closest_span) if qd.closest_span else '*(none)*'}"
                )
                loose_str = "Yes" if qd.loose_would_match else "No"
                lines.append(
                    f"- **Looser Normalization Match**: {loose_str} — **{qd.verdict}**"
                )
                if qd.matched_deal_breaker:
                    lines.append(
                        f"- **Closest Profile Deal-Breaker** (similarity: `{qd.deal_breaker_similarity:.3f}`): "
                        f"{escape_markdown(qd.matched_deal_breaker)}"
                    )
                else:
                    lines.append("- **Closest Profile Deal-Breaker**: *(none configured)*")

                if qd.quote_source_kind == "another benchmark job":
                    src_desc = (
                        f"another benchmark job (`{qd.quote_source_detail}`; "
                        f"{qd.quote_source_words} contiguous words, match ratio `{qd.quote_source_ratio:.3f}`)"
                    )
                elif qd.quote_source_kind == "few-shot example":
                    src_desc = (
                        f"few-shot example ({escape_markdown(qd.quote_source_detail)}; "
                        f"{qd.quote_source_words} contiguous words, match ratio `{qd.quote_source_ratio:.3f}`)"
                    )
                elif qd.quote_source_kind == "profile entry":
                    src_desc = (
                        f"profile entry (`{escape_markdown(qd.quote_source_detail)}`; "
                        f"{qd.quote_source_words} contiguous words, match ratio `{qd.quote_source_ratio:.3f}`)"
                    )
                else:
                    src_desc = "nothing"
                lines.append(f"- **Quote Source Match**: {src_desc}")
                lines.append("")
        _close_details(lines)

        # 4h. Timing Detail (Latency, Time Split Breakdown & Per-Job Timings)
        _open_details(lines, "Timing Detail (Token, Latency Split & Per-Job Timings)")
        lines.append("### Token, Latency & Safety Diagnostics")
        lines.append("")

        def _fmt_safety(hits: int, counts: Dict[str, int]) -> str:
            if hits > 0 and counts:
                parts = ", ".join(f"`{k}`: {v}" for k, v in sorted(counts.items()))
                return f"{hits} ({parts})"
            return str(hits)

        any_warmup_ran = any(ev.stats.warmup_seconds is not None for ev in evaluations)
        if any_warmup_ran:
            lines.append(
                "| Model | Avg Prompt Tokens | Avg Gen Tokens | Prompt Processing Split | Generation Split | "
                "Warm-Up Prompt Tok | Warm-Up Prompt s | Warm-Up Load s | Cold Rate (tok/s) | "
                "Avg Fresh Tok | Avg Effective Tok | Verified DB | Unverified DB | Safety Limit Reached |"
            )
            lines.append("|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        else:
            lines.append(
                "| Model | Avg Prompt Tokens | Avg Gen Tokens | Prompt Processing Split | Generation Split | "
                "Cold prompt s (first job) | Warm prompt s (later jobs, avg) | "
                "First Job Prompt Tokens | Later Jobs Avg Prompt Tokens | Verified DB | Unverified DB | Safety Limit Reached |"
            )
            lines.append("|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|")

        for ev in evaluations:
            ms = ev.stats
            avg_pt = _fmt_float(ms.avg_prompt_tokens, digits=1, na="cached")
            avg_gt = _fmt_float(ms.avg_gen_tokens, digits=1, na="cached")
            p_eval_s = ms.avg_prompt_eval_seconds
            g_eval_s = ms.avg_gen_eval_seconds
            if p_eval_s is not None and g_eval_s is not None and (p_eval_s + g_eval_s) > 0:
                total_eval_s = p_eval_s + g_eval_s
                p_split = f"{p_eval_s:.2f}s ({(p_eval_s / total_eval_s) * 100:.1f}%)"
                g_split = f"{g_eval_s:.2f}s ({(g_eval_s / total_eval_s) * 100:.1f}%)"
            else:
                p_split = "N/A"
                g_split = "N/A"

            safety_cell = _fmt_safety(ev.safety_limit_hits, dict(getattr(ev, "safety_limit_field_counts", {}) or {}))
            if any_warmup_ran:
                w_pt = str(ms.warmup_prompt_tokens) if ms.warmup_prompt_tokens is not None else "N/A"
                w_ps = _fmt_float(ms.warmup_prompt_eval_seconds, digits=3)
                w_ls = _fmt_float(ms.warmup_load_seconds, digits=3)
                c_rate = _fmt_float(ms.warmup_cold_prompt_tok_s, digits=1)
                reuse_sum = ms.prefix_reuse_summary()
                avg_fr = _fmt_float(reuse_sum.get("avg_fresh_tokens") if reuse_sum else None, digits=1)
                avg_ef = _fmt_float(reuse_sum.get("avg_effective_tokens_processed") if reuse_sum else None, digits=1)
                lines.append(
                    f"| {escape_markdown(ev.model)} | {avg_pt} | {avg_gt} | {p_split} | {g_split} | "
                    f"{w_pt} | {w_ps} | {w_ls} | {c_rate} | {avg_fr} | {avg_ef} | "
                    f"{ev.verified_deal_breakers} | {ev.unverified_deal_breakers} | {safety_cell} |"
                )
            else:
                cold_ps = _fmt_float(
                    ms.first_job_prompt_eval_seconds,
                    digits=3,
                    na="cached" if ms.cached_hits > 0 and ms.uncached_calls == 0 else "N/A",
                )
                warm_ps = _fmt_float(ms.later_jobs_avg_prompt_eval_seconds, digits=3, na="N/A")
                first_pt = _fmt_float(ms.first_job_prompt_tokens, digits=1, na="cached")
                later_pt = _fmt_float(ms.later_jobs_avg_prompt_tokens, digits=1, na="N/A")
                lines.append(
                    f"| {escape_markdown(ev.model)} | {avg_pt} | {avg_gt} | {p_split} | {g_split} | "
                    f"{cold_ps} | {warm_ps} | {first_pt} | {later_pt} | "
                    f"{ev.verified_deal_breakers} | {ev.unverified_deal_breakers} | {safety_cell} |"
                )
        lines.append("")
        if any_warmup_ran:
            lines.append(
                "> **Note:** First-job vs. later-job cold/warm comparison is omitted because the pre-run "
                "warm-up already loaded the model and ingested the shared prompt prefix before job 1."
            )
            lines.append("")
        for ev in evaluations:
            safety_bullet = _fmt_safety(ev.safety_limit_hits, dict(getattr(ev, "safety_limit_field_counts", {}) or {}))
            lines.append(
                f"- **{escape_markdown(ev.model)}**: verified deal-breaker flags: {ev.verified_deal_breakers}, "
                f"unverified deal-breaker flags: {ev.unverified_deal_breakers}, "
                f"safety limit reached: {safety_bullet}"
            )
        lines.append("")

        has_time_split = any(
            (ev.stats.avg_prompt_eval_seconds is not None)
            or (ev.stats.avg_gen_eval_seconds is not None)
            or (ev.stats.avg_load_seconds is not None)
            or bool(ev.stats.job_timings)
            for ev in evaluations
        )
        if has_time_split:
            lines.append("### Time Split Breakdown")
            lines.append("")
            lines.append(
                "| Model | Prompt Processing (s) | Generation (s) | Load Duration (s) | Other Overhead (s) | Avg Time/Job (s) |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|")
            for ev in evaluations:
                tbd = ev.stats.timing_breakdown()
                uncached_n = ev.stats.uncached_job_count
                p_s = float(tbd["prompt_eval_per_job_s"] or 0.0)
                g_s = float(tbd["gen_eval_per_job_s"] or 0.0)
                l_s = float(tbd["load_per_job_s"] or 0.0)
                o_s = float(tbd["unaccounted_per_job_s"] or 0.0)
                avg_unc = tbd.get("uncached_avg_time_per_job_s")
                avg_tot_cell = f"{float(avg_unc):.3f}" if (uncached_n > 0 and avg_unc is not None) else "N/A (cached)"
                lines.append(
                    f"| {escape_markdown(ev.model)} | {p_s:.3f} | {g_s:.3f} | {l_s:.3f} | {o_s:.3f} | {avg_tot_cell} |"
                )
            lines.append("")
            for ev in evaluations:
                ms = ev.stats
                uncached_n = ms.uncached_job_count
                cached_n = ms.cached_job_count
                avg_unc_val = ms.avg_uncached_time_per_job_s
                avg_unc_str = f"{avg_unc_val:.3f}s" if (uncached_n > 0 and avg_unc_val is not None) else "N/A (cached)"
                warmup_str = f"{ms.warmup_seconds:.3f}s" if ms.warmup_seconds is not None else "N/A"
                lines.append(
                    f"- **Avg Time/Job ({escape_markdown(ev.model)})**: `{avg_unc_str}` "
                    f"(averages uncached jobs only: {uncached_n} uncached, {cached_n} from cache); "
                    f"**one-time warm-up**: `{warmup_str}` (excluded from per-job averages)."
                )
            lines.append("")

            lines.append("### Detailed Timing Breakdown")
            lines.append("")
            lines.append(
                "> **Note:** `Avg Time/Job (s)` averages only uncached jobs (`Prompt Processing` + `Generation` + `Load Duration` + `Unaccounted Wall Time`), "
                "and `Unaccounted Wall Time` = `Preload/Unload` + `Retries` + `Failed Calls` + `Other` (within rounding). "
                "`One-Time Warm-Up (s)` records the pre-run static-prefix warm-up duration (excluded from per-job averages); "
                "`One-Time Load / Swap (s)` captures the first uncached call's load duration plus explicit preload/unload requests; "
                "`Steady-State Avg (s/job)` averages wall seconds of steady-state uncached jobs (excluding warm-up and cached jobs; also excluding the first uncached job when no separate warm-up ran)."
            )
            lines.append("")
            lines.append(
                "| Model | One-Time Warm-Up (s) | One-Time Load / Swap (s) | Steady-State Avg (s/job) | Avg Time/Job (s) | "
                "Unaccounted Wall (s/job) | Preload/Unload (s/job) | Retries (s/job) | Failed Calls (s/job) | Other (s/job) |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for ev in evaluations:
                tbd = ev.stats.timing_breakdown()
                uncached_n = ev.stats.uncached_job_count
                cached_n = ev.stats.cached_job_count
                warmup_col = _fmt_float(tbd.get("warmup_seconds"), digits=3)
                load_swap = _fmt_float(tbd["one_time_load_swap_s"], digits=3)
                steady = _fmt_float(tbd["steady_state_avg_s"], digits=3, na="N/A (cached)")
                avg_unc = tbd.get("uncached_avg_time_per_job_s")
                avg_tot_str = (
                    f"{float(avg_unc):.3f} ({uncached_n} uncached, {cached_n} from cache)"
                    if (uncached_n > 0 and avg_unc is not None)
                    else f"N/A (0 uncached, {cached_n} from cache)"
                )
                unacc = float(tbd["unaccounted_per_job_s"] or 0.0)
                swap_pj = float(tbd["preload_unload_per_job_s"] or 0.0)
                ret_pj = float(tbd["retries_per_job_s"] or 0.0)
                fail_pj = float(tbd["failed_call_per_job_s"] or 0.0)
                oth_pj = float(tbd["other_per_job_s"] or 0.0)
                lines.append(
                    f"| {escape_markdown(ev.model)} | {warmup_col} | {load_swap} | {steady} | {avg_tot_str} | "
                    f"{unacc:.3f} | {swap_pj:.3f} | {ret_pj:.3f} | {fail_pj:.3f} | {oth_pj:.3f} |"
                )
            lines.append("")
            added_est = False
            for ev in evaluations:
                ms = ev.stats
                if ms.warmup_seconds is not None:
                    w_est = ms.estimated_warmup_variant_times((5, 10, 30))
                    if w_est is not None:
                        variants_map = w_est["variants"]
                        for var_label, var_key in (("clean-like", "clean"), ("messy-like", "messy")):
                            vdata = variants_map.get(var_key)
                            if vdata is None:
                                continue
                            cnts = vdata["counts"]
                            parts = [f"**{n} jobs**: `{cnts[n]:.1f}s`" for n in (5, 10, 30)]
                            lines.append(
                                f"- **Estimated time for N jobs ({escape_markdown(ev.model)}, {var_label}; "
                                f"avg `{vdata['avg_fresh_tokens']:.0f}` fresh tokens, `{vdata['per_job_s']:.2f}s/job` "
                                f"+ warm-up `{w_est['warmup_seconds']:.1f}s`)**: " + " | ".join(parts)
                            )
                            added_est = True
                        g_rate = w_est.get("gen_rate_tok_s")
                        g_str = f"{g_rate:.1f} tok/s" if g_rate is not None else "measured gen duration"
                        no_reuse_extra = (
                            f" (without prefix reuse: `{w_est['fresh_1000_no_reuse_per_job_s']:.2f}s` / "
                            f"`{w_est['fresh_1500_no_reuse_per_job_s']:.2f}s`)"
                            if w_est.get("prefix_reused") is False
                            else ""
                        )
                        lines.append(
                            f"- **Estimated seconds per job for a posting with 1000 and 1500 fresh tokens "
                            f"({escape_markdown(ev.model)})**: `1000` fresh tokens = `{w_est['fresh_1000_per_job_s']:.2f}s`, "
                            f"`1500` fresh tokens = `{w_est['fresh_1500_per_job_s']:.2f}s` "
                            f"(using cold rate `{w_est['cold_rate_tok_s']:.1f} tok/s` and gen rate `{g_str}`{no_reuse_extra})."
                        )
                        added_est = True
                        continue
                est = ms.estimated_times_for_jobs((5, 10, 30))
                if est is None:
                    continue
                parts = [
                    f"**{n} jobs**: `{est[n]['total_s']:.1f}s` "
                    f"(load `{est[n]['load_s']:.1f}s` + cold first job `{est[n]['cold_first_job_s']:.1f}s` "
                    f"+ {n - 1} warm jobs `{est[n]['warm_jobs_total_s']:.1f}s`)"
                    for n in (5, 10, 30)
                ]
                lines.append(
                    f"- **Estimated time for N jobs ({escape_markdown(ev.model)})**: " + " | ".join(parts)
                )
                added_est = True
            if added_est:
                lines.append("")

        has_job_timings = any(ev.stats.job_timings for ev in evaluations)
        if has_job_timings:
            prefix_rows_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
            for ev in evaluations:
                for pr in ev.stats.per_job_prefix_metrics():
                    prefix_rows_by_key[(ev.model, str(pr["job_id"]))] = pr
            show_prefix_cols = bool(prefix_rows_by_key)

            lines.append("### Per-Job Timing Detail")
            lines.append("")
            if show_prefix_cols:
                lines.append(
                    "| Model | Job ID | Cached | Shared Prefix Tok | Fresh Tokens | Effective Tok | "
                    "Load (s) | Prompt Processing (s) | Generation (s) | Wall Time (s) | Status |"
                )
                lines.append("|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|---|")
            else:
                lines.append(
                    "| Model | Job ID | Cached | Load (s) | Prompt Processing (s) | Generation (s) | Wall Time (s) | Status |"
                )
                lines.append("|---|---|:---:|---:|---:|---:|---:|---|")
            for ev in evaluations:
                for jt in ev.stats.job_timings:
                    cached_str = "Yes" if jt.cached else "No"
                    status_str = f"FAILED ({jt.failure_reason})" if jt.failed else "OK"
                    if show_prefix_cols:
                        pr = prefix_rows_by_key.get((ev.model, jt.job_id))
                        sh_tok = str(pr["shared_prefix_tokens"]) if pr else "—"
                        fr_tok = str(pr["fresh_tokens"]) if pr else "—"
                        eff_tok = (
                            f"{pr['effective_tokens_processed']:.1f}"
                            if pr and pr.get("effective_tokens_processed") is not None
                            else "—"
                        )
                        lines.append(
                            f"| {escape_markdown(ev.model)} | `{jt.job_id}` | {cached_str} | "
                            f"{sh_tok} | {fr_tok} | {eff_tok} | "
                            f"{jt.load_seconds:.3f} | {jt.prompt_eval_seconds:.3f} | {jt.gen_eval_seconds:.3f} | "
                            f"{jt.wall_seconds:.3f} | {escape_markdown(status_str)} |"
                        )
                    else:
                        lines.append(
                            f"| {escape_markdown(ev.model)} | `{jt.job_id}` | {cached_str} | "
                            f"{jt.load_seconds:.3f} | {jt.prompt_eval_seconds:.3f} | {jt.gen_eval_seconds:.3f} | "
                            f"{jt.wall_seconds:.3f} | {escape_markdown(status_str)} |"
                        )
        _close_details(lines)

        # 4i. Estimated Output Tokens per Field
        breakdowns: List[tuple[ModelBenchmarkEvaluation, Optional[FieldTokenBreakdown]]] = []
        for ev in evaluations:
            bd_tok = ev.field_token_breakdown
            if bd_tok is None and ev.stats.raw_outputs:
                bd_tok = estimate_field_token_breakdown(
                    ev.stats.raw_outputs.values(),
                    avg_api_gen_tokens=ev.stats.avg_gen_tokens,
                )
            breakdowns.append((ev, bd_tok))

        valid_bds = [b for _, b in breakdowns if b is not None]
        _open_details(lines, "Estimated Output Tokens per Field")
        if not valid_bds:
            lines.append("*No raw JSON outputs captured (cached run or failed calls).*")
        else:
            include_evidence = any(b.has_evidence for b in valid_bds)
            lines.append(
                "> **Note (Estimate):** Field token counts are estimated from character lengths in parsed JSON "
                "(~4 chars/token). `other (JSON structure)` covers keys, braces, quotes, commas, and whitespace "
                "so the field estimates sum to Total Est. Output Tokens."
            )
            lines.append("")
            ev_hdr = " `evidence` |" if include_evidence else ""
            ev_sep = "---:|" if include_evidence else ""
            lines.append(
                f"| Model | `deal_breaker_quote` |{ev_hdr} ratings | `matched_skills` | "
                "`missing_skills` | `reason` | other (JSON structure) | Total Est. Output Tokens | API Gen Tokens |"
            )
            lines.append(f"|---|---:|{ev_sep}---:|---:|---:|---:|---:|---:|---:|")
            for ev, b in breakdowns:
                if b is None:
                    continue
                ev_cell = f" {_fmt_float(b.evidence, digits=2)} |" if include_evidence else ""
                api_gt = _fmt_float(b.avg_api_gen_tokens, digits=1, na="N/A")
                lines.append(
                    f"| {escape_markdown(ev.model)} | {b.deal_breaker_quote:.2f} |{ev_cell} "
                    f"{b.ratings:.2f} | {b.matched_skills:.2f} | {b.missing_skills:.2f} | "
                    f"{b.reason:.2f} | {b.other_json_structure:.2f} | {b.total_estimated_tokens:.2f} | {api_gt} |"
                )
        _close_details(lines)

        # 4j. Prompt Prefix-Reuse Check
        _open_details(lines, "Prompt Prefix-Reuse Check")
        lines.append(
            "> **Note:** The server reports the full prompt token count even when text is reused, "
            "so prefix reuse is judged against warm-up cold-rate throughput when a warm-up ran "
            "(or first-vs-later prompt-processing seconds otherwise)."
        )
        lines.append("")
        for ev in evaluations:
            ms = ev.stats
            sec_str = " -> ".join(ms.prompt_sections_order) if ms.prompt_sections_order else "unknown"
            if ms.consecutive_shared_prefix_chars:
                avg_sh = sum(ms.consecutive_shared_prefix_chars) / len(ms.consecutive_shared_prefix_chars)
                min_sh = min(ms.consecutive_shared_prefix_chars)
                max_sh = max(ms.consecutive_shared_prefix_chars)
                shared_desc = (
                    f"min={min_sh} chars, max={max_sh} chars, avg={avg_sh:.1f} chars"
                    + (
                        f", common across all prompts={ms.common_prefix_all_chars} chars"
                        if ms.common_prefix_all_chars is not None
                        else ""
                    )
                )
                identical_desc = "Yes" if (ms.common_prefix_all_chars or 0) > 0 else "No"
            else:
                shared_desc = "unavailable (< 2 uncached prompts captured)"
                identical_desc = "N/A"

            if ms.warmup_seconds is not None:
                reuse_sum = ms.prefix_reuse_summary()
                if reuse_sum and reuse_sum.get("avg_effective_tokens_processed") is not None:
                    avg_fr = float(reuse_sum["avg_fresh_tokens"])
                    avg_tot = float(reuse_sum["avg_total_prompt_tokens"])
                    avg_ef = float(reuse_sum["avg_effective_tokens_processed"])
                    c_rate = float(reuse_sum["cold_rate_tok_s"])
                    sh_tok = int(reuse_sum["shared_prefix_tokens"])
                    if reuse_sum.get("prefix_reused") is True:
                        dur_desc = (
                            f"prefix reuse active (shared prefix={sh_tok} tok, cold rate={c_rate:.1f} tok/s; "
                            f"effective tokens processed={avg_ef:.1f} is much closer to fresh tokens={avg_fr:.1f} "
                            f"than total prompt tokens={avg_tot:.1f})"
                        )
                    else:
                        dur_desc = (
                            f"prefix reuse NOT effective (shared prefix={sh_tok} tok, cold rate={c_rate:.1f} tok/s; "
                            f"effective tokens processed={avg_ef:.1f} vs fresh tokens={avg_fr:.1f} "
                            f"and total prompt tokens={avg_tot:.1f})"
                        )
                else:
                    dur_desc = (
                        f"warm-up ran ({ms.warmup_seconds:.2f}s), so first-vs-later cold/warm comparison was omitted; "
                        "warm-up token-rate telemetry unavailable"
                    )
            else:
                first_pe = ms.first_job_prompt_eval_seconds
                later_pe = ms.later_jobs_avg_prompt_eval_seconds
                if first_pe is not None and later_pe is not None and first_pe > 0:
                    if later_pe <= first_pe * 0.65:
                        pct_drop = ((first_pe - later_pe) / first_pe) * 100.0
                        dur_desc = (
                            f"prompt prefix likely reused by prompt-processing seconds "
                            f"(first={first_pe:.3f}s vs later avg={later_pe:.3f}s, {pct_drop:.0f}% faster)"
                        )
                    else:
                        dur_desc = (
                            f"similar prompt-processing seconds across jobs "
                            f"(first={first_pe:.3f}s vs later avg={later_pe:.3f}s; shared start was not measurably faster)"
                        )
                else:
                    dur_desc = "prompt-processing seconds unavailable (< 2 uncached timing samples)"

            lines.append(
                f"- **{escape_markdown(ev.model)}** ({dur_desc}): "
                f"prompt section order = `{sec_str}`; "
                f"shared leading text between consecutive prompts = {shared_desc}; "
                f"identical leading prefix detected = **{identical_desc}**."
            )
        lines.append("")
        lines.append("**Request options that can differ between calls and what each can cause:**")
        lines.append("")
        for opt_name, opt_effect in PREFIX_CACHE_OPTION_DIFFERENCES:
            lines.append(f"- **`{opt_name}`**: {opt_effect}")
        _close_details(lines)

        # 4k. Experiment: explanations-off (only when requested)
        expl_results: List[ExplanationsTestResult] = [
            ev.explanations_test for ev in evaluations if ev.explanations_test is not None
        ]
        if experiment == "explanations-off" or expl_results or explanations_skip_reason:
            _open_details(lines, "Experiment: `explanations-off`")
            lines.append(f"- **Schema Field Order**: `{', '.join(eff_schema_order)}`")
            if explanations_skip_reason or any(not r.executed for r in expl_results):
                reason_txt = explanations_skip_reason or next(
                    (r.skip_reason for r in expl_results if r.skip_reason),
                    "Ratings and deal-breaker fields do not all precede `evidence` and `reason`.",
                )
                lines.append(f"- **Status**: **SKIPPED** — {escape_markdown(reason_txt)}")
            elif expl_results:
                lines.append("")
                lines.append(
                    "| Model | Jobs Matched | Identical Outcomes? | Normal Avg Gen Tokens | "
                    "No-Explanations Avg Gen Tokens | Normal Avg s/job | No-Explanations Avg s/job | Mismatched Job IDs |"
                )
                lines.append("|---|---:|:---:|---:|---:|---:|---:|---|")
                for er in expl_results:
                    id_str = "Yes" if er.all_identical else "No"
                    mm_str = ", ".join(f"`{jid}`" for jid in er.mismatched_job_ids) if er.mismatched_job_ids else "None"
                    lines.append(
                        f"| {escape_markdown(er.model)} | {er.matched_jobs}/{er.total_jobs} | **{id_str}** | "
                        f"{_fmt_float(er.normal_avg_gen_tokens, digits=1, na='cached')} | "
                        f"{_fmt_float(er.no_expl_avg_gen_tokens, digits=1, na='cached')} | "
                        f"{_fmt_float(er.normal_avg_seconds, digits=3)} | "
                        f"{_fmt_float(er.no_expl_avg_seconds, digits=3)} | {mm_str} |"
                    )
            _close_details(lines)

    # 5. Footer
    lines.append("---")
    lines.append("")
    lines.append(
        "*See [how to read this report](docs/BENCHMARK.md) for metric definitions, warning rules, and JSON sidecar schema.*"
    )
    lines.append("")

    report_file.write_text("\n".join(lines), encoding="utf-8")

    payload = build_benchmark_json_payload(
        evaluations,
        now=now,
        split=split,
        variants=variants,
        variants_reason=variants_reason,
        prompt_version=prompt_version,
        job_count=job_count,
        seed=seed,
        schema_field_order=eff_schema_order,
        warnings=warnings,
        final_warning=final_warning,
        baseline_eval=baseline_eval,
        ranker_eval=ranker_eval,
        experiment=experiment,
        explanations_skip_reason=explanations_skip_reason,
        few_shot_overlaps=few_shot_overlaps,
    )
    json_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return report_file
