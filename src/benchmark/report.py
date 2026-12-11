"""Markdown report generators for `jobmatcher benchmark`."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from src.benchmark.diagnostics import (
    PREFIX_CACHE_OPTION_DIFFERENCES,
    BaselineBenchmarkEvaluation,
    ExplanationsTestResult,
    FewShotJobOverlap,
    FieldTokenBreakdown,
    QuoteDebugEntry,
    estimate_field_token_breakdown,
)
from src.benchmark.metrics import (
    ModelBenchmarkEvaluation,
    PairwiseGroupStats,
    RankerBenchmarkEvaluation,
)
from src.llm.prompts.scoring_v2 import build_scoring_schema, get_scoring_schema_field_order
from src.report.generator import escape_markdown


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


def generate_benchmark_report(
    evaluations: List[ModelBenchmarkEvaluation],
    *,
    split: str,
    variants: str,
    prompt_version: str,
    job_count: int,
    seed: int,
    schema_field_order: Optional[List[str]] = None,
    final_warning: Optional[str] = None,
    baseline_eval: Optional[BaselineBenchmarkEvaluation] = None,
    debug_quotes: bool = False,
    timing_detail: bool = False,
    explanations_test: bool = False,
    explanations_skip_reason: Optional[str] = None,
    few_shot_overlaps: Optional[List[FewShotJobOverlap]] = None,
    output_dir: str | Path = "output",
    timestamp: Optional[datetime] = None,
) -> Path:
    """
    Write benchmark scorecard to `output/benchmark-<timestamp>.md`.
    Never includes real user profile or real job data; synthetic `--debug-quotes`
    snippets appear only when explicitly enabled in benchmark mode.
    """
    now = timestamp or datetime.now(timezone.utc)
    ts_str = now.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_file = out_dir / f"benchmark-{ts_str}.md"

    eff_schema_order = (
        list(schema_field_order)
        if schema_field_order
        else get_scoring_schema_field_order(build_scoring_schema())
    )

    evaluated_labels = [escape_markdown(ev.model) for ev in evaluations]
    if baseline_eval is not None and not evaluated_labels:
        models_line = baseline_eval.name
    elif evaluated_labels:
        models_line = ", ".join(evaluated_labels)
    else:
        models_line = "None"

    lines: List[str] = [
        "# Synthetic Model Benchmark Report",
        "",
        f"- **Run Date**: {now.strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Split**: `{split}`",
        f"- **Variants**: `{variants}` (seed: `{seed}`)",
        f"- **Prompt Version**: `{prompt_version}`",
        f"- **Schema Field Order**: `{', '.join(eff_schema_order)}`",
        f"- **Total Benchmark Cases**: {job_count}",
        f"- **Models Evaluated**: {models_line}",
    ]
    if baseline_eval is not None and evaluations:
        lines.append(f"- **Baseline Included**: `{baseline_eval.name}`")
    lines.append("")

    if final_warning:
        lines.append(f"> **Warning:** {final_warning}")
        lines.append("")

    has_ps_info = any(ev.stats.model_size_bytes is not None for ev in evaluations)

    # 1. Model Summary Table (only when LLM models were evaluated)
    if evaluations:
        lines.append("## Model Summary")
        lines.append("")
        hdr = (
            "| Model | Verdict | Clean `good-vs-bad` (`model_score`) | Clean Overall (`model_score`) | "
            "Clean Pipeline (`final_score`) | Messy Overall (`model_score`) | Messy Pipeline (`final_score`) | "
            "Avg `good` / `maybe` / `bad` (Clean `model_score`) | Verified DB | Unverified DB | "
            "Safety Limits | Skill Drops | Failed/Invalid | Avg Time/Job (s) | Prompt tok/s | Gen tok/s |"
        )
        sep = "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"
        if has_ps_info:
            hdr += " Model Size | Full GPU |"
            sep += "---:|---|"
        lines.append(hdr)
        lines.append(sep)

        for ev in evaluations:
            ms = ev.stats
            verdict = "PASS" if ev.overall_passed else "FAIL"
            g_s = _fmt_float(ev.avg_by_label_clean.get("good"), digits=1)
            m_s = _fmt_float(ev.avg_by_label_clean.get("maybe"), digits=1)
            b_s = _fmt_float(ev.avg_by_label_clean.get("bad"), digits=1)
            ptok = _fmt_float(ms.avg_prompt_tok_s, digits=1, na="cached")
            gtok = _fmt_float(ms.avg_gen_tok_s, digits=1, na="cached")
            clean_gb = _fmt_float(ev.clean_model_breakdown.good_vs_bad.accuracy)
            clean_pipe = _fmt_float(ev.clean_pipeline_breakdown.overall.accuracy)
            messy_pipe = _fmt_float(ev.messy_pipeline_breakdown.overall.accuracy)
            row = (
                f"| {escape_markdown(ev.model)} | **{verdict}** | "
                f"{clean_gb} | {_fmt_float(ev.clean_pairwise_accuracy)} | "
                f"{clean_pipe} | {_fmt_float(ev.messy_pairwise_accuracy)} | {messy_pipe} | "
                f"{g_s} / {m_s} / {b_s} | {ev.verified_deal_breakers} | {ev.unverified_deal_breakers} | "
                f"{ev.safety_limit_hits} | {ms.dropped_skills_count} | {ms.failed_count} | "
                f"{ms.avg_time_per_job_s:.2f} | {ptok} | {gtok} |"
            )
            if has_ps_info:
                size_str = _fmt_size_bytes(ms.model_size_bytes)
                gpu_str = _fmt_gpu_status(ms.model_size_bytes, ms.model_vram_bytes)
                row += f" {size_str} | {gpu_str} |"
            lines.append(row)
        lines.append("")

    # 2. Pairwise Accuracy Breakdown (model_score vs final_score pipeline + optional baseline)
    lines.append("## Pairwise Accuracy Breakdown (`model_score` vs `final_score` pipeline)")
    lines.append("")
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

    if not evaluations:
        report_file.write_text("\n".join(lines), encoding="utf-8")
        return report_file

    # 3. Token, Time Split & Flag Diagnostics
    lines.append("## Token, Latency & Safety Diagnostics")
    lines.append("")
    lines.append(
        "| Model | Avg Prompt Tokens | Avg Gen Tokens | Prompt Processing Split | Generation Split | "
        "First Job Prompt Tokens | Later Jobs Avg Prompt Tokens | Verified DB | Unverified DB | Safety Limit Reached |"
    )
    lines.append("|---|---:|---:|---|---|---:|---:|---:|---:|---:|")

    for ev in evaluations:
        ms = ev.stats
        avg_pt = _fmt_float(ms.avg_prompt_tokens, digits=1, na="cached")
        avg_gt = _fmt_float(ms.avg_gen_tokens, digits=1, na="cached")
        first_pt = _fmt_float(ms.first_job_prompt_tokens, digits=1, na="cached")
        later_pt = _fmt_float(ms.later_jobs_avg_prompt_tokens, digits=1, na="N/A")

        p_eval_s = ms.avg_prompt_eval_seconds
        g_eval_s = ms.avg_gen_eval_seconds
        if p_eval_s is not None and g_eval_s is not None and (p_eval_s + g_eval_s) > 0:
            total_eval_s = p_eval_s + g_eval_s
            p_split = f"{p_eval_s:.2f}s ({(p_eval_s / total_eval_s) * 100:.1f}%)"
            g_split = f"{g_eval_s:.2f}s ({(g_eval_s / total_eval_s) * 100:.1f}%)"
        else:
            p_split = "N/A"
            g_split = "N/A"

        lines.append(
            f"| {escape_markdown(ev.model)} | {avg_pt} | {avg_gt} | {p_split} | {g_split} | "
            f"{first_pt} | {later_pt} | {ev.verified_deal_breakers} | {ev.unverified_deal_breakers} | {ev.safety_limit_hits} |"
        )
    lines.append("")
    for ev in evaluations:
        lines.append(
            f"- **{escape_markdown(ev.model)}**: verified deal-breaker flags: {ev.verified_deal_breakers}, "
            f"unverified deal-breaker flags: {ev.unverified_deal_breakers}, "
            f"safety limit reached: {ev.safety_limit_hits}"
        )
    lines.append("")

    # 3a. Full Wall-Time Split Breakdown (prompt + generation + load + other overhead = avg time/job)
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
            p_s = float(tbd["prompt_eval_per_job_s"] or 0.0)
            g_s = float(tbd["gen_eval_per_job_s"] or 0.0)
            l_s = float(tbd["load_per_job_s"] or 0.0)
            o_s = float(tbd["unaccounted_per_job_s"] or 0.0)
            avg_tot = float(tbd["avg_time_per_job_s"] or 0.0)
            lines.append(
                f"| {escape_markdown(ev.model)} | {p_s:.3f} | {g_s:.3f} | {l_s:.3f} | {o_s:.3f} | {avg_tot:.3f} |"
            )
        lines.append("")

        lines.append("### Detailed Timing Breakdown")
        lines.append("")
        lines.append(
            "> **Note:** `Avg Time/Job (s)` = `Prompt Processing` + `Generation` + `Load Duration` + `Unaccounted Wall Time`, "
            "and `Unaccounted Wall Time` = `Preload/Unload` + `Retries` + `Failed Calls` + `Other` (within rounding). "
            "`One-Time Load / Swap (s)` captures the first call's load duration plus explicit preload/unload requests; "
            "`Steady-State Avg (s/job)` averages wall seconds per job excluding the first job."
        )
        lines.append("")
        lines.append(
            "| Model | One-Time Load / Swap (s) | Steady-State Avg (s/job) | Avg Time/Job (s) | "
            "Unaccounted Wall (s/job) | Preload/Unload (s/job) | Retries (s/job) | Failed Calls (s/job) | Other (s/job) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for ev in evaluations:
            tbd = ev.stats.timing_breakdown()
            load_swap = _fmt_float(tbd["one_time_load_swap_s"], digits=3)
            steady = _fmt_float(tbd["steady_state_avg_s"], digits=3)
            avg_tot = float(tbd["avg_time_per_job_s"] or 0.0)
            unacc = float(tbd["unaccounted_per_job_s"] or 0.0)
            swap_pj = float(tbd["preload_unload_per_job_s"] or 0.0)
            ret_pj = float(tbd["retries_per_job_s"] or 0.0)
            fail_pj = float(tbd["failed_call_per_job_s"] or 0.0)
            oth_pj = float(tbd["other_per_job_s"] or 0.0)
            lines.append(
                f"| {escape_markdown(ev.model)} | {load_swap} | {steady} | {avg_tot:.3f} | "
                f"{unacc:.3f} | {swap_pj:.3f} | {ret_pj:.3f} | {fail_pj:.3f} | {oth_pj:.3f} |"
            )
        lines.append("")

    if timing_detail:
        has_job_timings = any(ev.stats.job_timings for ev in evaluations)
        if has_job_timings:
            lines.append("### Per-Job Timing Detail (`--timing-detail`)")
            lines.append("")
            lines.append(
                "| Model | Job ID | Cached | Load (s) | Prompt Processing (s) | Generation (s) | Wall Time (s) | Status |"
            )
            lines.append("|---|---|:---:|---:|---:|---:|---:|---|")
            for ev in evaluations:
                for jt in ev.stats.job_timings:
                    cached_str = "Yes" if jt.cached else "No"
                    status_str = f"FAILED ({jt.failure_reason})" if jt.failed else "OK"
                    lines.append(
                        f"| {escape_markdown(ev.model)} | `{jt.job_id}` | {cached_str} | "
                        f"{jt.load_seconds:.3f} | {jt.prompt_eval_seconds:.3f} | {jt.gen_eval_seconds:.3f} | "
                        f"{jt.wall_seconds:.3f} | {escape_markdown(status_str)} |"
                    )
            lines.append("")

    # 3b. Estimated Output Tokens per Field (benchmark-only)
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
    if valid_bds:
        include_evidence = any(b.has_evidence for b in valid_bds)
        lines.append("### Estimated Output Tokens per Field")
        lines.append("")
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
        lines.append("")

    # 3c. Prefix-Reuse Investigation Note (when later jobs show no prompt token reduction)
    prefix_notes: List[str] = []
    for ev in evaluations:
        ms = ev.stats
        first_pt = ms.first_job_prompt_tokens
        later_pt = ms.later_jobs_avg_prompt_tokens
        if first_pt is not None and later_pt is not None and later_pt >= first_pt * 0.90:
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
                identical_desc = (
                    "Yes" if (ms.common_prefix_all_chars or 0) > 0 else "No"
                )
            else:
                shared_desc = "unavailable (< 2 uncached prompts captured)"
                identical_desc = "N/A"
            prefix_notes.append(
                f"- **{escape_markdown(ev.model)}** (first={first_pt:.1f} vs later avg={later_pt:.1f} tokens; no reduction observed): "
                f"prompt section order = `{sec_str}`; "
                f"shared leading text between consecutive prompts = {shared_desc}; "
                f"identical leading prefix detected = **{identical_desc}**."
            )
    if prefix_notes:
        lines.append("### Prompt Prefix-Reuse Check")
        lines.append("")
        lines.extend(prefix_notes)
        lines.append("")
        lines.append("**Request options that can differ between calls and what each can cause:**")
        lines.append("")
        for opt_name, opt_effect in PREFIX_CACHE_OPTION_DIFFERENCES:
            lines.append(f"- **`{opt_name}`**: {opt_effect}")
        lines.append("")

    # 4. Robustness (Clean -> Messy)
    lines.append("## Robustness (Clean -> Messy)")
    lines.append("")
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
    lines.append("")

    # 5. Threshold Checks
    lines.append("## Threshold Checks")
    lines.append("")
    lines.append("| Model | Check | Actual | Threshold | Status |")
    lines.append("|---|---|---|---|---|")
    for ev in evaluations:
        for chk in ev.threshold_checks:
            lines.append(
                f"| {escape_markdown(ev.model)} | {escape_markdown(chk.name)} | "
                f"{escape_markdown(chk.actual_display)} | {escape_markdown(chk.limit_display)} | "
                f"**{chk.status}** |"
            )
    lines.append("")

    # 5b. Explanations-Off Equivalence Test (--explanations-test)
    expl_results: List[ExplanationsTestResult] = [
        ev.explanations_test for ev in evaluations if ev.explanations_test is not None
    ]
    if explanations_test or expl_results or explanations_skip_reason:
        lines.append("## Explanations-Off Equivalence Test (`--explanations-test`)")
        lines.append("")
        lines.append(f"- **Schema Field Order**: `{', '.join(eff_schema_order)}`")
        if explanations_skip_reason or any(not r.executed for r in expl_results):
            reason_txt = explanations_skip_reason or next(
                (r.skip_reason for r in expl_results if r.skip_reason),
                "Ratings and deal-breaker fields do not all precede `evidence` and `reason`.",
            )
            lines.append(f"- **Status**: **SKIPPED** — {escape_markdown(reason_txt)}")
            lines.append("")
        elif expl_results:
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
            lines.append("")

    # 6. Trap Cases & Diagnostics
    lines.append("## Trap Cases")
    lines.append("")
    has_traps = any(ev.trap_results for ev in evaluations)
    if not has_traps:
        lines.append("*No trap cases in the selected split.*")
        lines.append("")
    else:
        lines.append(
            "| Model | Job ID | Title | Trait | Variant | Expected | `model_score` | `final_score` | Verified DB | Leaked Forbidden Skills | Status |"
        )
        lines.append("|---|---|---|---|---|---|---:|---:|:---:|---|---|")
        for ev in evaluations:
            for tr in ev.trap_results:
                leaked_str = ", ".join(escape_markdown(s) for s in tr.leaked_skills) if tr.leaked_skills else "None"
                status = "PASS" if tr.passed else "FAIL"
                f_str = str(tr.final_score) if tr.final_score is not None else "N/A"
                vdb_str = "Yes" if tr.deal_breaker_verified else "No"
                lines.append(
                    f"| {escape_markdown(ev.model)} | `{tr.job_id}` | {escape_markdown(tr.title)} | "
                    f"`{tr.trait}` | `{tr.variant}` | `{tr.expected_label}` | {tr.score} | {f_str} | "
                    f"{vdb_str} | {leaked_str} | **{status}** |"
                )
        lines.append("")

    # 7. Buried / Truncation-Limited Variants
    has_buried = any(ev.buried_diagnostics for ev in evaluations)
    if has_buried:
        lines.append("## Buried Requirements (Truncation-Limited)")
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
                    f"| {escape_markdown(ev.model)} | `{bd.job_id}` | {escape_markdown(bd.title)} | "
                    f"`{bd.expected_label}` | {score_str} | Truncation-limited diagnostic |"
                )
        lines.append("")

    # 8. Failure List (id, title, expected label, score, reason; NEVER descriptions)
    lines.append("## Failure List")
    lines.append("")
    any_failures = any(ev.failures for ev in evaluations)
    if not any_failures:
        lines.append("*No failures recorded across evaluated models.*")
        lines.append("")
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

    # 9. Few-Shot / Benchmark Job Overlap + Deal-Breaker Quote Diagnostics (--debug-quotes; benchmark mode only)
    if debug_quotes:
        eff_overlaps: List[FewShotJobOverlap] = (
            list(few_shot_overlaps)
            if few_shot_overlaps is not None
            else [ov for ev in evaluations for ov in (ev.few_shot_overlaps or [])]
        )
        lines.append("## Few-Shot Examples Sharing >=6 Consecutive Words With Benchmark Jobs")
        lines.append("")
        if not eff_overlaps:
            lines.append("*No few-shot example shares 6 or more consecutive words with any benchmark job.*")
            lines.append("")
        else:
            lines.append("| Few-Shot Example | Benchmark Job ID | Consecutive Words | Shared Phrase |")
            lines.append("|---|---|---:|---|")
            for ov in eff_overlaps:
                lines.append(
                    f"| {escape_markdown(ov.example_label)} | `{ov.job_id}` | "
                    f"{ov.shared_word_count} | {escape_markdown(ov.shared_phrase)} |"
                )
            lines.append("")

        lines.append("## Deal-Breaker Quote Diagnostics (`--debug-quotes`)")
        lines.append("")
        all_qd: List[QuoteDebugEntry] = [
            qd for ev in evaluations for qd in (ev.quote_diagnostics or [])
        ]
        if not all_qd:
            lines.append("*No unverified deal-breaker flags occurred in this run.*")
            lines.append("")
        else:
            for qd in all_qd:
                lines.append(f"### `{qd.job_id}` ({escape_markdown(qd.model)})")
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

    report_file.write_text("\n".join(lines), encoding="utf-8")
    return report_file


def generate_ranker_benchmark_report(
    evaluation: RankerBenchmarkEvaluation,
    *,
    split: str,
    variants: str,
    seed: int,
    output_dir: str | Path = "output",
    timestamp: Optional[datetime] = None,
) -> Path:
    """Write embedding ranker benchmark report (`--ranker`) to `output/benchmark-<timestamp>.md`."""
    now = timestamp or datetime.now(timezone.utc)
    ts_str = now.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_file = out_dir / f"benchmark-{ts_str}.md"

    lines: List[str] = [
        "# Embedding Ranker Benchmark Report",
        "",
        f"- **Run Date**: {now.strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Embedding Model**: `{evaluation.model_name}`",
        f"- **Split**: `{split}`",
        f"- **Variants**: `{variants}` (seed: `{seed}`)",
        f"- **Cases Ranked**: {len(evaluation.entries)}",
        f"- **Pairwise Ranking Accuracy**: {_fmt_float(evaluation.pairwise_accuracy)}",
        "",
        "## Summary by Expected Label",
        "",
        "| Expected Label | Count | Mean Rank (1 = top) | Mean Cosine Score | Rank Positions |",
        "|---|---:|---:|---:|---|",
    ]

    for lbl in ("good", "maybe", "bad"):
        ranks = evaluation.ranks_by_label.get(lbl, [])
        avg_r = _fmt_float(evaluation.avg_rank_by_label.get(lbl), digits=2)
        avg_s = _fmt_float(evaluation.avg_score_by_label.get(lbl), digits=4)
        pos_str = ", ".join(str(r) for r in ranks) if ranks else "N/A"
        lines.append(f"| `{lbl}` | {len(ranks)} | {avg_r} | {avg_s} | {pos_str} |")

    lines.extend(
        [
            "",
            "## Full Ranking Order",
            "",
            "| Rank | ID | Title | Expected Label | Embedding Score |",
            "|---:|---|---|---|---:|",
        ]
    )
    for entry in evaluation.entries:
        lines.append(
            f"| {entry.rank} | `{entry.job_id}` | {escape_markdown(entry.title)} | "
            f"`{entry.expected_label}` | {entry.embedding_score:.4f} |"
        )
    lines.append("")

    report_file.write_text("\n".join(lines), encoding="utf-8")
    return report_file
