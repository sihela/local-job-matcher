"""Markdown report generators for `jobmatcher benchmark`."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from src.benchmark.metrics import (
    ModelBenchmarkEvaluation,
    RankerBenchmarkEvaluation,
)
from src.report.generator import escape_markdown


def _fmt_float(val: Optional[float], digits: int = 3, na: str = "N/A") -> str:
    return f"{val:.{digits}f}" if val is not None else na


def _fmt_pct(val: Optional[float], na: str = "N/A") -> str:
    return f"{val * 100:.1f}%" if val is not None else na


def generate_benchmark_report(
    evaluations: List[ModelBenchmarkEvaluation],
    *,
    split: str,
    variants: str,
    prompt_version: str,
    job_count: int,
    seed: int,
    final_warning: Optional[str] = None,
    output_dir: str | Path = "output",
    timestamp: Optional[datetime] = None,
) -> Path:
    """
    Write LLM benchmark scorecard to `output/benchmark-<timestamp>.md`.
    Never includes job descriptions or candidate profile fields.
    """
    now = timestamp or datetime.now(timezone.utc)
    ts_str = now.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_file = out_dir / f"benchmark-{ts_str}.md"

    lines: List[str] = [
        "# Synthetic Model Benchmark Report",
        "",
        f"- **Run Date**: {now.strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Split**: `{split}`",
        f"- **Variants**: `{variants}` (seed: `{seed}`)",
        f"- **Prompt Version**: `{prompt_version}`",
        f"- **Total Benchmark Cases**: {job_count}",
        f"- **Models Evaluated**: {', '.join(escape_markdown(ev.model) for ev in evaluations)}",
        "",
    ]

    if final_warning:
        lines.append(f"> **Warning:** {final_warning}")
        lines.append("")

    # 1. Summary Table
    lines.append("## Model Summary")
    lines.append("")
    lines.append(
        "| Model | Verdict | Clean Pairwise Acc | Messy Pairwise Acc | "
        "Avg `good` / `maybe` / `bad` (Clean) | Skill Drops | Failed/Invalid | "
        "Avg Time/Job (s) | Prompt tok/s | Gen tok/s |"
    )
    lines.append("|---|---|---:|---:|---|---:|---:|---:|---:|---:|")

    for ev in evaluations:
        ms = ev.stats
        verdict = "PASS" if ev.overall_passed else "FAIL"
        g_s = _fmt_float(ev.avg_by_label_clean.get("good"), digits=1)
        m_s = _fmt_float(ev.avg_by_label_clean.get("maybe"), digits=1)
        b_s = _fmt_float(ev.avg_by_label_clean.get("bad"), digits=1)
        ptok = _fmt_float(ms.avg_prompt_tok_s, digits=1, na="cached")
        gtok = _fmt_float(ms.avg_gen_tok_s, digits=1, na="cached")
        lines.append(
            f"| {escape_markdown(ev.model)} | **{verdict}** | "
            f"{_fmt_float(ev.clean_pairwise_accuracy)} | {_fmt_float(ev.messy_pairwise_accuracy)} | "
            f"{g_s} / {m_s} / {b_s} | {ms.dropped_skills_count} | {ms.failed_count} | "
            f"{ms.avg_time_per_job_s:.2f} | {ptok} | {gtok} |"
        )
    lines.append("")

    # 2. Robustness (Clean -> Messy)
    lines.append("## Robustness (Clean -> Messy)")
    lines.append("")
    lines.append(
        "| Model | Paired Cases | Mean Abs Score Change | Order Flip Share | "
        "Pairwise Accuracy Drop | Avg `good` / `maybe` / `bad` (Messy) |"
    )
    lines.append("|---|---:|---:|---:|---:|---|")
    for ev in evaluations:
        rb = ev.robustness
        mg = _fmt_float(ev.avg_by_label_messy.get("good"), digits=1)
        mm = _fmt_float(ev.avg_by_label_messy.get("maybe"), digits=1)
        mb = _fmt_float(ev.avg_by_label_messy.get("bad"), digits=1)
        drop_str = f"{rb.accuracy_drop:+.3f}" if rb.accuracy_drop is not None else "N/A"
        lines.append(
            f"| {escape_markdown(ev.model)} | {rb.paired_count} | "
            f"{_fmt_float(rb.mean_abs_delta, digits=2)} | {_fmt_pct(rb.order_flip_rate)} | "
            f"{drop_str} | {mg} / {mm} / {mb} |"
        )
    lines.append("")

    # 3. Threshold Checks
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

    # 4. Trap Cases & Diagnostics
    lines.append("## Trap Cases")
    lines.append("")
    has_traps = any(ev.trap_results for ev in evaluations)
    if not has_traps:
        lines.append("*No trap cases in the selected split.*")
        lines.append("")
    else:
        lines.append(
            "| Model | Job ID | Title | Trait | Variant | Expected | Score | Leaked Forbidden Skills | Status |"
        )
        lines.append("|---|---|---|---|---|---|---:|---|---|")
        for ev in evaluations:
            for tr in ev.trap_results:
                leaked_str = ", ".join(escape_markdown(s) for s in tr.leaked_skills) if tr.leaked_skills else "None"
                status = "PASS" if tr.passed else "FAIL"
                lines.append(
                    f"| {escape_markdown(ev.model)} | `{tr.job_id}` | {escape_markdown(tr.title)} | "
                    f"`{tr.trait}` | `{tr.variant}` | `{tr.expected_label}` | {tr.score} | "
                    f"{leaked_str} | **{status}** |"
                )
        lines.append("")

    # 5. Buried / Truncation-Limited Variants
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

    # 6. Failure List (id, title, expected label, score, reason; NEVER descriptions)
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
            lines.append("| ID | Title | Expected Label | Score | Issue | Model Reason |")
            lines.append("|---|---|---|---:|---|---|")
            for fail in ev.failures:
                score_str = str(fail.score) if fail.score is not None else "FAILED"
                lines.append(
                    f"| `{fail.job_id}` | {escape_markdown(fail.title)} | `{fail.expected_label}` | "
                    f"{score_str} | {escape_markdown(fail.failure_note)} | {escape_markdown(fail.reason)} |"
                )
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
