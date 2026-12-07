"""Markdown report generation for evaluated jobs."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
import re
from typing import List, Optional, Tuple
from pydantic import BaseModel
from src.models import CVProfile, Job

logger = logging.getLogger("jobmatcher.report")


class FunnelStats(BaseModel):
    """Pipeline funnel counts."""
    total_fetched: int = 0
    passed_filters: int = 0
    top_ranked: int = 0
    successfully_scored: int = 0
    unscored: int = 0


def escape_markdown(text: Optional[str]) -> str:
    """
    Escape Markdown special characters and HTML in third-party text to prevent injection.
    """
    if not text:
        return ""
    # Convert HTML brackets to entities
    clean = str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # Escape Markdown formatting characters: *, _, [, ], (, ), ~, `, #, |, \
    return re.sub(r"([*_\[\]()~`#|\\])", r"\\\1", clean)


def format_posted_date(job: Job, now: datetime) -> str:
    """
    Format the date label by date_kind (e.g. 'published 3 days ago' or 'updated 3 days ago').
    Shows 'date unknown' when missing or unparseable.
    """
    if not job.posted_at or job.date_unknown:
        return "date unknown"
    try:
        iso_str = job.posted_at.replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)

        diff = now - dt
        days = int(diff.total_seconds() // 86400)
        kind = job.date_kind or "posted"
        if days <= 0:
            return f"{kind} today"
        elif days == 1:
            return f"{kind} 1 day ago"
        else:
            return f"{kind} {days} days ago"
    except Exception:
        return "date unknown"


def sort_jobs(jobs: List[Job]) -> Tuple[List[Job], List[Job]]:
    """
    Sort scored jobs in code (never by LLM):
    1. Final LLM score (descending)
    2. Ties broken by embedding similarity (descending)
    3. Ties broken by newest posted_at date (descending)

    Returns:
        (scored_jobs, unscored_jobs)
    """
    scored: List[Job] = [j for j in jobs if j.llm_score is not None]
    unscored: List[Job] = [j for j in jobs if j.llm_score is None]

    def scored_sort_key(j: Job):
        score = j.llm_score or 0
        emb = j.embedding_score or -1.0
        posted = j.posted_at or ""
        return (score, emb, posted)

    scored.sort(key=scored_sort_key, reverse=True)

    unscored.sort(
        key=lambda j: (j.embedding_score or -1.0, j.posted_at or ""),
        reverse=True,
    )

    return scored, unscored


def generate_markdown_report(
    jobs: List[Job],
    profile: CVProfile,
    model_name: str,
    funnel: FunnelStats,
    output_dir: str | Path = "output",
    timestamp: Optional[datetime] = None,
) -> Path:
    """
    Generate and save a Markdown report with evaluated job matches.

    Escapes third-party text and writes to output/jobs-<timestamp>.md.
    """
    now = timestamp or datetime.now(timezone.utc)
    ts_str = now.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_file = out_dir / f"jobs-{ts_str}.md"

    scored_jobs, unscored_jobs = sort_jobs(jobs)

    lines: List[str] = []

    # Header
    lines.append("# Job Matcher Report")
    lines.append("")
    lines.append(f"- **Run Date**: {now.strftime('%Y-%m-%d %H:%M:%S UTC')}")
    lines.append(f"- **LLM Model**: {escape_markdown(model_name)}")
    lines.append(f"- **Profile Hash**: `{profile.get_hash()}`")
    lines.append("")
    lines.append("## Funnel Summary")
    lines.append(f"- **Total Fetched**: {funnel.total_fetched}")
    lines.append(f"- **Passed Hard Filters**: {funnel.passed_filters}")
    lines.append(f"- **Top Embedding Ranked**: {funnel.top_ranked}")
    lines.append(f"- **Successfully Scored**: {funnel.successfully_scored}")
    lines.append(f"- **Unscored / Failed**: {funnel.unscored}")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Matched & Scored Jobs
    lines.append(f"## Matched Jobs ({len(scored_jobs)})")
    lines.append("")

    if not scored_jobs:
        lines.append("*No jobs successfully scored.*")
        lines.append("")

    for idx, job in enumerate(scored_jobs, 1):
        score_val = job.llm_score if job.llm_score is not None else 0
        esc_title = escape_markdown(job.title)
        esc_company = escape_markdown(job.company)
        esc_location = escape_markdown(job.location or "Not specified")
        posted_str = format_posted_date(job, now)
        safe_id = job.id.replace("`", "")

        lines.append(f"### {idx}. [Score: {score_val}/100] {esc_title} - {esc_company}")
        lines.append(f"- **Company**: {esc_company}")
        lines.append(f"- **Location**: {esc_location}")
        lines.append(f"- **Remote**: {'Yes' if job.remote is True else 'No' if job.remote is False else 'Unknown'}")
        lines.append(f"- **Source**: {escape_markdown(job.source)}")
        lines.append(f"- **Posted Date**: {posted_str}")
        lines.append(f"- **URL**: [{esc_title}]({job.url}) (ID: `{safe_id}`)")

        if job.score_result:
            # Matched skills
            if job.score_result.matched_skills:
                esc_matched = [escape_markdown(s) for s in job.score_result.matched_skills]
                lines.append(f"- **Matched Skills**: {', '.join(esc_matched)}")
            else:
                lines.append("- **Matched Skills**: None explicitly verified")

            # Missing skills
            if job.score_result.missing_skills:
                esc_missing = [escape_markdown(s) for s in job.score_result.missing_skills]
                lines.append(f"- **Missing Skills**: {', '.join(esc_missing)}")

            # Reason
            if job.score_result.reason:
                lines.append(f"- **Match Reason**: {escape_markdown(job.score_result.reason)}")
        elif job.embedding_score is not None:
            lines.append(f"- **Embedding Similarity**: {job.embedding_score:.4f}")

        lines.append("")

    # Unscored / Failed Jobs Section
    if unscored_jobs:
        lines.append("---")
        lines.append("")
        lines.append(f"## Unscored / Failed Jobs ({len(unscored_jobs)})")
        lines.append("The following jobs passed initial filters but could not be scored by the LLM:")
        lines.append("")

        for idx, job in enumerate(unscored_jobs, 1):
            esc_title = escape_markdown(job.title)
            esc_company = escape_markdown(job.company)
            esc_location = escape_markdown(job.location or "Not specified")
            posted_str = format_posted_date(job, now)
            safe_id = job.id.replace("`", "")

            lines.append(f"### {idx}. {esc_title} - {esc_company}")
            lines.append(f"- **Location**: {esc_location}")
            lines.append(f"- **Source**: {escape_markdown(job.source)}")
            lines.append(f"- **Posted Date**: {posted_str}")
            lines.append(f"- **URL**: [{esc_title}]({job.url}) (ID: `{safe_id}`)")
            if job.embedding_score is not None:
                lines.append(f"- **Embedding Score**: {job.embedding_score:.4f}")
            lines.append("")

    report_content = "\n".join(lines)
    report_file.write_text(report_content, encoding="utf-8")
    logger.info("Report written to %s", report_file)
    return report_file
