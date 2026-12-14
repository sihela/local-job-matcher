"""Pipeline scoring orchestrator for evaluating jobs with an LLM provider."""

from __future__ import annotations

import logging
import time
from typing import Any, List
from src.llm.base import BaseLLMProvider
from src.models import CVProfile, Job

logger = logging.getLogger("jobmatcher.llm.scorer")


def _extract_final_score(score_res: Any) -> int:
    final_val = getattr(score_res, "final_score", None)
    if isinstance(final_val, int) and not isinstance(final_val, bool):
        return final_val
    score_val = getattr(score_res, "score", 0)
    if isinstance(score_val, int) and not isinstance(score_val, bool):
        return score_val
    return 0


def score_jobs(
    jobs: List[Job],
    profile: CVProfile,
    provider: BaseLLMProvider,
) -> List[Job]:
    """
    Score a list of jobs against a candidate profile using the specified LLM provider.

    Fault-tolerant:
    - If scoring fails for a job, logs warning/error and skips it; the run continues.
    - Caches raw verified outputs in SQLite.
    - Sorts the final results descending by final_score in code (never by LLM).
    - Logs only counts and timings (never job or profile text).
    """
    if not jobs:
        return []

    start_time = time.monotonic()
    logger.info("Scoring %d ranked jobs with model '%s'", len(jobs), provider.model_name)
    if hasattr(provider, "needs_warmup") and provider.needs_warmup(profile, jobs):
        provider.warmup_for_scoring(profile)

    scored_jobs: List[Job] = []
    unverified_deal_breakers = 0

    for idx, job in enumerate(jobs, 1):
        job_start = time.monotonic()
        try:
            logger.info("[%d/%d] Scoring job id=%s", idx, len(jobs), job.id)
            score_res = provider.score(profile, job)
            final_val = _extract_final_score(score_res)
            if getattr(score_res, "unverified_deal_breaker", False) is True:
                unverified_deal_breakers += 1
            updated_job = job.model_copy(
                update={
                    "llm_score": final_val,
                    "score_result": score_res,
                }
            )
            scored_jobs.append(updated_job)
            logger.info(
                "[%d/%d] Scored job id=%s in %.2fs",
                idx,
                len(jobs),
                job.id,
                time.monotonic() - job_start,
            )
        except Exception as exc:
            logger.error(
                "Failed to score job id=%s (%s): %s. Skipping job and continuing run.",
                job.id,
                type(exc).__name__,
                exc,
            )
            continue

    # Sort descending by final score in code
    scored_jobs.sort(key=lambda j: j.llm_score or 0, reverse=True)
    if unverified_deal_breakers > 0:
        logger.warning(
            "Scoring summary: unverified_deal_breaker=%d (ignored unverified flags)",
            unverified_deal_breakers,
        )
    logger.info(
        "Scoring completed: %d/%d succeeded in %.2fs",
        len(scored_jobs),
        len(jobs),
        time.monotonic() - start_time,
    )
    return scored_jobs
