"""Pipeline scoring orchestrator for evaluating jobs with an LLM provider."""

from __future__ import annotations

import logging
from typing import List
from src.llm.base import BaseLLMProvider
from src.models import CVProfile, Job

logger = logging.getLogger("jobmatcher.llm.scorer")


def score_jobs(
    jobs: List[Job],
    profile: CVProfile,
    provider: BaseLLMProvider,
) -> List[Job]:
    """
    Score a list of jobs against a candidate profile using the specified LLM provider.

    Fault-tolerant:
    - If scoring fails for a job, logs warning and skips it; the run continues.
    - Caches successful scores in SQLite.
    - Sorts the final results descending by score in code (never by LLM).
    """
    if not jobs:
        return []

    logger.info("Scoring %d ranked jobs with model '%s'", len(jobs), provider.model_name)
    scored_jobs: List[Job] = []

    for idx, job in enumerate(jobs, 1):
        try:
            logger.info("[%d/%d] Scoring job '%s' (%s at %s)", idx, len(jobs), job.id, job.title, job.company)
            score_res = provider.score(profile, job)
            updated_job = job.model_copy(
                update={
                    "llm_score": score_res.score,
                    "score_result": score_res,
                }
            )
            scored_jobs.append(updated_job)
        except Exception as exc:
            logger.error(
                "Failed to score job '%s' (%s): %s. Skipping job and continuing run.",
                job.id,
                job.title,
                exc,
            )
            # Run continues without caching failed job
            continue

    # Sort descending by final score in code
    scored_jobs.sort(key=lambda j: j.llm_score or 0, reverse=True)
    logger.info("Scoring completed: successfully evaluated %d out of %d jobs", len(scored_jobs), len(jobs))
    return scored_jobs
