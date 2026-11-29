"""Hard filtering and deduplication pipeline for job listings."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import re
from typing import List, Optional, Set, Tuple
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from src.config import FilterConfig
from src.models import Job

logger = logging.getLogger("jobmatcher.pipeline.filters")

# Standard tracking query parameters to strip when normalizing URLs
TRACKING_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "gh_src",
    "ref",
    "source",
    "lever-origin",
    "lever-source",
    "origin",
    "location",
}


def normalize_url(url: str) -> str:
    """Normalize a URL by stripping tracking parameters, trailing slashes, and lowercasing host."""
    if not url:
        return ""
    try:
        parsed = urlparse(url.strip())
        netloc = parsed.netloc.lower()
        path = parsed.path.rstrip("/")
        # Filter tracking params
        query_pairs = parse_qsl(parsed.query, keep_blank_values=False)
        cleaned_query = [
            (k, v) for k, v in query_pairs if k.lower() not in TRACKING_PARAMS
        ]
        new_query = urlencode(cleaned_query)
        # Drop fragment
        return urlunparse((parsed.scheme.lower(), netloc, path, parsed.params, new_query, ""))
    except Exception:
        return url.strip().rstrip("/").lower()


def deduplicate_jobs(jobs: List[Job]) -> List[Job]:
    """
    Deduplicate jobs by:
    1. (source, id)
    2. Normalized URL
    3. Normalized (company, title, location)

    Pure function returning filtered list without mutating inputs.
    """
    initial_count = len(jobs)
    seen_source_ids: Set[Tuple[str, str]] = set()
    seen_urls: Set[str] = set()
    seen_triplets: Set[Tuple[str, str, str]] = set()

    deduped: List[Job] = []

    for job in jobs:
        # Step 1: (source, id)
        source_id_key = (job.source.strip().lower(), job.id.strip())
        if source_id_key in seen_source_ids:
            continue

        # Step 2: Normalized URL
        norm_url = normalize_url(job.url)
        if norm_url and norm_url in seen_urls:
            continue

        # Step 3: Normalized (company, title, location)
        norm_company = job.company.strip().lower()
        norm_title = " ".join(job.title.strip().lower().split())
        norm_loc = (job.location or "").strip().lower()
        triplet_key = (norm_company, norm_title, norm_loc)
        if triplet_key in seen_triplets:
            continue

        # Mark as seen
        seen_source_ids.add(source_id_key)
        if norm_url:
            seen_urls.add(norm_url)
        seen_triplets.add(triplet_key)

        deduped.append(job)

    removed = initial_count - len(deduped)
    logger.info(
        "Deduplication: received %d jobs, removed %d duplicates (%d remaining)",
        initial_count,
        removed,
        len(deduped),
    )
    return deduped


def filter_by_age(
    jobs: List[Job],
    max_age_days: int = 14,
    now: Optional[datetime] = None,
) -> List[Job]:
    """
    Keep jobs posted within max_age_days.

    Jobs with missing or invalid posted_at dates are kept and flagged date_unknown=True.
    Uses UTC-aware datetimes.
    """
    initial_count = len(jobs)
    reference_time = now or datetime.now(timezone.utc)
    if reference_time.tzinfo is None:
        reference_time = reference_time.replace(tzinfo=timezone.utc)

    kept: List[Job] = []
    unknown_date_count = 0

    for job in jobs:
        if not job.posted_at:
            job_copy = job.model_copy(update={"date_unknown": True})
            kept.append(job_copy)
            unknown_date_count += 1
            continue

        try:
            # Handle ISO formats like 2026-11-20T14:30:00Z or +00:00
            iso_str = job.posted_at.replace("Z", "+00:00")
            dt = datetime.fromisoformat(iso_str)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            else:
                dt = dt.astimezone(timezone.utc)

            age = reference_time - dt
            if age.total_seconds() <= max_age_days * 86400:
                kept.append(job)
        except (ValueError, TypeError):
            # Invalid date format -> keep and flag date_unknown
            job_copy = job.model_copy(update={"date_unknown": True})
            kept.append(job_copy)
            unknown_date_count += 1

    removed = initial_count - len(kept)
    logger.info(
        "Age filter (max %d days): received %d jobs, removed %d outdated (%d kept, %d date_unknown)",
        max_age_days,
        initial_count,
        removed,
        len(kept),
        unknown_date_count,
    )
    return kept


def filter_by_location(
    jobs: List[Job],
    remote_only: bool = False,
    allowed_locations: Optional[List[str]] = None,
    pass_unknown_remote: bool = True,
    pass_unknown_location: bool = True,
) -> List[Job]:
    """
    Filter jobs by remote preference and allowed locations allow-list.

    Unknown remote or location values pass by default (configurable).
    """
    initial_count = len(jobs)
    allowed = [loc.strip().lower() for loc in (allowed_locations or []) if loc.strip()]

    kept: List[Job] = []

    for job in jobs:
        # Check remote requirement
        if remote_only:
            if job.remote is False:
                continue
            elif job.remote is None and not pass_unknown_remote:
                continue

        # Check allowed locations allow-list
        if allowed:
            if not job.location:
                if not pass_unknown_location:
                    continue
            else:
                job_loc_lower = job.location.lower()
                # Check if any allowed location matches or appears in location
                matches = any(
                    (loc in job_loc_lower or ("remote" in loc and job.remote is True))
                    for loc in allowed
                )
                if not matches:
                    continue

        kept.append(job)

    removed = initial_count - len(kept)
    logger.info(
        "Location/Remote filter: received %d jobs, removed %d non-matching (%d kept)",
        initial_count,
        removed,
        len(kept),
    )
    return kept


def filter_by_negative_keywords(
    jobs: List[Job],
    excluded_keywords: List[str],
    check_description: bool = False,
) -> List[Job]:
    """
    Filter jobs containing excluded keywords using word-boundary matches.

    Applied to job title by default, optionally description if check_description is True.
    """
    initial_count = len(jobs)
    valid_keywords = [kw.strip() for kw in excluded_keywords if kw.strip()]
    if not valid_keywords:
        return jobs

    # Precompile word-boundary regular expressions
    patterns = [
        re.compile(rf"\b{re.escape(kw)}\b", re.IGNORECASE) for kw in valid_keywords
    ]

    kept: List[Job] = []

    for job in jobs:
        target_text = job.title
        if check_description and job.description:
            target_text = f"{job.title}\n{job.description}"

        if any(pat.search(target_text) for pat in patterns):
            continue

        kept.append(job)

    removed = initial_count - len(kept)
    logger.info(
        "Negative keywords filter: received %d jobs, removed %d containing excluded keywords (%d kept)",
        initial_count,
        removed,
        len(kept),
    )
    return kept


def apply_filters(
    jobs: List[Job],
    config: FilterConfig,
    now: Optional[datetime] = None,
) -> List[Job]:
    """
    Execute full filtering pipeline in sequence:
    1. Deduplication
    2. Age filter
    3. Location/remote filter
    4. Negative keywords filter
    """
    logger.info("Starting filtering pipeline for %d raw jobs", len(jobs))
    step1 = deduplicate_jobs(jobs)
    step2 = filter_by_age(step1, max_age_days=config.max_age_days, now=now)
    step3 = filter_by_location(
        step2,
        remote_only=config.remote_only,
        allowed_locations=config.allowed_locations,
        pass_unknown_remote=config.pass_unknown_remote,
        pass_unknown_location=config.pass_unknown_location,
    )
    step4 = filter_by_negative_keywords(
        step3,
        excluded_keywords=config.excluded_keywords,
        check_description=config.exclude_in_description,
    )
    logger.info(
        "Filtering pipeline completed: %d passed out of %d original jobs",
        len(step4),
        len(jobs),
    )
    return step4
