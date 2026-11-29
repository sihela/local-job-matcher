"""Unit tests for the hard filtering and deduplication pipeline."""

from datetime import datetime, timedelta, timezone
from src.config import FilterConfig
from src.models import Job
from src.pipeline.filters import (
    apply_filters,
    deduplicate_jobs,
    filter_by_age,
    filter_by_location,
    filter_by_negative_keywords,
    normalize_url,
)


def test_normalize_url():
    raw_url = "https://boards.greenhouse.io/gitlab/jobs/123/?utm_source=linkedin&utm_campaign=spring#apply"
    norm = normalize_url(raw_url)
    assert norm == "https://boards.greenhouse.io/gitlab/jobs/123"

    raw_lever = "https://jobs.lever.co/postman/abc-123/?lever-origin=applied&ref=xyz"
    assert normalize_url(raw_lever) == "https://jobs.lever.co/postman/abc-123"


def test_deduplicate_jobs():
    j1 = Job(
        id="gh-1",
        title="Backend Engineer",
        company="GitLab",
        location="Remote",
        url="https://boards.greenhouse.io/gitlab/jobs/1",
        source="greenhouse",
    )
    # Duplicate by (source, id)
    j2 = Job(
        id="gh-1",
        title="Backend Engineer Diff Title",
        company="GitLab",
        location="Remote",
        url="https://boards.greenhouse.io/gitlab/jobs/1_diff",
        source="greenhouse",
    )
    # Duplicate by URL (after tracking param stripped)
    j3 = Job(
        id="gh-2",
        title="Platform Engineer",
        company="GitLab",
        location="Remote",
        url="https://boards.greenhouse.io/gitlab/jobs/1?utm_source=twitter",
        source="greenhouse",
    )
    # Duplicate by (company, title, location)
    j4 = Job(
        id="gh-3",
        title="  backend engineer  ",
        company="gitlab",
        location=" remote ",
        url="https://boards.greenhouse.io/gitlab/jobs/3",
        source="other_source",
    )
    # Distinct job
    j5 = Job(
        id="lever-1",
        title="Frontend Engineer",
        company="GitLab",
        location="Remote",
        url="https://jobs.lever.co/gitlab/jobs/5",
        source="lever",
    )

    deduped = deduplicate_jobs([j1, j2, j3, j4, j5])
    assert len(deduped) == 2
    assert deduped[0].id == "gh-1"
    assert deduped[1].id == "lever-1"


def test_filter_by_age():
    now = datetime(2026, 11, 28, 12, 0, 0, tzinfo=timezone.utc)

    recent_date = (now - timedelta(days=5)).isoformat()
    old_date = (now - timedelta(days=20)).isoformat()

    j_recent = Job(
        id="1",
        title="Engineer 1",
        company="A",
        url="u1",
        source="s",
        posted_at=recent_date,
    )
    j_old = Job(
        id="2",
        title="Engineer 2",
        company="B",
        url="u2",
        source="s",
        posted_at=old_date,
    )
    j_nodate = Job(
        id="3",
        title="Engineer 3",
        company="C",
        url="u3",
        source="s",
        posted_at=None,
    )
    j_bad_date = Job(
        id="4",
        title="Engineer 4",
        company="D",
        url="u4",
        source="s",
        posted_at="invalid-date-string",
    )

    filtered = filter_by_age([j_recent, j_old, j_nodate, j_bad_date], max_age_days=14, now=now)
    assert len(filtered) == 3
    # j_old must be removed
    assert not any(j.id == "2" for j in filtered)

    # j_nodate and j_bad_date must have date_unknown=True
    nodate_result = next(j for j in filtered if j.id == "3")
    bad_date_result = next(j for j in filtered if j.id == "4")
    assert nodate_result.date_unknown is True
    assert bad_date_result.date_unknown is True


def test_filter_by_age_with_timezone_offset():
    now = datetime(2026, 11, 28, 12, 0, 0, tzinfo=timezone.utc)
    # 2026-11-20T12:00:00-05:00 is 2026-11-20T17:00:00Z (~7.8 days before now)
    j_offset = Job(
        id="offset-1",
        title="Offset Job",
        company="Example Corp",
        url="https://example.com/offset",
        source="greenhouse",
        posted_at="2026-11-20T12:00:00-05:00",
    )
    # Should pass 14-day filter
    res14 = filter_by_age([j_offset], max_age_days=14, now=now)
    assert len(res14) == 1
    assert res14[0].id == "offset-1"

    # Should be excluded by 5-day filter
    res5 = filter_by_age([j_offset], max_age_days=5, now=now)
    assert len(res5) == 0


def test_filter_by_location():
    j_remote = Job(
        id="1",
        title="Dev",
        company="A",
        location="Remote, US",
        remote=True,
        url="u1",
        source="s",
    )
    j_onsite = Job(
        id="2",
        title="Dev",
        company="B",
        location="New York, NY",
        remote=False,
        url="u2",
        source="s",
    )
    j_unknown_remote = Job(
        id="3",
        title="Dev",
        company="C",
        location="London, UK",
        remote=None,
        url="u3",
        source="s",
    )

    # 1. remote_only = True with pass_unknown_remote = True
    res1 = filter_by_location(
        [j_remote, j_onsite, j_unknown_remote],
        remote_only=True,
        pass_unknown_remote=True,
    )
    assert len(res1) == 2
    assert j_onsite not in res1

    # 2. remote_only = True with pass_unknown_remote = False
    res2 = filter_by_location(
        [j_remote, j_onsite, j_unknown_remote],
        remote_only=True,
        pass_unknown_remote=False,
    )
    assert len(res2) == 1
    assert res2[0].id == "1"

    # 3. allowed_locations allow-list
    res3 = filter_by_location(
        [j_remote, j_onsite, j_unknown_remote],
        allowed_locations=["London", "US"],
    )
    assert len(res3) == 2
    assert j_onsite not in res3


def test_filter_by_negative_keywords():
    j1 = Job(
        id="1",
        title="Senior Software Engineer",
        company="A",
        url="u1",
        source="s",
    )
    j2 = Job(
        id="2",
        title="Staff Platform Engineer",
        company="B",
        url="u2",
        source="s",
    )
    j3 = Job(
        id="3",
        title="Junior Developer (Seniority not required)",  # "Seniority" contains "Senior" but not word boundary
        company="C",
        url="u3",
        source="s",
    )
    j4 = Job(
        id="4",
        title="Backend Engineer",
        company="D",
        description="Requires active security clearance.",
        url="u4",
        source="s",
    )

    # Default: checks title only
    filtered_title = filter_by_negative_keywords(
        [j1, j2, j3, j4],
        excluded_keywords=["Senior", "Staff"],
    )
    assert len(filtered_title) == 2
    assert {j.id for j in filtered_title} == {"3", "4"}  # j3 kept because "Seniority" != "Senior"

    # Description checking
    filtered_desc = filter_by_negative_keywords(
        [j3, j4],
        excluded_keywords=["clearance"],
        check_description=True,
    )
    assert len(filtered_desc) == 1
    assert filtered_desc[0].id == "3"


def test_apply_filters_full_pipeline():
    now = datetime(2026, 11, 28, 12, 0, 0, tzinfo=timezone.utc)
    config = FilterConfig(
        max_age_days=14,
        remote_only=True,
        excluded_keywords=["Senior", "Lead"],
        allowed_locations=["Remote", "Global"],
    )

    jobs = [
        # Pass all
        Job(
            id="pass-1",
            title="Python Developer",
            company="GitLab",
            location="Remote, Global",
            remote=True,
            url="https://gitlab.com/job1",
            posted_at=(now - timedelta(days=2)).isoformat(),
            source="greenhouse",
        ),
        # Fails age
        Job(
            id="fail-age",
            title="Python Developer",
            company="GitLab",
            location="Remote",
            remote=True,
            url="https://gitlab.com/job2",
            posted_at=(now - timedelta(days=25)).isoformat(),
            source="greenhouse",
        ),
        # Fails negative keyword
        Job(
            id="fail-kw",
            title="Senior Python Developer",
            company="GitLab",
            location="Remote",
            remote=True,
            url="https://gitlab.com/job3",
            posted_at=(now - timedelta(days=1)).isoformat(),
            source="greenhouse",
        ),
        # Fails remote
        Job(
            id="fail-remote",
            title="Python Developer",
            company="GitLab",
            location="Berlin, Onsite",
            remote=False,
            url="https://gitlab.com/job4",
            posted_at=(now - timedelta(days=1)).isoformat(),
            source="greenhouse",
        ),
    ]

    passed = apply_filters(jobs, config, now=now)
    assert len(passed) == 1
    assert passed[0].id == "pass-1"
