"""Tests for SQLite database caching operations."""

from pathlib import Path
import pytest
from src.db import Database


@pytest.fixture
def temp_db(tmp_path: Path):
    db_file = tmp_path / "test_jobs.db"
    return Database(db_file)


def test_http_cache(temp_db: Database):
    url = "https://boards-api.greenhouse.io/v1/boards/gitlab/jobs"
    payload = '{"jobs": [{"id": 1, "title": "Software Engineer"}]}'

    # Miss before cached
    assert temp_db.get_http_cache(url) is None

    # Save
    temp_db.set_http_cache(url, 200, payload)

    # Hit
    cached = temp_db.get_http_cache(url)
    assert cached == payload

    # Test TTL
    assert temp_db.get_http_cache(url, max_age_seconds=3600) == payload
    # Expired TTL
    assert temp_db.get_http_cache(url, max_age_seconds=-1) is None


def test_job_save(temp_db: Database):
    jobs = [
        {
            "id": "gh-101",
            "source": "greenhouse",
            "company": "GitLab",
            "title": "Backend Engineer",
            "location": "Remote",
            "remote": True,
            "description": "Python, Go, Kubernetes",
            "url": "https://boards.greenhouse.io/gitlab/jobs/101",
            "posted_at": "2026-11-20T10:00:00Z",
        }
    ]
    saved = temp_db.save_jobs(jobs)
    assert saved == 1


def test_llm_scores_cache(temp_db: Database):
    source = "greenhouse"
    job_id = "gh-101"
    profile_hash = "abc123hash"
    model = "qwen2.5:3b"
    prompt_version = "v1"

    assert (
        temp_db.get_score(source, job_id, profile_hash, model, prompt_version)
        is None
    )

    temp_db.save_score(
        source=source,
        job_id=job_id,
        profile_hash=profile_hash,
        model=model,
        prompt_version=prompt_version,
        score=88,
        matched_skills=["Python", "Kubernetes"],
        missing_skills=["Go"],
        reason="Strong match for backend python stack.",
        sub_ratings={"skills_match": 9.0, "seniority_match": 8.0, "location_ok": True},
    )

    result = temp_db.get_score(source, job_id, profile_hash, model, prompt_version)
    assert result is not None
    assert result["score"] == 88
    assert result["matched_skills"] == ["Python", "Kubernetes"]
    assert result["missing_skills"] == ["Go"]
    assert "Strong match" in result["reason"]
    assert result["sub_ratings"]["skills_match"] == 9.0
