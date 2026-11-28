"""Unit tests for ATS adapters (Greenhouse & Lever) and common schema normalization."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import httpx
import pytest

from src.adapters.base import clean_html
from src.adapters.greenhouse import GreenhouseAdapter
from src.adapters.lever import LeverAdapter
from src.db import Database
from src.models import Job


@pytest.fixture
def sample_dir() -> Path:
    return Path(__file__).parent / "sample_data"


@pytest.fixture
def temp_db(tmp_path: Path) -> Database:
    return Database(tmp_path / "test_adapters.db")


def test_clean_html():
    raw_html = "<p>Hello <b>World</b>!</p><br/><ul><li>Skill 1</li><li>Skill 2</li></ul>&amp; more"
    cleaned = clean_html(raw_html)
    assert "<b>" not in cleaned
    assert "Hello World!" in cleaned
    assert "- Skill 1" in cleaned
    assert "& more" in cleaned


def test_greenhouse_normalize(sample_dir: Path):
    sample_file = sample_dir / "greenhouse_sample.json"
    data = json.loads(sample_file.read_text(encoding="utf-8"))
    raw_job = data["jobs"][0]
    raw_job["_company"] = "gitlab"

    adapter = GreenhouseAdapter()
    normalized = adapter.normalize(raw_job)

    # Validate against Job model
    job = Job.model_validate(normalized)
    assert job.id == "greenhouse:4918231"
    assert job.title == "Senior Backend Engineer - Python"
    assert job.company == "gitlab"
    assert job.location == "Remote, Global"
    assert job.remote is True
    assert "Backend Engineer" in job.description
    assert "<p>" not in job.description
    assert job.url == "https://boards.greenhouse.io/gitlab/jobs/4918231"
    assert job.posted_at == "2026-11-20T14:30:00Z"
    assert job.source == "greenhouse"


def test_lever_normalize(sample_dir: Path):
    sample_file = sample_dir / "lever_sample.json"
    data = json.loads(sample_file.read_text(encoding="utf-8"))
    raw_job = data[0]
    raw_job["_company"] = "postman"

    adapter = LeverAdapter()
    normalized = adapter.normalize(raw_job)

    # Validate against Job model
    job = Job.model_validate(normalized)
    assert job.id == "lever:7b8a9c0d-1234-4567-89ab-cdef01234567"
    assert job.title == "Full Stack Software Engineer"
    assert job.company == "postman"
    assert job.location == "San Francisco, CA"
    assert job.remote is True
    assert "REST APIs" in job.description
    assert "Equal Opportunity" in job.description
    assert "<ul>" not in job.description
    assert job.url == "https://jobs.lever.co/postman/7b8a9c0d-1234-4567-89ab-cdef01234567"
    assert job.posted_at is not None
    assert "2024-" in job.posted_at or "2025-" in job.posted_at or "2026-" in job.posted_at
    assert job.source == "lever"


def test_greenhouse_fetch_with_cache(sample_dir: Path, temp_db: Database):
    sample_file = sample_dir / "greenhouse_sample.json"
    content = sample_file.read_text(encoding="utf-8")

    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.text = content
    mock_response.json.return_value = json.loads(content)

    adapter = GreenhouseAdapter(db=temp_db, rate_limit_delay=0.0)

    with patch.object(httpx.Client, "get", return_value=mock_response) as mock_get:
        # First call: hits network and populates cache
        jobs = adapter.fetch(["gitlab"])
        assert len(jobs) == 1
        assert jobs[0]["id"] == 4918231
        assert mock_get.call_count == 1

        # Second call: served from SQLite cache, no network call
        cached_jobs = adapter.fetch(["gitlab"])
        assert len(cached_jobs) == 1
        assert cached_jobs[0]["id"] == 4918231
        assert mock_get.call_count == 1  # Unchanged!


def test_lever_fetch_with_cache(sample_dir: Path, temp_db: Database):
    sample_file = sample_dir / "lever_sample.json"
    content = sample_file.read_text(encoding="utf-8")

    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.text = content
    mock_response.json.return_value = json.loads(content)

    adapter = LeverAdapter(db=temp_db, rate_limit_delay=0.0)

    with patch.object(httpx.Client, "get", return_value=mock_response) as mock_get:
        jobs = adapter.fetch(["postman"])
        assert len(jobs) == 1
        assert jobs[0]["id"] == "7b8a9c0d-1234-4567-89ab-cdef01234567"
        assert mock_get.call_count == 1

        # Cache hit
        cached_jobs = adapter.fetch(["postman"])
        assert len(cached_jobs) == 1
        assert mock_get.call_count == 1


def test_terms_md_files_exist():
    greenhouse_terms = Path("src/adapters/greenhouse/TERMS.md")
    lever_terms = Path("src/adapters/lever/TERMS.md")

    assert greenhouse_terms.exists(), "Greenhouse TERMS.md must exist in adapter folder"
    assert lever_terms.exists(), "Lever TERMS.md must exist in adapter folder"

    assert "https://developers.greenhouse.io" in greenhouse_terms.read_text(encoding="utf-8")
    assert "https://github.com/lever/postings-api" in lever_terms.read_text(encoding="utf-8")
