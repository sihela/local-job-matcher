"""Unit tests for ATS adapters (Greenhouse & Lever) and common schema normalization."""

import json
from pathlib import Path
from typing import List, Optional
import httpx
import pytest

from src.adapters.base import DEFAULT_USER_AGENT, clean_html
from src.adapters.greenhouse import GreenhouseAdapter
from src.adapters.lever import LeverAdapter
from src.db import Database
from src.models import Job


class FakeSleep:
    """Helper callable to record sleep calls without waiting."""

    def __init__(self) -> None:
        self.calls: List[float] = []

    def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)

    @property
    def call_count(self) -> int:
        return len(self.calls)


@pytest.fixture
def fixtures_dir() -> Path:
    fdir = Path(__file__).parent / "fixtures"
    if (fdir / "greenhouse_sample.json").exists():
        return fdir
    return Path(__file__).parent / "sample_data"


@pytest.fixture
def sample_dir() -> Path:
    return Path(__file__).parent / "sample_data"


@pytest.fixture
def temp_db(tmp_path: Path) -> Database:
    return Database(tmp_path / "test_adapters.db")


def test_clean_html_order_and_entities():
    # Input with double-escaped entity and tags
    assert clean_html("&lt;p&gt;Tom &amp;amp; Jerry&lt;/p&gt;") == "Tom & Jerry"

    raw_html = "<p>Hello <b>World</b>!</p><br/><ul><li>Skill 1</li><li>Skill 2</li></ul>&amp; more"
    cleaned = clean_html(raw_html)
    assert "<b>" not in cleaned
    assert "Hello World!" in cleaned
    assert "- Skill 1" in cleaned
    assert "& more" in cleaned


def test_greenhouse_200_normalized_correctly(fixtures_dir: Path):
    sample_file = fixtures_dir / "greenhouse_sample.json"
    content = sample_file.read_text(encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=content)

    transport = httpx.MockTransport(handler)
    adapter = GreenhouseAdapter(transport=transport)
    jobs = adapter.fetch(["example_corp"])
    assert len(jobs) == 2

    # Job 1: has first_published, location.name "Remote - US", double entity in content, department
    first_raw = jobs[0]
    normalized1 = adapter.normalize(first_raw)
    job1 = Job.model_validate(normalized1)

    assert job1.id == "greenhouse:example_corp:10101"
    assert job1.title == "Backend Software Engineer"
    assert job1.company == "Example Corp"
    assert job1.location == "Remote - US"
    assert job1.remote is True
    assert job1.url == "https://example.com/careers/10101"
    assert job1.department == "Engineering Platform"
    assert job1.posted_at == "2026-11-20T10:00:00Z"
    assert job1.date_kind == "published"
    assert job1.source == "greenhouse"
    assert "We build tools & services" in job1.description
    assert "&amp;" not in job1.description

    # Job 2: first_published null (falls back to updated_at), empty location.name (falls back to offices)
    second_raw = jobs[1]
    normalized2 = adapter.normalize(second_raw)
    job2 = Job.model_validate(normalized2)

    assert job2.id == "greenhouse:example_corp:10102"
    assert job2.title == "Frontend Engineer"
    assert job2.company == "Example Corp"
    assert job2.location == "Boston, MA"
    assert job2.posted_at == "2026-11-22T15:00:00Z"
    assert job2.date_kind == "updated"


def test_greenhouse_first_published_missing_fallback():
    adapter = GreenhouseAdapter()
    # Case 1: first_published missing -> falls back to updated_at with date_kind 'updated'
    raw_updated = {
        "id": 101,
        "_slug": "acme",
        "title": "Engineer",
        "first_published": None,
        "updated_at": "2026-11-20T10:00:00Z",
    }
    norm1 = adapter.normalize(raw_updated)
    assert norm1["posted_at"] == "2026-11-20T10:00:00Z"
    assert norm1["date_kind"] == "updated"

    # Case 2: both first_published and updated_at missing -> posted_at=None, date_kind=None
    raw_none = {
        "id": 102,
        "_slug": "acme",
        "title": "Engineer",
        "first_published": "",
        "updated_at": "",
    }
    norm2 = adapter.normalize(raw_none)
    assert norm2["posted_at"] is None
    assert norm2["date_kind"] is None


def test_greenhouse_empty_location_name_fallback_to_offices():
    adapter = GreenhouseAdapter()

    # Case 1: location.name empty, office has location string
    raw1 = {
        "id": 201,
        "_slug": "acme",
        "title": "Dev",
        "location": {"name": ""},
        "offices": [
            {"name": "HQ", "location": "London, UK"},
            {"name": "Remote Hub", "location": "Berlin, Germany"},
        ],
    }
    norm1 = adapter.normalize(raw1)
    assert norm1["location"] == "London, UK"

    # Case 2: offices[].location is null/empty, fallback to offices[].name
    raw2 = {
        "id": 202,
        "_slug": "acme",
        "title": "Dev",
        "location": None,
        "offices": [
            {"name": "San Francisco Headquarters", "location": None},
        ],
    }
    norm2 = adapter.normalize(raw2)
    assert norm2["location"] == "San Francisco Headquarters"

    # Case 3: offices list empty
    raw3 = {
        "id": 203,
        "_slug": "acme",
        "title": "Dev",
        "location": None,
        "offices": [],
    }
    norm3 = adapter.normalize(raw3)
    assert norm3["location"] is None


def test_greenhouse_404_skipped_other_companies_fetched(fixtures_dir: Path):
    sample_file = fixtures_dir / "greenhouse_sample.json"
    example_content = sample_file.read_text(encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        if "bad_slug" in str(request.url):
            return httpx.Response(404, text="Not Found")
        return httpx.Response(200, text=example_content)

    transport = httpx.MockTransport(handler)
    adapter = GreenhouseAdapter(transport=transport)
    jobs = adapter.fetch(["bad_slug", "example_corp"])

    # bad_slug skipped, example_corp jobs returned
    assert len(jobs) >= 1
    assert all(j["_slug"] == "example_corp" for j in jobs)


def test_greenhouse_429_then_200_retry():
    call_count = 0
    fake_sleep = FakeSleep()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return httpx.Response(429, headers={"Retry-After": "3"}, text="Too Many Requests")
        return httpx.Response(200, json={"jobs": [{"id": 301, "title": "SRE"}]})

    transport = httpx.MockTransport(handler)
    adapter = GreenhouseAdapter(transport=transport, sleep=fake_sleep)
    jobs = adapter.fetch(["acme"])

    assert len(jobs) == 1
    assert jobs[0]["id"] == 301
    assert call_count == 2
    assert 3.0 in fake_sleep.calls


def test_greenhouse_repeated_500_skipped():
    call_count = 0
    fake_sleep = FakeSleep()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(500, text="Internal Server Error")

    transport = httpx.MockTransport(handler)
    adapter = GreenhouseAdapter(transport=transport, sleep=fake_sleep)
    # Must not raise an exception, returns empty list
    jobs = adapter.fetch(["acme"])

    assert jobs == []
    # 1 initial attempt + 3 retries = 4 attempts
    assert call_count == 4
    # Exponential backoff calls: 1.0, 2.0, 4.0
    assert fake_sleep.calls == [1.0, 2.0, 4.0]


def test_greenhouse_transport_error_retry():
    call_count = 0
    fake_sleep = FakeSleep()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise httpx.ConnectError("Connection failed")
        return httpx.Response(200, json={"jobs": [{"id": 401, "title": "DevOps"}]})

    transport = httpx.MockTransport(handler)
    adapter = GreenhouseAdapter(transport=transport, sleep=fake_sleep)
    jobs = adapter.fetch(["acme"])

    assert len(jobs) == 1
    assert jobs[0]["id"] == 401
    assert call_count == 2
    assert fake_sleep.calls == [1.0]


def test_greenhouse_malformed_json_body(temp_db: Database):
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(200, text="NOT_VALID_JSON")

    transport = httpx.MockTransport(handler)
    adapter = GreenhouseAdapter(db=temp_db, transport=transport)
    jobs = adapter.fetch(["acme"])

    # Malformed body skipped and NOT cached
    assert jobs == []
    cached = temp_db.get_http_cache("https://boards-api.greenhouse.io/v1/boards/acme/jobs?content=true")
    assert cached is None


def test_greenhouse_cache_hit_no_http_no_sleep(temp_db: Database):
    url = "https://boards-api.greenhouse.io/v1/boards/acme/jobs?content=true"
    cached_payload = json.dumps({"jobs": [{"id": 501, "title": "Cached Job"}]})
    temp_db.set_http_cache(url, 200, cached_payload)

    def fail_handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("HTTP request should not be made on cache hit")

    fake_sleep = FakeSleep()
    transport = httpx.MockTransport(fail_handler)
    adapter = GreenhouseAdapter(db=temp_db, transport=transport, sleep=fake_sleep)
    jobs = adapter.fetch(["acme"])

    assert len(jobs) == 1
    assert jobs[0]["id"] == 501
    assert fake_sleep.call_count == 0


def test_greenhouse_use_cache_false(temp_db: Database):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"jobs": [{"id": 601, "title": "No-Cache Job"}]})

    transport = httpx.MockTransport(handler)
    adapter = GreenhouseAdapter(db=temp_db, transport=transport, use_cache=False)
    jobs = adapter.fetch(["acme"])

    assert len(jobs) == 1
    url = "https://boards-api.greenhouse.io/v1/boards/acme/jobs?content=true"
    assert temp_db.get_http_cache(url) is None


def test_greenhouse_invalid_slugs():
    requested_urls: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(200, json={"jobs": []})

    transport = httpx.MockTransport(handler)
    adapter = GreenhouseAdapter(transport=transport)
    adapter.fetch(["foo/bar", "a?b", "../x", " valid_company "])

    # Only "valid_company" must receive an HTTP request
    assert len(requested_urls) == 1
    assert "valid_company" in requested_urls[0]
    assert "foo" not in requested_urls[0]


def test_greenhouse_slug_case_preserved():
    requested_urls: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(200, json={"jobs": [{"id": 701, "title": "Case Test"}]})

    transport = httpx.MockTransport(handler)
    adapter = GreenhouseAdapter(transport=transport)
    jobs = adapter.fetch(["Example-Slug"])

    assert len(requested_urls) == 1
    assert "Example-Slug" in requested_urls[0]
    norm = adapter.normalize(jobs[0])
    assert norm["id"] == "greenhouse:Example-Slug:701"


def test_greenhouse_escaped_html_content():
    adapter = GreenhouseAdapter()
    raw = {
        "id": 801,
        "_slug": "test",
        "title": "Engineer",
        "content": "&lt;h2&gt;Who we are&lt;/h2&gt;&lt;p&gt;About &amp;amp; Co&lt;/p&gt;",
    }
    norm = adapter.normalize(raw)
    assert "&lt;" not in norm["description"]
    assert "&amp;" not in norm["description"]
    assert "Who we are" in norm["description"]
    assert "About & Co" in norm["description"]


def test_greenhouse_remote_detection():
    adapter = GreenhouseAdapter()

    # Remote - US -> True
    j1 = adapter.normalize({"id": 1, "title": "Engineer", "location": {"name": "Remote - US"}})
    assert j1["remote"] is True

    # Remotely sourced -> None (not True)
    j2 = adapter.normalize({"id": 2, "title": "Remotely sourced developer", "location": {"name": "Chicago, IL"}})
    assert j2["remote"] is None

    # Hybrid -> None
    j3 = adapter.normalize({"id": 3, "title": "Hybrid Software Engineer", "location": {"name": "Remote / New York"}})
    assert j3["remote"] is None

    # On-site -> False
    j4 = adapter.normalize({"id": 4, "title": "Engineer", "location": {"name": "On-site, Boston"}})
    assert j4["remote"] is False


def test_greenhouse_throttling_sleep():
    fake_sleep = FakeSleep()

    def handler(request: httpx.Request) -> httpx.Response:
        if "failco" in str(request.url):
            return httpx.Response(404, text="Not Found")
        return httpx.Response(200, json={"jobs": [{"id": 901}]})

    transport = httpx.MockTransport(handler)
    adapter = GreenhouseAdapter(transport=transport, sleep=fake_sleep, rate_limit_delay=0.5)
    adapter.fetch(["failco", "goodco"])

    # Sleep should be called before the real request for "goodco" after "failco" failed
    assert fake_sleep.call_count == 1
    assert fake_sleep.calls == [0.5]


def test_lever_normalize(sample_dir: Path):
    sample_file = sample_dir / "lever_sample.json"
    data = json.loads(sample_file.read_text(encoding="utf-8"))
    raw_job = data[0]
    raw_job["_company"] = "postman"

    adapter = LeverAdapter()
    normalized = adapter.normalize(raw_job)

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
    assert job.source == "lever"


def test_lever_fetch_with_cache(sample_dir: Path, temp_db: Database):
    sample_file = sample_dir / "lever_sample.json"
    content = sample_file.read_text(encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=content)

    transport = httpx.MockTransport(handler)
    adapter = LeverAdapter(db=temp_db, rate_limit_delay=0.0)

    # Use patch for lever fetch
    from unittest.mock import MagicMock, patch
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.text = content
    mock_resp.json.return_value = json.loads(content)

    with patch.object(httpx.Client, "get", return_value=mock_resp) as mock_get:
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
    assert "JobMatcher/0.1.0 (+https://github.com/sihela/local-job-matcher)" in greenhouse_terms.read_text(encoding="utf-8")
    assert "JobMatcher/0.1.0 (+https://github.com/sihela/local-job-matcher)" in lever_terms.read_text(encoding="utf-8")


def test_user_agent_string():
    expected_ua = "JobMatcher/0.1.0 (+https://github.com/sihela/local-job-matcher)"
    assert DEFAULT_USER_AGENT == expected_ua
    assert GreenhouseAdapter().user_agent == expected_ua
    assert LeverAdapter().user_agent == expected_ua
