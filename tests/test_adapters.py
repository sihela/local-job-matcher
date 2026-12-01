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


def test_clean_html_unescaped_mode():
    raw = "<p>Latency &lt; 10ms and literal &lt;tag&gt; &amp; uptime &gt; 99%</p><ul><li>Max &lt; 5</li></ul>"
    cleaned = clean_html(raw, escaped=False)
    assert "Latency < 10ms and literal <tag> & uptime > 99%" in cleaned
    assert "- Max < 5" in cleaned
    assert "<p>" not in cleaned
    assert "<ul>" not in cleaned


def test_lever_200_normalized_correctly(fixtures_dir: Path):
    sample_file = fixtures_dir / "lever_sample.json"
    content = sample_file.read_text(encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=content)

    transport = httpx.MockTransport(handler)
    adapter = LeverAdapter(transport=transport)
    jobs = adapter.fetch(["example-corp"])
    assert len(jobs) == 4

    # Posting 1: remote, createdAt present, lists with literal &lt;, department present
    job1 = Job.model_validate(adapter.normalize(jobs[0]))
    assert job1.id == "lever:example-corp:11111111-1111-4111-8111-111111111111"
    assert job1.title == "Senior Backend Engineer"
    assert job1.company == "example-corp"
    assert job1.location == "San Francisco, CA"
    assert job1.department == "Engineering"
    assert job1.remote is True
    assert job1.url == "https://jobs.lever.co/example-corp/11111111-1111-4111-8111-111111111111"
    assert job1.posted_at is not None
    assert job1.date_kind == "created"
    assert job1.source == "lever"
    assert "Responsibilities:" in job1.description
    assert "Design APIs and services with latency < 50ms" in job1.description
    assert "Example Corp is an equal opportunity employer." in job1.description
    assert "<ul>" not in job1.description

    # Posting 2: on-site, empty location -> allLocations, empty department -> team, no createdAt, HTML description fallback
    job2 = Job.model_validate(adapter.normalize(jobs[1]))
    assert job2.id == "lever:example-corp:22222222-2222-4222-8222-222222222222"
    assert job2.location == "Austin, TX"
    assert job2.department == "Infrastructure"
    assert job2.remote is False
    assert job2.posted_at is None
    assert job2.date_kind is None
    assert "Build reliable cloud infrastructure at Example Corp." in job2.description
    assert "Requirements:" in job2.description

    # Posting 3: hybrid -> remote is None, createdAt present
    job3 = Job.model_validate(adapter.normalize(jobs[2]))
    assert job3.remote is None
    assert job3.date_kind == "created"
    assert job3.posted_at is not None

    # Posting 4: unspecified with "Remote" in title -> falls back to regex -> True
    job4 = Job.model_validate(adapter.normalize(jobs[3]))
    assert job4.remote is True
    assert job4.posted_at is None
    assert job4.date_kind is None


def test_lever_workplace_type_and_fallback():
    adapter = LeverAdapter()

    # Explicit workplaceType values take precedence over text
    assert adapter.normalize({"id": "1", "text": "Engineer", "workplaceType": "remote"})["remote"] is True
    assert adapter.normalize({"id": "2", "text": "Remote Engineer", "workplaceType": "on-site"})["remote"] is False
    assert adapter.normalize({"id": "3", "text": "Remote Engineer", "workplaceType": "hybrid"})["remote"] is None

    # Unspecified or missing falls back to title/location regex
    assert adapter.normalize({"id": "4", "text": "Engineer (Remote)", "workplaceType": "unspecified"})["remote"] is True
    assert adapter.normalize({"id": "5", "text": "Hybrid Engineer", "workplaceType": "unspecified"})["remote"] is None
    assert adapter.normalize({"id": "6", "text": "Engineer", "categories": {"location": "On-site Boston"}, "workplaceType": "unspecified"})["remote"] is False
    assert adapter.normalize({"id": "7", "text": "Remotely sourced engineer"})["remote"] is None


def test_lever_location_fallback_all_locations():
    adapter = LeverAdapter()

    norm1 = adapter.normalize({
        "id": "loc1",
        "text": "Dev",
        "categories": {"location": "  ", "allLocations": ["", "Berlin, Germany", "Remote"]},
    })
    assert norm1["location"] == "Berlin, Germany"

    norm2 = adapter.normalize({
        "id": "loc2",
        "text": "Dev",
        "categories": {"location": None, "allLocations": []},
    })
    assert norm2["location"] is None


def test_lever_description_dedup_and_url_fallback():
    adapter = LeverAdapter()

    norm = adapter.normalize({
        "id": "d1",
        "text": "Engineer",
        "descriptionPlain": "Intro text.\n\nEqual opportunity.",
        "lists": [
            {"text": "Tasks", "content": "<ul><li>Build things</li></ul>"},
            {"text": "Duplicate", "content": "<p>Intro text.</p>"},
        ],
        "additionalPlain": "Equal opportunity.",
        "hostedUrl": "",
        "applyUrl": "https://jobs.lever.co/example-corp/d1/apply",
    })
    assert norm["url"] == "https://jobs.lever.co/example-corp/d1/apply"
    assert norm["description"].count("Equal opportunity.") == 1
    assert norm["description"].count("Intro text.") == 1
    assert "Tasks:\n- Build things" in norm["description"]


def test_lever_pagination_two_pages_merged():
    requested_urls: List[str] = []
    fake_sleep = FakeSleep()

    page0 = [{"id": f"id-{i}", "text": f"Role {i}"} for i in range(100)]
    page1 = [{"id": f"id-{i}", "text": f"Role {i}"} for i in range(100, 102)]

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requested_urls.append(url)
        if "skip=0&" in url:
            return httpx.Response(200, json=page0)
        if "skip=100&" in url:
            return httpx.Response(200, json=page1)
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    adapter = LeverAdapter(transport=transport, sleep=fake_sleep, rate_limit_delay=0.5)
    jobs = adapter.fetch(["example-corp"])

    assert len(jobs) == 102
    assert len(requested_urls) == 2
    assert "skip=0&limit=100" in requested_urls[0]
    assert "skip=100&limit=100" in requested_urls[1]
    assert fake_sleep.calls == [0.5]


def test_lever_pagination_ignores_skip_stops():
    requested_urls: List[str] = []
    same_page = [{"id": f"same-{i}", "text": f"Role {i}"} for i in range(100)]

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(200, json=same_page)

    transport = httpx.MockTransport(handler)
    adapter = LeverAdapter(transport=transport, rate_limit_delay=0.0)
    jobs = adapter.fetch(["example-corp"])

    # Stops after page 1 adds no new IDs
    assert len(requested_urls) == 2
    assert len(jobs) == 100


def test_lever_pagination_50_page_cap(caplog):
    requested_urls: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requested_urls.append(url)
        page_idx = len(requested_urls) - 1
        items = [{"id": f"p{page_idx}-{i}", "text": "Role"} for i in range(100)]
        return httpx.Response(200, json=items)

    transport = httpx.MockTransport(handler)
    adapter = LeverAdapter(transport=transport, rate_limit_delay=0.0)
    jobs = adapter.fetch(["example-corp"])

    assert len(requested_urls) == 50
    assert len(jobs) == 5000
    assert "50-page cap" in caplog.text


def test_lever_failed_later_page_keeps_earlier_pages(temp_db: Database):
    page0 = [{"id": f"id-{i}", "text": f"Role {i}"} for i in range(100)]
    fake_sleep = FakeSleep()

    def handler(request: httpx.Request) -> httpx.Response:
        if "skip=0&" in str(request.url):
            return httpx.Response(200, json=page0)
        return httpx.Response(500, text="Server Error")

    transport = httpx.MockTransport(handler)
    adapter = LeverAdapter(db=temp_db, transport=transport, sleep=fake_sleep, rate_limit_delay=0.0)
    jobs = adapter.fetch(["example-corp"])

    assert len(jobs) == 100
    url0 = "https://api.lever.co/v0/postings/example-corp?mode=json&skip=0&limit=100"
    url1 = "https://api.lever.co/v0/postings/example-corp?mode=json&skip=100&limit=100"
    assert temp_db.get_http_cache(url0) is not None
    assert temp_db.get_http_cache(url1) is None


def test_lever_404_skipped_other_companies_fetched(fixtures_dir: Path):
    sample_file = fixtures_dir / "lever_sample.json"
    content = sample_file.read_text(encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        if "bad_slug" in str(request.url):
            return httpx.Response(404, text="Not Found")
        return httpx.Response(200, text=content)

    transport = httpx.MockTransport(handler)
    adapter = LeverAdapter(transport=transport, rate_limit_delay=0.0)
    jobs = adapter.fetch(["bad_slug", "example-corp"])

    assert len(jobs) == 4
    assert all(j["_slug"] == "example-corp" for j in jobs)


def test_lever_429_then_200_retry():
    call_count = 0
    fake_sleep = FakeSleep()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return httpx.Response(429, headers={"Retry-After": "3"}, text="Too Many Requests")
        return httpx.Response(200, json=[{"id": "301", "text": "SRE"}])

    transport = httpx.MockTransport(handler)
    adapter = LeverAdapter(transport=transport, sleep=fake_sleep, rate_limit_delay=0.0)
    jobs = adapter.fetch(["acme"])

    assert len(jobs) == 1
    assert jobs[0]["id"] == "301"
    assert call_count == 2
    assert 3.0 in fake_sleep.calls


def test_lever_repeated_500_skipped():
    call_count = 0
    fake_sleep = FakeSleep()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(500, text="Internal Server Error")

    transport = httpx.MockTransport(handler)
    adapter = LeverAdapter(transport=transport, sleep=fake_sleep, rate_limit_delay=0.0)
    jobs = adapter.fetch(["acme"])

    assert jobs == []
    assert call_count == 4
    assert fake_sleep.calls == [1.0, 2.0, 4.0]


def test_lever_transport_error_retry():
    call_count = 0
    fake_sleep = FakeSleep()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise httpx.ConnectError("Connection failed")
        return httpx.Response(200, json=[{"id": "401", "text": "DevOps"}])

    transport = httpx.MockTransport(handler)
    adapter = LeverAdapter(transport=transport, sleep=fake_sleep, rate_limit_delay=0.0)
    jobs = adapter.fetch(["acme"])

    assert len(jobs) == 1
    assert jobs[0]["id"] == "401"
    assert call_count == 2
    assert fake_sleep.calls == [1.0]


def test_lever_malformed_and_non_list_json_not_cached(temp_db: Database):
    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="NOT_VALID_JSON")

    adapter1 = LeverAdapter(db=temp_db, transport=httpx.MockTransport(bad_json_handler), rate_limit_delay=0.0)
    assert adapter1.fetch(["acme"]) == []
    url = "https://api.lever.co/v0/postings/acme?mode=json&skip=0&limit=100"
    assert temp_db.get_http_cache(url) is None

    def non_list_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"jobs": []})

    adapter2 = LeverAdapter(db=temp_db, transport=httpx.MockTransport(non_list_handler), rate_limit_delay=0.0)
    assert adapter2.fetch(["acme"]) == []
    assert temp_db.get_http_cache(url) is None


def test_lever_cache_hit_no_http_no_sleep(temp_db: Database):
    url = "https://api.lever.co/v0/postings/acme?mode=json&skip=0&limit=100"
    cached_payload = json.dumps([{"id": "501", "text": "Cached Lever Job"}])
    temp_db.set_http_cache(url, 200, cached_payload)

    def fail_handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("HTTP request should not be made on cache hit")

    fake_sleep = FakeSleep()
    adapter = LeverAdapter(db=temp_db, transport=httpx.MockTransport(fail_handler), sleep=fake_sleep)
    jobs = adapter.fetch(["acme"])

    assert len(jobs) == 1
    assert jobs[0]["id"] == "501"
    assert fake_sleep.call_count == 0


def test_lever_use_cache_false(temp_db: Database):
    url = "https://api.lever.co/v0/postings/acme?mode=json&skip=0&limit=100"
    # Pre-populate cache to confirm read is also bypassed
    temp_db.set_http_cache(url, 200, json.dumps([{"id": "stale", "text": "Stale"}]))

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[{"id": "601", "text": "Fresh Job"}])

    adapter = LeverAdapter(
        db=temp_db,
        transport=httpx.MockTransport(handler),
        use_cache=False,
        rate_limit_delay=0.0,
    )
    jobs = adapter.fetch(["acme"])

    assert len(jobs) == 1
    assert jobs[0]["id"] == "601"

    # Also verify write is bypassed for a new slug
    jobs2 = adapter.fetch(["freshco"])
    assert len(jobs2) == 1
    assert temp_db.get_http_cache("https://api.lever.co/v0/postings/freshco?mode=json&skip=0&limit=100") is None


def test_lever_invalid_slugs_and_case_preserved():
    requested_urls: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(200, json=[{"id": "701", "text": "Case Test"}])

    adapter = LeverAdapter(transport=httpx.MockTransport(handler), rate_limit_delay=0.0)
    jobs = adapter.fetch(["foo/bar", "a?b", "../x", "", " Example-Corp ", "Example-Corp"])

    assert len(requested_urls) == 1
    assert "/Example-Corp?" in requested_urls[0]
    norm = adapter.normalize(jobs[0])
    assert norm["id"] == "lever:Example-Corp:701"
    assert norm["company"] == "Example-Corp"


def test_lever_created_at_and_report_integration(tmp_path: Path):
    from datetime import datetime, timezone
    from src.models import CVProfile
    from src.pipeline.filters import filter_by_age
    from src.report.generator import FunnelStats, generate_markdown_report

    adapter = LeverAdapter()

    # Valid createdAt (int) -> UTC ISO and date_kind="created"
    norm_valid = adapter.normalize({
        "id": "c1",
        "text": "Role With Date",
        "_slug": "example-corp",
        "hostedUrl": "https://jobs.lever.co/example-corp/c1",
        "createdAt": 1764158400000,  # 2025-11-26T12:00:00+00:00
    })
    assert norm_valid["date_kind"] == "created"
    assert norm_valid["posted_at"] == "2025-11-26T12:00:00+00:00"

    # Bool createdAt must be ignored
    norm_bool = adapter.normalize({
        "id": "c2",
        "text": "Role Bool Date",
        "_slug": "example-corp",
        "hostedUrl": "https://jobs.lever.co/example-corp/c2",
        "createdAt": True,
    })
    assert norm_bool["posted_at"] is None
    assert norm_bool["date_kind"] is None

    # Missing createdAt -> posted_at=None, date_kind=None, shows "date unknown" in report
    norm_missing = adapter.normalize({
        "id": "c3",
        "text": "Role No Date",
        "_slug": "example-corp",
        "hostedUrl": "https://jobs.lever.co/example-corp/c3",
    })
    assert norm_missing["posted_at"] is None
    assert norm_missing["date_kind"] is None

    jobs = [
        Job.model_validate(norm_valid).model_copy(update={"llm_score": 90}),
        Job.model_validate(norm_missing).model_copy(update={"llm_score": 80}),
    ]
    now = datetime(2025, 11, 29, 12, 0, 0, tzinfo=timezone.utc)
    filtered = filter_by_age(jobs, max_age_days=14, now=now)
    assert len(filtered) == 2
    assert filtered[1].date_unknown is True

    report_path = generate_markdown_report(
        jobs=filtered,
        profile=CVProfile(target_titles=["Dev"], skills=["Python"]),
        model_name="test-model",
        funnel=FunnelStats(total_fetched=2, passed_filters=2, top_ranked=2, successfully_scored=2),
        output_dir=tmp_path,
        timestamp=now,
    )
    report_text = report_path.read_text(encoding="utf-8")
    assert "created 3 days ago" in report_text
    assert "date unknown" in report_text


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
