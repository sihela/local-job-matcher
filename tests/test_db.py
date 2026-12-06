"""Tests for SQLite database caching operations and schema migration."""

import json
from pathlib import Path
import sqlite3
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
    settings_hash = "settings001"

    assert (
        temp_db.get_score(source, job_id, profile_hash, model, prompt_version, settings_hash)
        is None
    )

    temp_db.save_score(
        source=source,
        job_id=job_id,
        profile_hash=profile_hash,
        model=model,
        prompt_version=prompt_version,
        settings_hash=settings_hash,
        score=88,
        matched_skills=["Python", "Kubernetes"],
        missing_skills=["Go"],
        reason="Strong match for backend python stack.",
        sub_ratings={"skills_match": 9.0, "seniority_match": 8.0, "location_ok": True},
    )

    result = temp_db.get_score(source, job_id, profile_hash, model, prompt_version, settings_hash)
    assert result is not None
    assert result["score"] == 88
    assert result["matched_skills"] == ["Python", "Kubernetes"]
    assert result["missing_skills"] == ["Go"]
    assert "Strong match" in result["reason"]
    assert result["sub_ratings"]["skills_match"] == 9.0

    # Different settings_hash must miss
    assert (
        temp_db.get_score(source, job_id, profile_hash, model, prompt_version, "different_hash")
        is None
    )


def test_legacy_llm_scores_migration_ignores_old_rows_and_preserves_db(tmp_path: Path):
    db_file = tmp_path / "legacy_cache.db"

    # Build an old-format DB (no settings_hash column in llm_scores, 5-column PK)
    with sqlite3.connect(db_file) as conn:
        conn.execute(
            """
            CREATE TABLE http_cache (
                url TEXT PRIMARY KEY,
                status_code INTEGER NOT NULL,
                response_text TEXT NOT NULL,
                cached_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            "INSERT INTO http_cache (url, status_code, response_text, cached_at) VALUES (?, ?, ?, ?);",
            ("https://example.com/jobs.json", 200, '{"jobs": []}', "2026-12-01T00:00:00+00:00"),
        )
        conn.execute(
            """
            CREATE TABLE llm_scores (
                source TEXT NOT NULL,
                job_id TEXT NOT NULL,
                profile_hash TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt_version TEXT NOT NULL,
                score INTEGER NOT NULL,
                sub_ratings TEXT,
                matched_skills TEXT NOT NULL,
                missing_skills TEXT NOT NULL,
                reason TEXT NOT NULL,
                scored_at TEXT NOT NULL,
                PRIMARY KEY (source, job_id, profile_hash, model, prompt_version)
            );
            """
        )
        conn.execute(
            """
            INSERT INTO llm_scores (
                source, job_id, profile_hash, model, prompt_version,
                score, sub_ratings, matched_skills, missing_skills, reason, scored_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                "greenhouse",
                "gh-legacy-1",
                "prof-hash",
                "qwen2.5:3b",
                "v2abc",
                75,
                json.dumps({"skills_match": "high", "seniority_match": "medium", "location_ok": "high"}),
                json.dumps(["Python"]),
                json.dumps([]),
                "Old cached row without settings_hash",
                "2026-12-01T00:00:00+00:00",
            ),
        )
        conn.commit()

    # Opening Database must migrate without deleting the file or crashing
    db = Database(db_file)
    assert db_file.exists()
    assert db.get_http_cache("https://example.com/jobs.json") == '{"jobs": []}'

    # Old-format row must be ignored for both empty and real settings_hash lookups
    assert db.get_score("greenhouse", "gh-legacy-1", "prof-hash", "qwen2.5:3b", "v2abc", "realhash123") is None
    assert db.get_score("greenhouse", "gh-legacy-1", "prof-hash", "qwen2.5:3b", "v2abc", "") is None

    # Saving new row with settings_hash for same 5-tuple key works cleanly
    db.save_score(
        source="greenhouse",
        job_id="gh-legacy-1",
        profile_hash="prof-hash",
        model="qwen2.5:3b",
        prompt_version="v2abc",
        settings_hash="realhash123",
        score=88,
        matched_skills=["Python"],
        missing_skills=[],
        reason="Fresh score with settings_hash",
    )
    loaded = db.get_score("greenhouse", "gh-legacy-1", "prof-hash", "qwen2.5:3b", "v2abc", "realhash123")
    assert loaded is not None
    assert loaded["score"] == 88
    assert loaded["reason"] == "Fresh score with settings_hash"
