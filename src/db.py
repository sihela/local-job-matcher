"""SQLite database interface for caching HTTP requests, raw jobs, and LLM scoring."""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("jobmatcher.db")


class Database:
    """Manages SQLite cache for HTTP requests, raw jobs, and LLM scores."""

    def __init__(self, db_path: str | Path = "jobmatcher.db"):
        self.db_path = Path(db_path)
        # Ensure parent directory exists if nested
        if self.db_path.parent != Path("."):
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        # Enable WAL mode for better concurrency and performance
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    def init_schema(self) -> None:
        """Create necessary tables and indexes if they do not exist."""
        with self._get_connection() as conn:
            # 1. HTTP Request Cache
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS http_cache (
                    url TEXT PRIMARY KEY,
                    status_code INTEGER NOT NULL,
                    response_text TEXT NOT NULL,
                    cached_at TEXT NOT NULL
                );
                """
            )

            # 2. Raw Normalized Jobs Table
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    company TEXT NOT NULL,
                    title TEXT NOT NULL,
                    location TEXT,
                    remote INTEGER,  -- 1 for True, 0 for False, NULL for unknown
                    description TEXT NOT NULL,
                    url TEXT NOT NULL,
                    posted_at TEXT,
                    fetched_at TEXT NOT NULL
                );
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_posted_at ON jobs(posted_at);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_company ON jobs(company);")

            # 3. LLM Scores Cache (Keyed by job_id and profile_hash)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_scores (
                    job_id TEXT NOT NULL,
                    profile_hash TEXT NOT NULL,
                    score INTEGER NOT NULL,
                    matched_skills TEXT NOT NULL,  -- JSON string list
                    missing_skills TEXT NOT NULL,  -- JSON string list
                    reason TEXT NOT NULL,
                    scored_at TEXT NOT NULL,
                    PRIMARY KEY (job_id, profile_hash)
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_llm_scores_profile ON llm_scores(profile_hash);"
            )
            conn.commit()

    # --- HTTP Cache Operations ---

    def get_http_cache(self, url: str, max_age_seconds: Optional[int] = None) -> Optional[str]:
        """Retrieve cached HTTP response body if within max_age_seconds."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT response_text, cached_at FROM http_cache WHERE url = ?", (url,)
            )
            row = cursor.fetchone()
            if not row:
                return None

            if max_age_seconds is not None:
                cached_at = datetime.fromisoformat(row["cached_at"])
                age = (datetime.now(timezone.utc) - cached_at).total_seconds()
                if age > max_age_seconds:
                    return None

            return row["response_text"]

    def set_http_cache(self, url: str, status_code: int, response_text: str) -> None:
        """Store or update HTTP response in cache."""
        now = datetime.now(timezone.utc).isoformat()
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO http_cache (url, status_code, response_text, cached_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(url) DO UPDATE SET
                    status_code = excluded.status_code,
                    response_text = excluded.response_text,
                    cached_at = excluded.cached_at;
                """,
                (url, status_code, response_text, now),
            )
            conn.commit()

    # --- Job Cache Operations ---

    def save_jobs(self, jobs: List[Dict[str, Any]]) -> int:
        """Insert or replace normalized jobs in SQLite."""
        now = datetime.now(timezone.utc).isoformat()
        saved_count = 0
        with self._get_connection() as conn:
            for job in jobs:
                remote_val = None
                if job.get("remote") is not None:
                    remote_val = 1 if job["remote"] else 0

                conn.execute(
                    """
                    INSERT INTO jobs (id, source, company, title, location, remote, description, url, posted_at, fetched_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        source = excluded.source,
                        company = excluded.company,
                        title = excluded.title,
                        location = excluded.location,
                        remote = excluded.remote,
                        description = excluded.description,
                        url = excluded.url,
                        posted_at = excluded.posted_at,
                        fetched_at = excluded.fetched_at;
                    """,
                    (
                        job["id"],
                        job["source"],
                        job["company"],
                        job["title"],
                        job.get("location"),
                        remote_val,
                        job.get("description", ""),
                        job["url"],
                        job.get("posted_at"),
                        now,
                    ),
                )
                saved_count += 1
            conn.commit()
        return saved_count

    # --- LLM Score Cache Operations ---

    def get_score(self, job_id: str, profile_hash: str) -> Optional[Dict[str, Any]]:
        """Retrieve cached LLM score for a specific job and profile hash."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT score, matched_skills, missing_skills, reason, scored_at
                FROM llm_scores
                WHERE job_id = ? AND profile_hash = ?;
                """,
                (job_id, profile_hash),
            )
            row = cursor.fetchone()
            if not row:
                return None

            return {
                "score": row["score"],
                "matched_skills": json.loads(row["matched_skills"]),
                "missing_skills": json.loads(row["missing_skills"]),
                "reason": row["reason"],
                "scored_at": row["scored_at"],
            }

    def save_score(
        self,
        job_id: str,
        profile_hash: str,
        score: int,
        matched_skills: List[str],
        missing_skills: List[str],
        reason: str,
    ) -> None:
        """Store or update LLM score result."""
        now = datetime.now(timezone.utc).isoformat()
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO llm_scores (job_id, profile_hash, score, matched_skills, missing_skills, reason, scored_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id, profile_hash) DO UPDATE SET
                    score = excluded.score,
                    matched_skills = excluded.matched_skills,
                    missing_skills = excluded.missing_skills,
                    reason = excluded.reason,
                    scored_at = excluded.scored_at;
                """,
                (
                    job_id,
                    profile_hash,
                    score,
                    json.dumps(matched_skills),
                    json.dumps(missing_skills),
                    reason,
                    now,
                ),
            )
            conn.commit()
