"""SQLite database interface for caching HTTP requests, raw jobs, embeddings, and LLM scoring."""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

logger = logging.getLogger("jobmatcher.db")

LEGACY_SETTINGS_HASH = "__legacy_no_settings__"


class Database:
    """Manages SQLite cache for HTTP requests, raw jobs, embeddings, and LLM scores."""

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

            # 3. Job Embeddings Cache (Keyed by job_id and model_name)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS job_embeddings (
                    job_id TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (job_id, model_name)
                );
                """
            )

            # 4. LLM Scores Cache
            # Keyed by (source, job_id, profile_hash, model, prompt_version, settings_hash)
            llm_scores_ddl = """
                CREATE TABLE IF NOT EXISTS llm_scores (
                    source TEXT NOT NULL,
                    job_id TEXT NOT NULL,
                    profile_hash TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    settings_hash TEXT NOT NULL DEFAULT '',
                    score INTEGER NOT NULL,
                    sub_ratings TEXT,              -- JSON string
                    matched_skills TEXT NOT NULL,   -- JSON string list
                    missing_skills TEXT NOT NULL,   -- JSON string list
                    reason TEXT NOT NULL,
                    evidence TEXT NOT NULL DEFAULT '',
                    dropped_skills_count INTEGER NOT NULL DEFAULT 0,
                    scored_at TEXT NOT NULL,
                    PRIMARY KEY (source, job_id, profile_hash, model, prompt_version, settings_hash)
                );
            """
            existing_table = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='llm_scores';"
            ).fetchone()

            if not existing_table:
                conn.execute(llm_scores_ddl)
            else:
                existing_cols = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(llm_scores);").fetchall()
                }
                if "settings_hash" not in existing_cols:
                    # Migrate old-format table without deleting DB; tag old rows so lookups ignore them
                    logger.info("Migrating llm_scores table to include settings_hash in primary key.")
                    conn.execute("ALTER TABLE llm_scores RENAME TO llm_scores_legacy;")
                    conn.execute(llm_scores_ddl)
                    ev_expr = "COALESCE(evidence, '')" if "evidence" in existing_cols else "''"
                    drop_expr = (
                        "COALESCE(dropped_skills_count, 0)"
                        if "dropped_skills_count" in existing_cols
                        else "0"
                    )
                    conn.execute(
                        f"""
                        INSERT INTO llm_scores (
                            source, job_id, profile_hash, model, prompt_version, settings_hash,
                            score, sub_ratings, matched_skills, missing_skills, reason,
                            evidence, dropped_skills_count, scored_at
                        )
                        SELECT
                            source, job_id, profile_hash, model, prompt_version, ?,
                            score, sub_ratings, matched_skills, missing_skills, reason,
                            {ev_expr}, {drop_expr}, scored_at
                        FROM llm_scores_legacy;
                        """,
                        (LEGACY_SETTINGS_HASH,),
                    )
                    conn.execute("DROP TABLE llm_scores_legacy;")

            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_llm_scores_lookup ON llm_scores(source, job_id, profile_hash);"
            )

            # 5. Model Speed Measurements (from check-speed)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS model_speeds (
                    model TEXT PRIMARY KEY,
                    prompt_tok_s REAL NOT NULL,
                    gen_tok_s REAL NOT NULL,
                    seconds_per_job REAL NOT NULL,
                    measured_at TEXT NOT NULL
                );
                """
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

    def get_jobs(self) -> List[Dict[str, Any]]:
        """Retrieve all cached normalized jobs from SQLite."""
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT id, source, company, title, location, remote, description, url, posted_at FROM jobs;"
            ).fetchall()
            result: List[Dict[str, Any]] = []
            for r in rows:
                remote_val: Optional[bool] = None
                if r["remote"] is not None:
                    remote_val = bool(r["remote"])
                result.append(
                    {
                        "id": r["id"],
                        "source": r["source"],
                        "company": r["company"],
                        "title": r["title"],
                        "location": r["location"],
                        "remote": remote_val,
                        "description": r["description"],
                        "url": r["url"],
                        "posted_at": r["posted_at"],
                    }
                )
            return result

    # --- Embeddings Cache Operations ---

    def get_embedding(self, job_id: str, model_name: str) -> Optional[np.ndarray]:
        """Retrieve cached embedding array for a job."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT embedding FROM job_embeddings WHERE job_id = ? AND model_name = ?",
                (job_id, model_name),
            )
            row = cursor.fetchone()
            if not row:
                return None
            return np.frombuffer(row["embedding"], dtype=np.float32)

    def save_embedding(self, job_id: str, model_name: str, embedding: np.ndarray) -> None:
        """Save a single job embedding in SQLite."""
        blob = embedding.astype(np.float32).tobytes()
        now = datetime.now(timezone.utc).isoformat()
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO job_embeddings (job_id, model_name, embedding, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(job_id, model_name) DO UPDATE SET
                    embedding = excluded.embedding,
                    created_at = excluded.created_at;
                """,
                (job_id, model_name, blob, now),
            )
            conn.commit()

    def get_embeddings_batch(
        self, job_ids: List[str], model_name: str
    ) -> Dict[str, np.ndarray]:
        """Retrieve embeddings for multiple job IDs at once."""
        if not job_ids:
            return {}
        result: Dict[str, np.ndarray] = {}
        with self._get_connection() as conn:
            chunk_size = 500
            for i in range(0, len(job_ids), chunk_size):
                chunk = job_ids[i : i + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                query = f"""
                    SELECT job_id, embedding
                    FROM job_embeddings
                    WHERE model_name = ? AND job_id IN ({placeholders})
                """
                cursor = conn.execute(query, [model_name] + chunk)
                for row in cursor.fetchall():
                    result[row["job_id"]] = np.frombuffer(row["embedding"], dtype=np.float32)
        return result

    def save_embeddings_batch(
        self, items: List[Tuple[str, str, np.ndarray]]
    ) -> None:
        """Save multiple job embeddings at once. items: list of (job_id, model_name, embedding)."""
        if not items:
            return
        now = datetime.now(timezone.utc).isoformat()
        with self._get_connection() as conn:
            conn.executemany(
                """
                INSERT INTO job_embeddings (job_id, model_name, embedding, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(job_id, model_name) DO UPDATE SET
                    embedding = excluded.embedding,
                    created_at = excluded.created_at;
                """,
                [
                    (job_id, model_name, emb.astype(np.float32).tobytes(), now)
                    for job_id, model_name, emb in items
                ],
            )
            conn.commit()

    # --- LLM Score Cache Operations ---

    def get_score(
        self,
        source: str,
        job_id: str,
        profile_hash: str,
        model: str,
        prompt_version: str,
        settings_hash: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Retrieve cached LLM score for (source, job_id, profile_hash, model, prompt_version, settings_hash)."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT score, sub_ratings, matched_skills, missing_skills, reason,
                       evidence, dropped_skills_count, scored_at
                FROM llm_scores
                WHERE source = ? AND job_id = ? AND profile_hash = ?
                  AND model = ? AND prompt_version = ? AND settings_hash = ?;
                """,
                (source, job_id, profile_hash, model, prompt_version, settings_hash),
            )
            row = cursor.fetchone()
            if not row:
                return None

            sub_ratings = None
            if row["sub_ratings"]:
                try:
                    sub_ratings = json.loads(row["sub_ratings"])
                except Exception:
                    sub_ratings = None

            return {
                "score": row["score"],
                "sub_ratings": sub_ratings,
                "matched_skills": json.loads(row["matched_skills"]),
                "missing_skills": json.loads(row["missing_skills"]),
                "reason": row["reason"],
                "evidence": row["evidence"] or "",
                "dropped_skills_count": int(row["dropped_skills_count"] or 0),
                "scored_at": row["scored_at"],
            }

    def save_score(
        self,
        source: str,
        job_id: str,
        profile_hash: str,
        model: str,
        prompt_version: str,
        score: int,
        matched_skills: List[str],
        missing_skills: List[str],
        reason: str,
        sub_ratings: Optional[Dict[str, Any]] = None,
        evidence: str = "",
        dropped_skills_count: int = 0,
        settings_hash: str = "",
    ) -> None:
        """Store or update LLM score result. Never call on failed runs."""
        now = datetime.now(timezone.utc).isoformat()
        sub_ratings_json = json.dumps(sub_ratings) if sub_ratings else None
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO llm_scores (
                    source, job_id, profile_hash, model, prompt_version, settings_hash,
                    score, sub_ratings, matched_skills, missing_skills, reason,
                    evidence, dropped_skills_count, scored_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source, job_id, profile_hash, model, prompt_version, settings_hash) DO UPDATE SET
                    score = excluded.score,
                    sub_ratings = excluded.sub_ratings,
                    matched_skills = excluded.matched_skills,
                    missing_skills = excluded.missing_skills,
                    reason = excluded.reason,
                    evidence = excluded.evidence,
                    dropped_skills_count = excluded.dropped_skills_count,
                    scored_at = excluded.scored_at;
                """,
                (
                    source,
                    job_id,
                    profile_hash,
                    model,
                    prompt_version,
                    settings_hash,
                    score,
                    sub_ratings_json,
                    json.dumps(matched_skills),
                    json.dumps(missing_skills),
                    reason,
                    evidence,
                    int(dropped_skills_count),
                    now,
                ),
            )
            conn.commit()

    # --- Model Speed Cache Operations ---

    def save_model_speed(
        self,
        model: str,
        prompt_tok_s: float,
        gen_tok_s: float,
        seconds_per_job: float,
    ) -> None:
        """Store measured speed metrics from check-speed."""
        now = datetime.now(timezone.utc).isoformat()
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO model_speeds (model, prompt_tok_s, gen_tok_s, seconds_per_job, measured_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(model) DO UPDATE SET
                    prompt_tok_s = excluded.prompt_tok_s,
                    gen_tok_s = excluded.gen_tok_s,
                    seconds_per_job = excluded.seconds_per_job,
                    measured_at = excluded.measured_at;
                """,
                (model, float(prompt_tok_s), float(gen_tok_s), float(seconds_per_job), now),
            )
            conn.commit()

    def get_model_speed(self, model: str) -> Optional[Dict[str, Any]]:
        """Retrieve measured speed metrics for a model if available."""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT model, prompt_tok_s, gen_tok_s, seconds_per_job, measured_at FROM model_speeds WHERE model = ?;",
                (model,),
            ).fetchone()
            if not row:
                return None
            return {
                "model": row["model"],
                "prompt_tok_s": float(row["prompt_tok_s"]),
                "gen_tok_s": float(row["gen_tok_s"]),
                "seconds_per_job": float(row["seconds_per_job"]),
                "measured_at": row["measured_at"],
            }
