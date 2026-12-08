"""SQLite database interface for caching HTTP requests, raw jobs, embeddings, ranked runs, and LLM scoring."""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import uuid
import numpy as np

logger = logging.getLogger("jobmatcher.db")

LEGACY_SETTINGS_HASH = "__legacy_no_settings__"
LEGACY_JOB_TEXT_HASH = "__legacy_no_job_text__"
SCHEMA_VERSION = 4


class Database:
    """Manages SQLite cache for HTTP requests, raw jobs, embeddings, ranked runs, and raw verified LLM outputs."""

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

    def get_schema_version(self) -> int:
        """Return the current SQLite PRAGMA user_version."""
        with self._get_connection() as conn:
            row = conn.execute("PRAGMA user_version;").fetchone()
            return int(row[0]) if row else 0

    def init_schema(self) -> None:
        """Create necessary tables and indexes if they do not exist, migrating old schemas."""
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
                    date_kind TEXT,
                    department TEXT,
                    date_unknown INTEGER NOT NULL DEFAULT 0,
                    fetched_at TEXT NOT NULL
                );
                """
            )
            existing_job_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(jobs);").fetchall()
            }
            if "date_kind" not in existing_job_cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN date_kind TEXT;")
            if "department" not in existing_job_cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN department TEXT;")
            if "date_unknown" not in existing_job_cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN date_unknown INTEGER NOT NULL DEFAULT 0;")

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

            # 4. LLM Scores Cache (stores ONLY raw verified model output; never final scores)
            # Keyed by (source, job_id, profile_hash, model, prompt_version, settings_hash, job_text_hash)
            llm_scores_ddl = """
                CREATE TABLE IF NOT EXISTS llm_scores (
                    source TEXT NOT NULL,
                    job_id TEXT NOT NULL,
                    profile_hash TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    settings_hash TEXT NOT NULL DEFAULT '',
                    job_text_hash TEXT NOT NULL DEFAULT '',
                    sub_ratings TEXT,              -- JSON string
                    matched_skills TEXT NOT NULL,   -- JSON string list
                    missing_skills TEXT NOT NULL,   -- JSON string list
                    reason TEXT NOT NULL,
                    evidence TEXT NOT NULL DEFAULT '',
                    dropped_skills_count INTEGER NOT NULL DEFAULT 0,
                    deal_breaker_found INTEGER NOT NULL DEFAULT 0,
                    deal_breaker_quote TEXT NOT NULL DEFAULT '',
                    deal_breaker_verified INTEGER NOT NULL DEFAULT 0,
                    unverified_deal_breaker INTEGER NOT NULL DEFAULT 0,
                    safety_limit_hit INTEGER NOT NULL DEFAULT 0,
                    scored_at TEXT NOT NULL,
                    PRIMARY KEY (source, job_id, profile_hash, model, prompt_version, settings_hash, job_text_hash)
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
                needs_migration = (
                    "settings_hash" not in existing_cols
                    or "job_text_hash" not in existing_cols
                    or "score" in existing_cols
                    or "deal_breaker_verified" not in existing_cols
                    or "unverified_deal_breaker" not in existing_cols
                    or "safety_limit_hit" not in existing_cols
                )
                if needs_migration:
                    # Migrate pre-v4 table without deleting DB; tag old rows so lookups ignore them
                    logger.info(
                        "Migrating llm_scores table to v4 (raw verified model output without final scores)."
                    )
                    conn.execute("ALTER TABLE llm_scores RENAME TO llm_scores_legacy;")
                    conn.execute(llm_scores_ddl)
                    params: List[Any] = [LEGACY_SETTINGS_HASH, LEGACY_JOB_TEXT_HASH]
                    ev_expr = "COALESCE(evidence, '')" if "evidence" in existing_cols else "''"
                    drop_expr = (
                        "COALESCE(dropped_skills_count, 0)"
                        if "dropped_skills_count" in existing_cols
                        else "0"
                    )
                    conn.execute(
                        f"""
                        INSERT INTO llm_scores (
                            source, job_id, profile_hash, model, prompt_version, settings_hash, job_text_hash,
                            sub_ratings, matched_skills, missing_skills, reason,
                            evidence, dropped_skills_count,
                            deal_breaker_found, deal_breaker_quote, deal_breaker_verified,
                            unverified_deal_breaker, safety_limit_hit, scored_at
                        )
                        SELECT
                            source, job_id, profile_hash, model, prompt_version, ?, ?,
                            sub_ratings, matched_skills, missing_skills, reason,
                            {ev_expr}, {drop_expr},
                            0, '', 0, 0, 0, scored_at
                        FROM llm_scores_legacy;
                        """,
                        params,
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

            # 6. Ranked Runs History (retains most recent 20 runs)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ranked_runs (
                    run_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    job_id TEXT NOT NULL,
                    embedding_rank INTEGER NOT NULL,
                    embedding_score REAL,
                    PRIMARY KEY (run_id, job_id)
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ranked_runs_ts ON ranked_runs(timestamp DESC, run_id, embedding_rank);"
            )

            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")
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

    @staticmethod
    def _row_to_job_dict(r: sqlite3.Row) -> Dict[str, Any]:
        remote_val: Optional[bool] = None
        if r["remote"] is not None:
            remote_val = bool(r["remote"])
        return {
            "id": r["id"],
            "source": r["source"],
            "company": r["company"],
            "title": r["title"],
            "location": r["location"],
            "remote": remote_val,
            "description": r["description"],
            "url": r["url"],
            "posted_at": r["posted_at"],
            "date_kind": r["date_kind"],
            "department": r["department"],
            "date_unknown": bool(r["date_unknown"]),
        }

    def save_jobs(self, jobs: List[Dict[str, Any]]) -> int:
        """Insert or replace normalized jobs in SQLite."""
        now = datetime.now(timezone.utc).isoformat()
        saved_count = 0
        with self._get_connection() as conn:
            for job in jobs:
                remote_val = None
                if job.get("remote") is not None:
                    remote_val = 1 if job["remote"] else 0
                date_unknown_val = 1 if job.get("date_unknown") else 0

                conn.execute(
                    """
                    INSERT INTO jobs (
                        id, source, company, title, location, remote,
                        description, url, posted_at, date_kind, department,
                        date_unknown, fetched_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        source = excluded.source,
                        company = excluded.company,
                        title = excluded.title,
                        location = excluded.location,
                        remote = excluded.remote,
                        description = excluded.description,
                        url = excluded.url,
                        posted_at = excluded.posted_at,
                        date_kind = excluded.date_kind,
                        department = excluded.department,
                        date_unknown = excluded.date_unknown,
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
                        job.get("date_kind"),
                        job.get("department"),
                        date_unknown_val,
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
                """
                SELECT id, source, company, title, location, remote,
                       description, url, posted_at, date_kind, department, date_unknown
                FROM jobs;
                """
            ).fetchall()
            return [self._row_to_job_dict(r) for r in rows]

    def get_jobs_by_ids(self, job_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """Retrieve normalized jobs from SQLite keyed by job_id."""
        if not job_ids:
            return {}
        result: Dict[str, Dict[str, Any]] = {}
        with self._get_connection() as conn:
            chunk_size = 500
            for i in range(0, len(job_ids), chunk_size):
                chunk = job_ids[i : i + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"""
                    SELECT id, source, company, title, location, remote,
                           description, url, posted_at, date_kind, department, date_unknown
                    FROM jobs
                    WHERE id IN ({placeholders});
                    """,
                    chunk,
                ).fetchall()
                for r in rows:
                    result[r["id"]] = self._row_to_job_dict(r)
        return result

    # --- Ranked Runs History Operations ---

    def save_ranked_run(
        self,
        ranked_jobs: List[Any],
        *,
        run_id: Optional[str] = None,
        timestamp: Optional[str] = None,
        max_runs: int = 20,
    ) -> Optional[str]:
        """
        Persist an ordered ranked job list for a run and prune older runs beyond `max_runs`.
        """
        if not ranked_jobs:
            return None

        now = datetime.now(timezone.utc)
        ts = timestamp or now.isoformat()
        rid = run_id or f"{now.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"

        rows: List[Tuple[str, str, str, int, Optional[float]]] = []
        for rank_idx, item in enumerate(ranked_jobs, 1):
            if isinstance(item, dict):
                jid = str(item["id"])
                emb_score = item.get("embedding_score")
            else:
                jid = str(item.id)
                emb_score = item.embedding_score
            score_val = float(emb_score) if emb_score is not None else None
            rows.append((rid, ts, jid, rank_idx, score_val))

        with self._get_connection() as conn:
            conn.executemany(
                """
                INSERT INTO ranked_runs (run_id, timestamp, job_id, embedding_rank, embedding_score)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(run_id, job_id) DO UPDATE SET
                    timestamp = excluded.timestamp,
                    embedding_rank = excluded.embedding_rank,
                    embedding_score = excluded.embedding_score;
                """,
                rows,
            )
            if max_runs > 0:
                conn.execute(
                    """
                    DELETE FROM ranked_runs
                    WHERE run_id NOT IN (
                        SELECT run_id
                        FROM ranked_runs
                        GROUP BY run_id
                        ORDER BY MAX(timestamp) DESC, MAX(rowid) DESC
                        LIMIT ?
                    );
                    """,
                    (max_runs,),
                )
            conn.commit()
        return rid

    def get_ranked_run(self, run_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Retrieve ranked entries for `run_id`, or the most recent run if `run_id` is None or 'last'.
        Ordered by embedding_rank ascending.
        """
        with self._get_connection() as conn:
            target_run_id = run_id
            if not target_run_id or target_run_id == "last":
                latest = conn.execute(
                    """
                    SELECT run_id
                    FROM ranked_runs
                    GROUP BY run_id
                    ORDER BY MAX(timestamp) DESC, MAX(rowid) DESC
                    LIMIT 1;
                    """
                ).fetchone()
                if not latest:
                    return []
                target_run_id = latest["run_id"]

            rows = conn.execute(
                """
                SELECT run_id, timestamp, job_id, embedding_rank, embedding_score
                FROM ranked_runs
                WHERE run_id = ?
                ORDER BY embedding_rank ASC;
                """,
                (target_run_id,),
            ).fetchall()
            return [
                {
                    "run_id": r["run_id"],
                    "timestamp": r["timestamp"],
                    "job_id": r["job_id"],
                    "embedding_rank": int(r["embedding_rank"]),
                    "embedding_score": (
                        float(r["embedding_score"]) if r["embedding_score"] is not None else None
                    ),
                }
                for r in rows
            ]

    def list_ranked_runs(self, limit: int = 20) -> List[Dict[str, Any]]:
        """List saved ranked runs newest first."""
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT run_id, MAX(timestamp) AS timestamp, COUNT(*) AS job_count
                FROM ranked_runs
                GROUP BY run_id
                ORDER BY MAX(timestamp) DESC, MAX(rowid) DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
            return [
                {
                    "run_id": r["run_id"],
                    "timestamp": r["timestamp"],
                    "job_count": int(r["job_count"]),
                }
                for r in rows
            ]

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

    # --- LLM Score Cache Operations (raw verified model output only; never final scores) ---

    def get_score(
        self,
        source: str,
        job_id: str,
        profile_hash: str,
        model: str,
        prompt_version: str,
        settings_hash: str = "",
        job_text_hash: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Retrieve cached raw verified LLM output for the cache key."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT sub_ratings, matched_skills, missing_skills, reason,
                       evidence, dropped_skills_count,
                       deal_breaker_found, deal_breaker_quote, deal_breaker_verified,
                       unverified_deal_breaker, safety_limit_hit, scored_at
                FROM llm_scores
                WHERE source = ? AND job_id = ? AND profile_hash = ?
                  AND model = ? AND prompt_version = ?
                  AND settings_hash = ? AND job_text_hash = ?;
                """,
                (source, job_id, profile_hash, model, prompt_version, settings_hash, job_text_hash),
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
                "sub_ratings": sub_ratings,
                "matched_skills": json.loads(row["matched_skills"]),
                "missing_skills": json.loads(row["missing_skills"]),
                "reason": row["reason"],
                "evidence": row["evidence"] or "",
                "dropped_skills_count": int(row["dropped_skills_count"] or 0),
                "deal_breaker_found": bool(row["deal_breaker_found"]),
                "deal_breaker_quote": row["deal_breaker_quote"] or "",
                "deal_breaker_verified": bool(row["deal_breaker_verified"]),
                "unverified_deal_breaker": bool(row["unverified_deal_breaker"]),
                "safety_limit_hit": bool(row["safety_limit_hit"]),
                "scored_at": row["scored_at"],
            }

    def save_score(
        self,
        source: str,
        job_id: str,
        profile_hash: str,
        model: str,
        prompt_version: str,
        matched_skills: List[str],
        missing_skills: List[str],
        reason: str,
        sub_ratings: Optional[Dict[str, Any]] = None,
        evidence: str = "",
        dropped_skills_count: int = 0,
        deal_breaker_found: bool = False,
        deal_breaker_quote: str = "",
        deal_breaker_verified: bool = False,
        unverified_deal_breaker: bool = False,
        safety_limit_hit: bool = False,
        settings_hash: str = "",
        job_text_hash: str = "",
    ) -> None:
        """Store or update raw verified LLM evaluation. Never stores computed scores or failed runs."""
        now = datetime.now(timezone.utc).isoformat()
        sub_ratings_json = json.dumps(sub_ratings) if sub_ratings else None
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO llm_scores (
                    source, job_id, profile_hash, model, prompt_version, settings_hash, job_text_hash,
                    sub_ratings, matched_skills, missing_skills, reason,
                    evidence, dropped_skills_count,
                    deal_breaker_found, deal_breaker_quote, deal_breaker_verified,
                    unverified_deal_breaker, safety_limit_hit, scored_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source, job_id, profile_hash, model, prompt_version, settings_hash, job_text_hash) DO UPDATE SET
                    sub_ratings = excluded.sub_ratings,
                    matched_skills = excluded.matched_skills,
                    missing_skills = excluded.missing_skills,
                    reason = excluded.reason,
                    evidence = excluded.evidence,
                    dropped_skills_count = excluded.dropped_skills_count,
                    deal_breaker_found = excluded.deal_breaker_found,
                    deal_breaker_quote = excluded.deal_breaker_quote,
                    deal_breaker_verified = excluded.deal_breaker_verified,
                    unverified_deal_breaker = excluded.unverified_deal_breaker,
                    safety_limit_hit = excluded.safety_limit_hit,
                    scored_at = excluded.scored_at;
                """,
                (
                    source,
                    job_id,
                    profile_hash,
                    model,
                    prompt_version,
                    settings_hash,
                    job_text_hash,
                    sub_ratings_json,
                    json.dumps(matched_skills),
                    json.dumps(missing_skills),
                    reason,
                    evidence,
                    int(dropped_skills_count),
                    1 if deal_breaker_found else 0,
                    deal_breaker_quote,
                    1 if deal_breaker_verified else 0,
                    1 if unverified_deal_breaker else 0,
                    1 if safety_limit_hit else 0,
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
