"""Embedding-based semantic ranking pipeline using sentence-transformers."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
import numpy as np

from src.adapters.base import clean_html
from src.config import EmbeddingsConfig
from src.db import Database
from src.models import Job, UserProfile

logger = logging.getLogger("jobmatcher.pipeline.ranker")


def build_profile_texts(profile: UserProfile | Dict[str, Any]) -> List[str]:
    """
    Build multiple textual representations from user profile for embedding comparison.

    Generates role-specific, skill-specific, and combined profile texts.
    """
    if isinstance(profile, dict):
        target_roles = profile.get("target_roles", [])
        skills = profile.get("skills", [])
        summary = profile.get("summary", "")
    else:
        target_roles = profile.target_roles
        skills = profile.skills
        summary = profile.summary

    texts: List[str] = []

    # 1. Individual target role representations
    for role in target_roles:
        clean_role = role.strip()
        if clean_role:
            texts.append(f"Target Role: {clean_role}")

    # 2. Key skills representation
    if skills:
        skills_str = ", ".join(s.strip() for s in skills if s.strip())
        if skills_str:
            texts.append(f"Technical Skills and Proficiencies: {skills_str}")

    # 3. Summary representation
    if summary and summary.strip():
        texts.append(f"Professional Summary: {summary.strip()}")

    # 4. Comprehensive combined representation
    parts: List[str] = []
    if target_roles:
        parts.append(f"Roles: {', '.join(target_roles)}")
    if skills:
        parts.append(f"Skills: {', '.join(skills)}")
    if summary:
        parts.append(f"Summary: {summary.strip()}")

    combined = "\n".join(parts).strip()
    if combined:
        texts.append(combined)

    # Fallback if profile is empty
    if not texts:
        texts.append("Software Engineer Developer")

    return texts


def prepare_job_text_for_embedding(job: Job) -> str:
    """
    Format job text for embedding: title + company + department (if present) + first ~1,000 characters of description.

    Strips any remaining HTML tags.
    """
    clean_desc = clean_html(job.description)
    truncated_desc = clean_desc[:1000].strip()
    parts = [job.title, f"at {job.company}"]
    if job.department:
        parts.append(f"- {job.department}")
    header = " ".join(parts)
    return f"{header}\n\n{truncated_desc}".strip()


class EmbeddingRanker:
    """Ranks jobs against user profile using sentence-transformers and cosine similarity."""

    def __init__(
        self,
        config: EmbeddingsConfig,
        db: Optional[Database] = None,
        model_instance: Any = None,
    ):
        self.config = config
        self.db = db
        self.model_name = config.model
        self._model = model_instance

    @property
    def model(self) -> Any:
        """Lazy load sentence-transformers model to save memory until needed."""
        if self._model is None:
            logger.info("Loading sentence-transformers model: %s", self.model_name)
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def compute_similarities(
        self,
        jobs: List[Job],
        profile: UserProfile | Dict[str, Any],
    ) -> Dict[str, float]:
        """
        Compute max cosine similarity against user profile texts for every job in `jobs`
        without filtering by min_score or clamping to top_n.
        """
        if not jobs:
            return {}

        # 1. Fetch cached embeddings from SQLite where available
        cached_embeddings: Dict[str, np.ndarray] = {}
        if self.db:
            job_ids = [j.id for j in jobs]
            cached_embeddings = self.db.get_embeddings_batch(job_ids, self.model_name)
            logger.debug(
                "Found %d cached embeddings in database out of %d jobs",
                len(cached_embeddings),
                len(jobs),
            )

        # 2. Identify jobs needing embedding computation
        jobs_to_embed: List[Job] = [
            j for j in jobs if j.id not in cached_embeddings
        ]

        if jobs_to_embed:
            texts_to_embed = [
                prepare_job_text_for_embedding(j) for j in jobs_to_embed
            ]
            logger.info(
                "Computing embeddings for %d new jobs in batches of %d",
                len(jobs_to_embed),
                self.config.batch_size,
            )
            new_embeddings = self.model.encode(
                texts_to_embed,
                batch_size=self.config.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            new_cache_items = []
            for job, emb in zip(jobs_to_embed, new_embeddings):
                cached_embeddings[job.id] = emb
                new_cache_items.append((job.id, self.model_name, emb))

            if self.db and new_cache_items:
                self.db.save_embeddings_batch(new_cache_items)

        # 3. Build and encode profile texts
        profile_texts = build_profile_texts(profile)
        profile_embs = self.model.encode(
            profile_texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        # 4. Compute cosine similarity for each job (dot product on normalized vectors)
        similarities_by_id: Dict[str, float] = {}
        for job in jobs:
            job_emb = cached_embeddings.get(job.id)
            if job_emb is None:
                continue
            similarities = np.dot(profile_embs, job_emb)
            max_sim = float(np.max(similarities))
            similarities_by_id[job.id] = round(max_sim, 4)

        return similarities_by_id

    def rank(
        self,
        jobs: List[Job],
        profile: UserProfile | Dict[str, Any],
    ) -> List[Job]:
        """
        Rank jobs using max cosine similarity against user profile texts.

        Returns top N jobs (default 30, between 20-50 from config) above min_score.
        Does NOT call any LLM.
        """
        if not jobs:
            return []

        logger.info(
            "Ranking %d filtered jobs using embedding model '%s'",
            len(jobs),
            self.model_name,
        )

        similarities_by_id = self.compute_similarities(jobs, profile)

        scored_jobs: List[Job] = []
        for job in jobs:
            max_sim = similarities_by_id.get(job.id)
            if max_sim is None:
                continue
            if max_sim >= self.config.min_score:
                scored_job = job.model_copy(
                    update={"embedding_score": max_sim}
                )
                scored_jobs.append(scored_job)

        # Sort descending by embedding similarity score
        scored_jobs.sort(key=lambda j: j.embedding_score or 0.0, reverse=True)

        # Keep top N (default 30, bounded 20-50)
        top_n = max(20, min(50, self.config.top_n))
        top_jobs = scored_jobs[:top_n]

        logger.info(
            "Embedding ranking complete: %d jobs passed min_score threshold (>= %.2f); returning top %d",
            len(scored_jobs),
            self.config.min_score,
            len(top_jobs),
        )
        return top_jobs
