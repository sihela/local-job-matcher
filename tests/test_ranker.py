"""Unit tests for embedding ranker and profile representation."""

from pathlib import Path
from typing import List
from unittest.mock import MagicMock
import numpy as np
import pytest

from src.config import EmbeddingsConfig
from src.db import Database
from src.models import Job, UserProfile
from src.pipeline.ranker import (
    EmbeddingRanker,
    build_profile_texts,
    prepare_job_text_for_embedding,
)


@pytest.fixture
def temp_db(tmp_path: Path) -> Database:
    return Database(tmp_path / "test_ranker.db")


class MockSentenceTransformer:
    """Fast deterministic mock for sentence-transformers to test ranking and caching."""

    def __init__(self, dim: int = 16):
        self.dim = dim
        self.call_count = 0

    def encode(
        self,
        texts: List[str] | str,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        self.call_count += 1
        if isinstance(texts, str):
            input_list = [texts]
        else:
            input_list = list(texts)

        vectors = []
        for text in input_list:
            # Deterministic pseudo-vector based on character values
            seed = sum(ord(c) for c in text.lower()) % 1000
            rng = np.random.RandomState(seed)
            vec = rng.randn(self.dim).astype(np.float32)
            if normalize_embeddings:
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
            vectors.append(vec)

        res = np.array(vectors, dtype=np.float32)
        return res if not isinstance(texts, str) else res[0]


def test_build_profile_texts():
    profile = UserProfile(
        target_roles=["Backend Engineer", "Python Developer"],
        skills=["Python", "FastAPI", "Docker"],
        summary="3+ years building APIs",
    )
    texts = build_profile_texts(profile)
    assert len(texts) >= 4
    assert any("Backend Engineer" in t for t in texts)
    assert any("FastAPI" in t for t in texts)
    assert any("3+ years" in t for t in texts)


def test_prepare_job_text_for_embedding():
    job = Job(
        id="j1",
        title="Software Engineer",
        company="Example Corp",
        description="<p>Build APIs</p> and <b>systems</b>. " + ("A" * 1500),
        url="https://example.com/job1",
        source="greenhouse",
    )
    prepared = prepare_job_text_for_embedding(job)
    assert "<p>" not in prepared
    assert "<b>" not in prepared
    assert prepared.startswith("Software Engineer at Example Corp")
    # Must truncate description portion to ~1000 chars
    assert len(prepared) <= 1200




def test_prepare_job_text_with_department():
    job = Job(
        id="j2",
        title="Backend Engineer",
        company="Example Corp",
        department="Core Infrastructure",
        description="Build distributed systems.",
        url="https://example.com/job2",
        source="greenhouse",
    )
    prepared = prepare_job_text_for_embedding(job)
    assert prepared.startswith("Backend Engineer at Example Corp - Core Infrastructure")
    assert "Build distributed systems." in prepared


def test_embedding_ranker_ranking_and_caching(temp_db: Database):
    mock_model = MockSentenceTransformer(dim=8)
    config = EmbeddingsConfig(model="mock-mini-model", top_n=25, min_score=0.0)
    ranker = EmbeddingRanker(config=config, db=temp_db, model_instance=mock_model)

    profile = UserProfile(
        target_roles=["Backend Engineer"],
        skills=["Python", "PostgreSQL"],
        summary="Experienced backend developer",
    )

    jobs = [
        Job(
            id=f"job-{i}",
            title=f"Engineer {i}",
            company="Company A",
            description=f"Description for job {i} with Python stack",
            url=f"https://company.com/jobs/{i}",
            source="greenhouse",
        )
        for i in range(5)
    ]

    # First ranking pass: computes embeddings and stores in SQLite
    ranked = ranker.rank(jobs, profile)
    assert len(ranked) == 5
    assert all(j.embedding_score is not None for j in ranked)

    # Check sorted descending
    scores = [j.embedding_score for j in ranked]
    assert scores == sorted(scores, reverse=True)

    # Verify embeddings were persisted in SQLite
    cached_batch = temp_db.get_embeddings_batch([j.id for j in jobs], "mock-mini-model")
    assert len(cached_batch) == 5

    # Second ranking pass: jobs should be retrieved from cache!
    initial_call_count = mock_model.call_count
    ranked_again = ranker.rank(jobs, profile)
    assert len(ranked_again) == 5

    # mock_model.encode should ONLY have been called for profile texts, NOT for jobs!
    # Because all 5 jobs were found in cached_batch
    assert mock_model.call_count == initial_call_count + 1  # 1 call for profile texts


def test_embedding_ranker_top_n_and_min_score(temp_db: Database):
    mock_model = MockSentenceTransformer(dim=8)
    # top_n clamped to 20-50 per skill guidelines (if user sets 10, clamped to 20; if 25, uses 25)
    config = EmbeddingsConfig(model="mock-mini-model", top_n=22, min_score=-1.0)
    ranker = EmbeddingRanker(config=config, db=temp_db, model_instance=mock_model)

    profile = UserProfile(target_roles=["Dev"])

    jobs = [
        Job(
            id=f"j-{i}",
            title=f"Job {i}",
            company="Company",
            description=f"Desc {i}",
            url=f"https://company.com/{i}",
            source="greenhouse",
        )
        for i in range(35)
    ]

    ranked = ranker.rank(jobs, profile)
    assert len(ranked) == 22
