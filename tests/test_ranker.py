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


def _install_fake_sentence_transformers(monkeypatch: pytest.MonkeyPatch, created_calls: list, *, fail_cuda_encode: bool = False):
    import sys
    import types

    class FakeSentenceTransformer:
        def __init__(self, model_name: str, *, device: str = "cpu", **_kwargs):
            created_calls.append((model_name, device))
            self.device = device
            self._helper = MockSentenceTransformer(dim=8)

        def encode(self, texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False):
            if fail_cuda_encode and self.device == "cuda":
                raise RuntimeError("CUDA error: no kernel image is available for execution on the device")
            return self._helper.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=normalize_embeddings,
                show_progress_bar=show_progress_bar,
            )

    fake_mod = types.ModuleType("sentence_transformers")
    fake_mod.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_mod)


def test_embedding_ranker_default_cpu_never_touches_cuda(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture):
    import logging
    import torch

    cuda_calls: list[str] = []

    def fail_if_called(*_args, **_kwargs):
        cuda_calls.append("called")
        raise AssertionError("CUDA function should never be called when embeddings.device='cpu'")

    monkeypatch.setattr(torch.cuda, "is_available", fail_if_called)
    monkeypatch.setattr(torch.cuda, "get_device_capability", fail_if_called)
    monkeypatch.setattr(torch.cuda, "get_arch_list", fail_if_called)

    created: list = []
    _install_fake_sentence_transformers(monkeypatch, created)

    cfg = EmbeddingsConfig()
    assert cfg.device == "cpu"
    ranker = EmbeddingRanker(config=cfg)
    jobs = [
        Job(
            id="j-cpu",
            title="Python Developer",
            company="Example Labs",
            description="Python and SQL role.",
            url="https://example.com/1",
            source="greenhouse",
        )
    ]
    profile = UserProfile(target_roles=["Python Developer"], skills=["Python"])

    with caplog.at_level(logging.INFO):
        sims = ranker.compute_similarities(jobs, profile)

    assert "j-cpu" in sims
    assert cuda_calls == []
    assert created == [(cfg.model, "cpu")]
    assert caplog.text.count("Embeddings device: cpu") == 1


def test_embedding_ranker_auto_unsupported_arch_falls_back_to_cpu_with_one_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    import logging
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx=0: (5, 0))
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_75", "sm_80", "sm_120"])
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx=0: "GeForce 940MX")

    created: list = []
    _install_fake_sentence_transformers(monkeypatch, created)

    cfg = EmbeddingsConfig(device="auto")
    ranker = EmbeddingRanker(config=cfg)
    jobs = [
        Job(
            id="j-auto-unsup",
            title="Backend Dev",
            company="Example Labs",
            description="Python SQL.",
            url="https://example.com/1",
            source="greenhouse",
        )
    ]
    profile = UserProfile(target_roles=["Backend Dev"], skills=["Python"])

    with caplog.at_level(logging.INFO):
        sims = ranker.compute_similarities(jobs, profile)

    assert "j-auto-unsup" in sims
    assert created == [(cfg.model, "cpu")]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "sm_50" in warnings[0].message
    assert "Embeddings device: cpu" in caplog.text


def test_embedding_ranker_auto_supported_arch_uses_cuda(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    import logging
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx=0: (8, 6))
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_75", "sm_80", "sm_86"])
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx=0: "GeForce RTX 3060")

    created: list = []
    _install_fake_sentence_transformers(monkeypatch, created)

    cfg = EmbeddingsConfig(device="auto")
    ranker = EmbeddingRanker(config=cfg)
    jobs = [
        Job(
            id="j-auto-cuda",
            title="Backend Dev",
            company="Example Labs",
            description="Python SQL.",
            url="https://example.com/1",
            source="greenhouse",
        )
    ]
    profile = UserProfile(target_roles=["Backend Dev"], skills=["Python"])

    with caplog.at_level(logging.INFO):
        sims = ranker.compute_similarities(jobs, profile)

    assert "j-auto-cuda" in sims
    assert created == [(cfg.model, "cuda")]
    assert "Embeddings device: cuda" in caplog.text


def test_embedding_ranker_auto_falls_back_when_encode_raises_cuda_runtime_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    import logging
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx=0: (8, 6))
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_86"])
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx=0: "Test GPU")

    created: list = []
    _install_fake_sentence_transformers(monkeypatch, created, fail_cuda_encode=True)

    cfg = EmbeddingsConfig(device="auto")
    ranker = EmbeddingRanker(config=cfg)
    jobs = [
        Job(
            id="j-rt-fallback",
            title="Backend Dev",
            company="Example Labs",
            description="Python SQL.",
            url="https://example.com/1",
            source="greenhouse",
        )
    ]
    profile = UserProfile(target_roles=["Backend Dev"], skills=["Python"])

    with caplog.at_level(logging.INFO):
        sims = ranker.compute_similarities(jobs, profile)

    assert "j-rt-fallback" in sims
    assert created == [(cfg.model, "cuda"), (cfg.model, "cpu")]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "falling back to CPU" in warnings[0].message
    assert "Embeddings device: cpu" in caplog.text


def test_embedding_ranker_cuda_unsupported_arch_raises_clear_error(monkeypatch: pytest.MonkeyPatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx=0: (5, 0))
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_75", "sm_80"])
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx=0: "GeForce 940MX")

    created: list = []
    _install_fake_sentence_transformers(monkeypatch, created)

    cfg = EmbeddingsConfig(device="cuda")
    ranker = EmbeddingRanker(config=cfg)
    jobs = [
        Job(
            id="j-cuda-err",
            title="Backend Dev",
            company="Example Labs",
            description="Python SQL.",
            url="https://example.com/1",
            source="greenhouse",
        )
    ]
    profile = UserProfile(target_roles=["Backend Dev"], skills=["Python"])

    with pytest.raises(RuntimeError) as exc_info:
        ranker.compute_similarities(jobs, profile)

    msg = str(exc_info.value)
    assert "sm_50" in msg
    assert "embeddings.device: cpu" in msg
    assert "CPU-only torch" in msg
    assert created == []
