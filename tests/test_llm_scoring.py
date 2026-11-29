"""Unit tests for LLM scoring engine, skill verification, and fault tolerance."""

from pathlib import Path
from typing import Any, Dict
from unittest.mock import MagicMock, patch
import httpx
import pytest

from src.config import AppConfig
from src.db import Database
from src.llm.base import (
    BaseLLMProvider,
    build_scoring_prompt,
    compute_final_score,
    prepare_untrusted_job_text,
)
from src.llm.ollama_provider import OllamaProvider
from src.llm.scorer import score_jobs
from src.models import CVProfile, Job, LLMSubRatings


@pytest.fixture
def temp_db(tmp_path: Path) -> Database:
    return Database(tmp_path / "test_llm_scores.db")


class DummyProvider(BaseLLMProvider):
    def __init__(self, config: AppConfig, db: Database, responses: Dict[str, Any]):
        super().__init__(config, db)
        self.responses = responses
        self.call_count = 0

    @property
    def model_name(self) -> str:
        return "mock-llm-3b"

    def check_model_available(self) -> bool:
        return True

    def call_json_with_retry(
        self, prompt: str, system: str, schema: Dict[str, Any]
    ) -> Dict[str, Any]:
        self.call_count += 1
        return self.responses


def test_prepare_untrusted_job_text_truncation():
    job = Job(
        id="j-long",
        title="Engineer",
        company="Co",
        url="u",
        source="s",
        description="<p>API</p>" + ("X" * 8000),
    )
    prepared = prepare_untrusted_job_text(job)
    assert len(prepared) <= 6000
    assert "<p>" not in prepared


def test_compute_final_score():
    sub_ratings = LLMSubRatings(
        skills_match=9.0,
        seniority_match=8.0,
        location_ok=True,
    )
    score = compute_final_score(
        sub_ratings=sub_ratings,
        verified_matched=["Python", "FastAPI"],
        verified_missing=[],
    )
    # (9 * 5.5) + (8 * 3.0) + (10 * 1.5) = 49.5 + 24 + 15 = 88.5 -> round(88.5) == 88 in Python
    assert score == 88

    # Incompatible location capped
    sub_bad_loc = LLMSubRatings(
        skills_match=10.0,
        seniority_match=10.0,
        location_ok=False,
    )
    bad_score = compute_final_score(
        sub_ratings=sub_bad_loc,
        verified_matched=["Python"],
        verified_missing=[],
    )
    assert bad_score <= 65


def test_llm_score_and_caching(temp_db: Database):
    config = AppConfig()
    profile = CVProfile(
        target_titles=["Backend Engineer"],
        skills=["Python", "PostgreSQL", "Docker"],
        summary="Backend dev",
    )
    job = Job(
        id="j-101",
        title="Backend Engineer",
        company="Example Corp",
        location="Remote",
        remote=True,
        description="We need a Python developer who knows Docker. No Java required.",
        url="https://example.com/101",
        source="greenhouse",
    )

    llm_payload = {
        "skills_match": 8.5,
        "seniority_match": 8.0,
        "location_ok": True,
        # LLM correctly identifies Python and Docker, but hallucinates 'Kubernetes'
        "matched_skills": ["Python", "Docker", "Kubernetes"],
        "missing_skills": ["Go"],
        "reason": "Good match for Python and Docker stack.",
    }

    provider = DummyProvider(config, temp_db, llm_payload)

    # First call: computes and caches
    result = provider.score(profile, job)
    assert provider.call_count == 1
    assert result.score > 0
    # 'Kubernetes' must be dropped because it is NOT in the job description!
    assert "Kubernetes" not in result.matched_skills
    assert "Python" in result.matched_skills
    assert "Docker" in result.matched_skills

    # Second call: served from SQLite cache!
    result_cached = provider.score(profile, job)
    assert provider.call_count == 1  # Not incremented!
    assert result_cached.score == result.score
    assert result_cached.matched_skills == result.matched_skills


def test_score_jobs_fault_tolerant(temp_db: Database):
    config = AppConfig()
    profile = CVProfile(target_titles=["Dev"], skills=["Python"])

    j1 = Job(id="1", title="Job 1", company="A", url="u1", source="s", description="Python")
    j2 = Job(id="2", title="Job 2 (Fails)", company="B", url="u2", source="s", description="Python")
    j3 = Job(id="3", title="Job 3", company="C", url="u3", source="s", description="Python")

    provider = MagicMock(spec=BaseLLMProvider)
    provider.model_name = "test-model"

    # Job 1 succeeds (score 70), Job 2 raises Exception, Job 3 succeeds (score 90)
    res1 = MagicMock(score=70)
    res3 = MagicMock(score=90)

    def side_effect(prof: Any, job: Job):
        if job.id == "2":
            raise RuntimeError("API timeout")
        if job.id == "1":
            return res1
        return res3

    provider.score.side_effect = side_effect

    scored = score_jobs([j1, j2, j3], profile, provider)

    # Job 2 should be skipped; 2 jobs returned
    assert len(scored) == 2
    # Sorted descending by score in code: Job 3 (90) first, Job 1 (70) second
    assert scored[0].id == "3"
    assert scored[0].llm_score == 90
    assert scored[1].id == "1"
    assert scored[1].llm_score == 70


def test_ollama_startup_check():
    config = AppConfig()
    config.llm.ollama.model = "missing-model:latest"
    provider = OllamaProvider(config)

    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"models": [{"name": "qwen2.5:3b"}]}

    with patch.object(httpx.Client, "get", return_value=mock_resp):
        with patch("sys.stderr.write") as mock_stderr:
            is_available = provider.check_model_available()
            assert is_available is False
            # Verify it instructed ollama pull
            combined_err = "".join(call.args[0] for call in mock_stderr.call_args_list)
            assert "ollama pull missing-model:latest" in combined_err
