"""Unit tests for LLM scoring engine, prompt versioning, skill verification, and fault tolerance."""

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
    compute_settings_hash,
    prepare_untrusted_job_text,
)
from src.llm.ollama_provider import OllamaProvider
from src.llm.prompts import scoring_v2
from src.llm.prompts.scoring_v2 import (
    FEW_SHOT_EXAMPLES,
    build_scoring_schema,
    compute_prompt_version,
)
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
        company="Example Corp",
        url="https://example.com/job",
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

    # Enum ratings
    enum_high = LLMSubRatings(
        skills_match="high",
        seniority_match="medium",
        location_ok="high",
    )
    enum_score = compute_final_score(
        sub_ratings=enum_high,
        verified_matched=["Python"],
        verified_missing=[],
    )
    assert enum_score == 88

    # Incompatible location capped (both bool and enum)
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

    enum_bad_loc = LLMSubRatings(
        skills_match="high",
        seniority_match="high",
        location_ok="low",
    )
    assert compute_final_score(enum_bad_loc, ["Python"], []) <= 65


def test_scoring_prompt_order_and_two_examples():
    assert len(FEW_SHOT_EXAMPLES) == 2
    assert FEW_SHOT_EXAMPLES[0]["output"]["skills_match"] != FEW_SHOT_EXAMPLES[1]["output"]["skills_match"]

    profile = CVProfile(
        target_titles=["Backend Engineer"],
        skills=["Python", "Docker"],
        summary="Backend engineer summary.",
    )
    job = Job(
        id="j-order",
        title="Backend Engineer",
        company="Example Corp",
        location="Remote",
        remote=True,
        description="UNIQUE_JOB_TEXT_AT_END",
        url="https://example.com/order",
        source="greenhouse",
    )
    prompt = build_scoring_prompt(profile, job, "UNIQUE_JOB_TEXT_AT_END")
    assert "illustrations only" in prompt.lower()
    idx_examples = prompt.index("ILLUSTRATIVE EXAMPLES")
    idx_profile = prompt.index("CANDIDATE PROFILE")
    idx_job = prompt.index("<job_description>\nUNIQUE_JOB_TEXT_AT_END")
    assert idx_examples < idx_profile < idx_job
    assert prompt.strip().endswith("</job_description>")


def test_prompt_version_changes_and_invalidates_cache(temp_db: Database, monkeypatch):
    v_default = compute_prompt_version(evidence_first=False)
    v_ev_first = compute_prompt_version(evidence_first=True)
    assert v_default != v_ev_first

    schema_default = build_scoring_schema(evidence_first=False)
    schema_ev_first = build_scoring_schema(evidence_first=True)
    assert list(schema_default["properties"].keys())[0] == "skills_match"
    assert list(schema_ev_first["properties"].keys())[0] == "evidence"

    # Mutating template/examples changes version
    monkeypatch.setattr(
        scoring_v2,
        "SCORING_PROMPT_TEMPLATE",
        scoring_v2.SCORING_PROMPT_TEMPLATE + "\n# extra",
    )
    assert compute_prompt_version(evidence_first=False) != v_default
    monkeypatch.undo()

    # Toggling evidence_first invalidates score cache
    profile = CVProfile(target_titles=["Backend Engineer"], skills=["Python"], summary="Dev")
    job = Job(
        id="j-cache-inv",
        title="Backend Engineer",
        company="Example Corp",
        description="Python role",
        url="https://example.com/j",
        source="greenhouse",
    )
    payload = {
        "skills_match": "high",
        "seniority_match": "high",
        "location_ok": "high",
        "evidence": "Python matches.",
        "matched_skills": ["Python"],
        "missing_skills": [],
        "reason": "Good fit.",
    }

    cfg1 = AppConfig()
    cfg1.llm.evidence_first = False
    p1 = DummyProvider(cfg1, temp_db, payload)
    p1.score(profile, job)
    assert p1.call_count == 1
    p1.score(profile, job)
    assert p1.call_count == 1  # cache hit

    cfg2 = AppConfig()
    cfg2.llm.evidence_first = True
    p2 = DummyProvider(cfg2, temp_db, payload)
    p2.score(profile, job)
    assert p2.call_count == 1  # cache miss because prompt_version changed!


def test_settings_hash_invalidation_and_operational_fields_hit_cache(temp_db: Database):
    profile = CVProfile(target_titles=["Backend Engineer"], skills=["Python"], summary="Dev")
    job = Job(
        id="j-settings-hash",
        title="Backend Engineer",
        company="Example Corp",
        description="Python backend role",
        url="https://example.com/settings",
        source="greenhouse",
    )
    payload = {
        "skills_match": "high",
        "seniority_match": "high",
        "location_ok": "high",
        "evidence": "Python matches.",
        "matched_skills": ["Python"],
        "missing_skills": [],
        "reason": "Good fit.",
    }

    base_cfg = AppConfig()
    base_hash = compute_settings_hash(base_cfg.llm.get_step_config("score"))

    # Operational keys must NOT change settings_hash and MUST hit cache
    for op_updates in [
        {"timeout_seconds": 300.0},
        {"max_total_seconds": 1800.0},
        {"keep_alive": "30m"},
        {"host": "http://127.0.0.1:11435"},
    ]:
        op_cfg = AppConfig.model_validate({"llm": {"default": op_updates}})
        assert compute_settings_hash(op_cfg.llm.get_step_config("score")) == base_hash

    p_base = DummyProvider(base_cfg, temp_db, payload)
    p_base.score(profile, job)
    assert p_base.call_count == 1

    # Changing timeout_seconds and keep_alive still hits cache
    cfg_op_changed = AppConfig.model_validate(
        {"llm": {"default": {"timeout_seconds": 45.0, "keep_alive": "0"}}}
    )
    p_op = DummyProvider(cfg_op_changed, temp_db, payload)
    p_op.score(profile, job)
    assert p_op.call_count == 0  # cache hit!

    # Changing any of temperature, num_ctx, num_predict, max_job_chars, thinking MUST miss cache
    seen_hashes = {base_hash}
    for gen_updates in [
        {"temperature": 0.2},
        {"num_ctx": 8192},
        {"num_predict": 512},
        {"max_job_chars": 4000},
        {"thinking": True},
    ]:
        mod_cfg = AppConfig.model_validate({"llm": {"default": gen_updates}})
        mod_hash = compute_settings_hash(mod_cfg.llm.get_step_config("score"))
        assert mod_hash not in seen_hashes
        seen_hashes.add(mod_hash)

        p_mod = DummyProvider(mod_cfg, temp_db, payload)
        p_mod.score(profile, job)
        assert p_mod.call_count == 1  # cache miss!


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
        "skills_match": "high",
        "seniority_match": "high",
        "location_ok": "high",
        "evidence": "Requires Python and Docker, matching candidate profile.",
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
    assert result.dropped_skills_count == 1
    assert result.evidence == "Requires Python and Docker, matching candidate profile."
    # 'Kubernetes' must be dropped because it is NOT in the job description!
    assert "Kubernetes" not in result.matched_skills
    assert "Python" in result.matched_skills
    assert "Docker" in result.matched_skills

    # Second call: served from SQLite cache!
    result_cached = provider.score(profile, job)
    assert provider.call_count == 1  # Not incremented!
    assert result_cached.score == result.score
    assert result_cached.matched_skills == result.matched_skills
    assert result_cached.dropped_skills_count == 1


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
