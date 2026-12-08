"""Unit tests for LLM scoring engine, deal-breakers, safety limits, prompt versioning, and caching."""

import logging
from pathlib import Path
from typing import Any, Dict
from unittest.mock import MagicMock, patch
import httpx
import pytest

from src.config import AppConfig, ScoringConfig, ScoringWeightsConfig
from src.db import Database
from src.llm.base import (
    BaseLLMProvider,
    build_scoring_prompt,
    compute_final_score,
    compute_model_score,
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
from src.llm.skill_verifier import verify_quote_in_text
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


def test_compute_model_score_and_blended_final_score():
    sub_ratings = LLMSubRatings(
        skills_match=9.0,
        seniority_match=8.0,
        location_ok=True,
    )
    m_score = compute_model_score(sub_ratings=sub_ratings)
    # (9 * 5.5) + (8 * 3.0) + (10 * 1.5) = 88.5 -> round(88.5) == 88
    assert m_score == 88

    # Enum ratings
    enum_high = LLMSubRatings(
        skills_match="high",
        seniority_match="medium",
        location_ok="high",
    )
    assert compute_model_score(sub_ratings=enum_high) == 88

    # Incompatible location capped at default location_low_cap=50 (and configurable!)
    sub_bad_loc = LLMSubRatings(skills_match=10.0, seniority_match=10.0, location_ok=False)
    assert compute_model_score(sub_ratings=sub_bad_loc) == 50

    enum_bad_loc = LLMSubRatings(skills_match="high", seniority_match="high", location_ok="low")
    assert compute_model_score(sub_ratings=enum_bad_loc) == 50

    custom_cfg = ScoringConfig(location_low_cap=42, deal_breaker_cap=15, zero_coverage_cap=30)
    assert compute_model_score(sub_ratings=enum_bad_loc, scoring_config=custom_cfg) == 42

    # Verified deal-breaker caps model_score at deal_breaker_cap (default 25)
    assert compute_model_score(sub_ratings=enum_high, deal_breaker_verified=True) == 25
    assert compute_model_score(
        sub_ratings=enum_high, deal_breaker_verified=True, scoring_config=custom_cfg
    ) == 15

    # Blended final_score = 0.7 * model + 0.2 * (cov * 100) + 0.1 * (emb * 100)
    f_score = compute_final_score(
        model_score=80,
        profile_skill_coverage=0.5,
        embedding_similarity=0.8,
        has_profile_skills=True,
        matched_profile_skills_count=2,
    )
    # 0.7*80 + 0.2*50 + 0.1*80 = 56 + 10 + 8 = 74
    assert f_score == 74

    # Zero profile skill coverage caps final_score at zero_coverage_cap (default 35)
    zero_cov_score = compute_final_score(
        model_score=90,
        profile_skill_coverage=0.0,
        embedding_similarity=0.9,
        has_profile_skills=True,
        matched_profile_skills_count=0,
    )
    assert zero_cov_score == 35
    assert compute_final_score(
        model_score=90,
        profile_skill_coverage=0.0,
        embedding_similarity=0.9,
        has_profile_skills=True,
        matched_profile_skills_count=0,
        scoring_config=custom_cfg,
    ) == 30


def test_scoring_prompt_order_and_few_shot_examples():
    assert len(FEW_SHOT_EXAMPLES) == 4
    assert FEW_SHOT_EXAMPLES[0]["output"]["skills_match"] != FEW_SHOT_EXAMPLES[1]["output"]["skills_match"]
    # Example 3 demonstrates a verified deal-breaker; Example 4 demonstrates a negated mention
    assert FEW_SHOT_EXAMPLES[2]["output"]["deal_breaker_found"] is True
    assert FEW_SHOT_EXAMPLES[2]["output"]["deal_breaker_quote"] != ""
    assert FEW_SHOT_EXAMPLES[3]["output"]["deal_breaker_found"] is False
    assert FEW_SHOT_EXAMPLES[3]["output"]["deal_breaker_quote"] == ""

    profile = CVProfile(
        target_titles=["Backend Engineer"],
        skills=["Python", "Docker"],
        deal_breakers=["No unpaid overtime"],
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
    assert "negated mention" in prompt.lower()
    assert "verbatim quote" in prompt.lower()
    idx_examples = prompt.index("ILLUSTRATIVE EXAMPLES")
    idx_profile = prompt.index("CANDIDATE PROFILE")
    idx_job = prompt.index("<job_description>\nUNIQUE_JOB_TEXT_AT_END")
    assert idx_examples < idx_profile < idx_job
    assert prompt.strip().endswith("</job_description>")


def test_safety_limits_schema_only_on_unbounded_fields():
    schema = build_scoring_schema(evidence_first=False, max_list_items=12, max_text_chars=400)
    props = schema["properties"]

    # Enum ratings and boolean flag must stay unchanged
    assert props["skills_match"]["enum"] == ["low", "medium", "high"]
    assert props["seniority_match"]["enum"] == ["low", "medium", "high"]
    assert props["location_ok"]["enum"] == ["low", "medium", "high"]
    assert "maxLength" not in props["skills_match"]
    assert props["deal_breaker_found"]["type"] == "boolean"

    # Otherwise unbounded list and text fields carry generous safety limits
    assert props["matched_skills"]["maxItems"] == 12
    assert props["missing_skills"]["maxItems"] == 12
    assert props["evidence"]["maxLength"] == 400
    assert props["reason"]["maxLength"] == 400
    assert props["deal_breaker_quote"]["maxLength"] == 400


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
        "deal_breaker_found": False,
        "deal_breaker_quote": "",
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


def test_settings_hash_and_scoring_config_cache_behavior(temp_db: Database):
    profile = CVProfile(target_titles=["Backend Engineer"], skills=["Python"], summary="Dev")
    job = Job(
        id="j-settings-hash",
        title="Backend Engineer",
        company="Example Corp",
        description="Python backend role with mandatory unpaid overtime.",
        url="https://example.com/settings",
        source="greenhouse",
        embedding_score=0.5,
    )
    payload = {
        "skills_match": "high",
        "seniority_match": "high",
        "location_ok": "high",
        "evidence": "Python matches but unpaid overtime.",
        "matched_skills": ["Python"],
        "missing_skills": [],
        "reason": "Good fit except unpaid overtime.",
        "deal_breaker_found": True,
        "deal_breaker_quote": "mandatory unpaid overtime",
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
    res_base = p_base.score(profile, job)
    assert p_base.call_count == 1
    assert res_base.model_score == 25  # default deal_breaker_cap=25

    # Changing scoring weights & caps MUST NOT invalidate cache and MUST recompute scores
    cfg_reweighted = AppConfig(
        scoring=ScoringConfig(
            deal_breaker_cap=10,
            weights=ScoringWeightsConfig(model=0.5, coverage=0.3, embedding=0.2),
        )
    )
    assert compute_settings_hash(cfg_reweighted.llm.get_step_config("score")) == base_hash
    p_rew = DummyProvider(cfg_reweighted, temp_db, payload)
    res_rew = p_rew.score(profile, job)
    assert p_rew.call_count == 0  # Cache hit!
    assert res_rew.model_score == 10
    # blended = 0.5*10 + 0.3*100 + 0.2*50 = 5 + 30 + 10 = 45
    assert res_rew.final_score == 45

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


def test_deal_breaker_verification_and_unverified_logging(temp_db: Database, caplog):
    profile = CVProfile(
        target_titles=["Backend Engineer"],
        skills=["Python"],
        deal_breakers=["No 24/7 on-call"],
        summary="Backend dev",
    )

    # 1. Exact substring (case-insensitive & whitespace-normalized) -> verified & capped
    job_verified = Job(
        id="j-db-ok",
        title="Backend Engineer",
        company="Example Corp",
        description="Build Python APIs.\nMandatory  24/7\nuncompensated ON-CALL rotation applies.",
        url="https://example.com/db1",
        source="greenhouse",
        embedding_score=0.8,
    )
    payload_ok = {
        "skills_match": "high",
        "seniority_match": "high",
        "location_ok": "high",
        "evidence": "Python role with 24/7 on-call.",
        "matched_skills": ["Python"],
        "missing_skills": [],
        "reason": "Violates on-call deal-breaker.",
        "deal_breaker_found": True,
        "deal_breaker_quote": "mandatory 24/7 uncompensated on-call rotation",
    }
    p1 = DummyProvider(AppConfig(), temp_db, payload_ok)
    res_ok = p1.score(profile, job_verified)
    assert res_ok.deal_breaker_found is True
    assert res_ok.deal_breaker_verified is True
    assert res_ok.unverified_deal_breaker is False
    assert res_ok.model_score == 25

    # 2. Fabricated quote -> ignored, counted as unverified_deal_breaker, never logs text
    secret_desc = "SECRET_JOB_BODY_TEXT Python role with zero on-call rotation."
    fabricated_quote = "FABRICATED_QUOTE_NOT_IN_POSTING"
    job_fake = Job(
        id="j-db-fake",
        title="Backend Engineer",
        company="Example Corp",
        description=secret_desc,
        url="https://example.com/db2",
        source="greenhouse",
        embedding_score=0.8,
    )
    payload_fake = {
        "skills_match": "high",
        "seniority_match": "high",
        "location_ok": "high",
        "evidence": "Python role.",
        "matched_skills": ["Python"],
        "missing_skills": [],
        "reason": "Good fit.",
        "deal_breaker_found": True,
        "deal_breaker_quote": fabricated_quote,
    }
    p2 = DummyProvider(AppConfig(), temp_db, payload_fake)
    with caplog.at_level(logging.WARNING):
        res_fake = p2.score(profile, job_fake)

    assert res_fake.deal_breaker_found is False
    assert res_fake.deal_breaker_verified is False
    assert res_fake.unverified_deal_breaker is True
    assert res_fake.deal_breaker_quote == ""
    assert res_fake.model_score == 100  # Not capped!
    assert "unverified_deal_breaker" in caplog.text
    assert "j-db-fake" in caplog.text
    assert secret_desc not in caplog.text
    assert fabricated_quote not in caplog.text


def test_matched_skills_requires_both_job_and_profile_and_safety_limit_counting(temp_db: Database):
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
        description="We need a Python developer who knows Docker and Rust. No Java required.",
        url="https://example.com/101",
        source="greenhouse",
        embedding_score=0.6,
    )

    llm_payload = {
        "skills_match": "high",
        "seniority_match": "high",
        "location_ok": "high",
        "evidence": "Requires Python and Docker, matching candidate profile.",
        # Kubernetes is not in job; Rust is in job but NOT in profile.skills!
        "matched_skills": ["Python", "Docker", "Kubernetes", "Rust"],
        "missing_skills": ["Go"],
        "reason": "X" * 400,  # Hits safety limit max_text_chars=400 exactly!
        "deal_breaker_found": False,
        "deal_breaker_quote": "",
    }

    provider = DummyProvider(config, temp_db, llm_payload)

    result = provider.score(profile, job)
    assert provider.call_count == 1
    assert result.safety_limit_hit is True
    assert result.dropped_skills_count == 2  # Kubernetes and Rust dropped
    assert result.matched_skills == ["Python", "Docker"]
    assert "Rust" not in result.matched_skills
    assert "Kubernetes" not in result.matched_skills
    assert result.model_score == 100
    assert result.final_score == result.score

    # Served from SQLite cache with safety_limit_hit preserved
    result_cached = provider.score(profile, job)
    assert provider.call_count == 1
    assert result_cached.score == result.score
    assert result_cached.matched_skills == result.matched_skills
    assert result_cached.dropped_skills_count == 2
    assert result_cached.safety_limit_hit is True


def test_score_jobs_fault_tolerant(temp_db: Database):
    config = AppConfig()
    profile = CVProfile(target_titles=["Dev"], skills=["Python"])

    j1 = Job(id="1", title="Job 1", company="A", url="u1", source="s", description="Python")
    j2 = Job(id="2", title="Job 2 (Fails)", company="B", url="u2", source="s", description="Python")
    j3 = Job(id="3", title="Job 3", company="C", url="u3", source="s", description="Python")

    provider = MagicMock(spec=BaseLLMProvider)
    provider.model_name = "test-model"

    # Job 1 succeeds (score 70), Job 2 raises Exception, Job 3 succeeds (score 90)
    res1 = MagicMock(score=70, final_score=70, unverified_deal_breaker=False)
    res3 = MagicMock(score=90, final_score=90, unverified_deal_breaker=False)

    def side_effect(prof: Any, job: Job):
        if job.id == "2":
            raise RuntimeError("API timeout")
        if job.id == "1":
            return res1
        return res3

    provider.score.side_effect = side_effect

    scored = score_jobs([j1, j2, j3], profile, provider)

    assert len(scored) == 2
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
            combined_err = "".join(call.args[0] for call in mock_stderr.call_args_list)
            assert "ollama pull missing-model:latest" in combined_err


def test_deal_breaker_prompt_wording_examples_and_prompt_version():
    profile = CVProfile(
        target_titles=["Backend Engineer"],
        skills=["Python"],
        deal_breakers=["unpaid overtime", "relocation outside Europe"],
        summary="Backend dev",
    )
    job = Job(
        id="j-db-wording",
        title="Backend Engineer",
        company="Example Corp",
        location="Berlin",
        description="Python role.",
        url="https://example.com/db-wording",
        source="greenhouse",
    )
    prompt = build_scoring_prompt(profile, job, "Python role.")
    assert "Deal-breakers are things the candidate refuses." in prompt
    assert (
        "A deal-breaker applies only if the job requires or includes it; "
        "a job that says it does NOT have it (for example 'no on-call') is fine"
    ) in prompt
    assert "Quote the job's own words, never the candidate's wording" in prompt
    assert "If you cannot copy a phrase from the job, set deal_breaker_found to false" in prompt
    assert "up to about 25 words" in prompt

    # Validate all few-shot examples against schema fields & deal-breaker conventions
    schema = build_scoring_schema(evidence_first=False)
    required_keys = set(schema["required"])
    for ex in FEW_SHOT_EXAMPLES:
        out = ex["output"]
        assert set(out.keys()) == required_keys
        LLMSubRatings.model_validate(
            {
                "skills_match": out["skills_match"],
                "seniority_match": out["seniority_match"],
                "location_ok": out["location_ok"],
            }
        )
        assert isinstance(out["deal_breaker_found"], bool)
        assert isinstance(out["deal_breaker_quote"], str)
        if out["deal_breaker_found"]:
            assert out["deal_breaker_quote"].strip() != ""
            assert verify_quote_in_text(out["deal_breaker_quote"], ex["job_summary"])
        else:
            assert out["deal_breaker_quote"] == ""

        # Few-shot profile_summary Deal Breakers use noun-phrase wording
        db_part = ex["profile_summary"].split("Deal Breakers:", 1)[1].strip()
        for item in [s.strip() for s in db_part.split(",") if s.strip()]:
            assert not item.startswith("No "), f"Example deal-breaker starts with No: {item!r}"
            assert not item.startswith("Requires "), f"Example deal-breaker starts with Requires: {item!r}"

    # Prompt version must differ from pre-clarification hashes
    assert compute_prompt_version(evidence_first=False) != "29c0db79fa11bbd0"
    assert compute_prompt_version(evidence_first=True) != "0f7ca63d21787ba3"
