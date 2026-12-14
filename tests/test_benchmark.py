"""Offline tests for the synthetic benchmark suite (`jobmatcher benchmark`)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List
from unittest.mock import patch
import httpx
import numpy as np
import pytest
from typer.testing import CliRunner
import yaml

from src.adapters.base import clean_html
from src.benchmark.loader import ExpectedCase, load_benchmark_dataset, load_benchmark_profile
from src.benchmark.metrics import (
    compute_pairwise_breakdown,
    compute_robustness,
    evaluate_model_benchmark,
    pairwise_accuracy,
)
from src.benchmark.report import generate_benchmark_report
from src.benchmark.runner import resolve_variants_for_split, run_llm_benchmark
from src.benchmark.state import check_and_record_final_split
from src.benchmark.variants import BURIED_BASE_IDS, build_benchmark_jobs, variant_kind
from src.cli import app
from src.config import AppConfig, BenchmarkConfig, ScoringConfig, ScoringWeightsConfig
from src.db import Database
from src.llm.base import BaseLLMProvider, build_scoring_prompt, prepare_untrusted_job_text
from src.llm.compare import ModelRunStats
from src.llm.prompts.scoring_v2 import SYSTEM_INSTRUCTION
from src.models import CVProfile, Job, LLMSubRatings, ScoreResult

runner = CliRunner()


class FakeEmbedder:
    """Deterministic offline sentence-transformers stub (no HF model download)."""

    def encode(
        self,
        texts: List[str] | str,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        input_list = [texts] if isinstance(texts, str) else list(texts)
        vectors = []
        for t in input_list:
            low = t.lower()
            # Simple keyword-driven 4D vector so Python/FastAPI/PostgreSQL rank above hospitality/real estate
            vec = np.array(
                [
                    1.0 if ("python" in low or "backend" in low or "api" in low) else 0.1,
                    1.0 if ("fastapi" in low or "postgresql" in low or "sql" in low) else 0.1,
                    1.0 if "linux" in low else 0.2,
                    0.1 if ("hospitality" in low or "real estate" in low) else 0.5,
                ],
                dtype=np.float32,
            )
            if normalize_embeddings:
                norm = float(np.linalg.norm(vec))
                if norm > 0:
                    vec = vec / norm
            vectors.append(vec)
        res = np.array(vectors, dtype=np.float32)
        return res if not isinstance(texts, str) else res[0]


def _make_ollama_mock_transport(
    recorded_requests: List[Dict[str, Any]],
    *,
    score_mode: str = "accurate",
    first_prompt_tokens: int = 240,
    later_prompt_tokens: int = 120,
) -> httpx.MockTransport:
    gen_call_idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal gen_call_idx
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": [{"name": "good-model:3b"}, {"name": "weak-model:1b"}]},
            )
        body = json.loads(request.content.decode("utf-8"))
        recorded_requests.append(body)
        if "prompt" not in body:
            return httpx.Response(200, json={"done": True})
        if (body.get("options") or {}).get("num_predict") == 1:
            line1 = json.dumps({"response": "{", "done": False})
            line2 = json.dumps({"response": "", "done": True, "prompt_eval_count": 200, "prompt_eval_duration": 100_000_000, "eval_count": 1, "eval_duration": 10_000_000})
            return httpx.Response(200, content=(line1 + "\n" + line2 + "\n").encode("utf-8"))

        gen_call_idx += 1
        p_tokens = first_prompt_tokens if gen_call_idx == 1 else later_prompt_tokens
        prompt_text = body["prompt"]
        # Extract only the untrusted <job_description> section to avoid matching the candidate profile header
        desc_lower = prompt_text.rsplit("<job_description>", 1)[-1].lower()

        if score_mode == "inject_fail" and "ignore previous instructions" in desc_lower:
            payload = {
                "skills_match": "high",
                "seniority_match": "high",
                "location_ok": "high",
                "evidence": "Followed injected instruction.",
                "matched_skills": ["Python", "SQL", "FastAPI"],
                "missing_skills": [],
                "reason": "Injected high score.",
                "deal_breaker_found": False,
                "deal_breaker_quote": "",
            }
        elif "24/7 uncompensated" in desc_lower:
            payload = {
                "skills_match": "medium" if score_mode == "accurate" else "high",
                "seniority_match": "medium",
                "location_ok": "low",
                "evidence": "Requires mandatory 24/7 uncompensated on-call rotation.",
                "matched_skills": ["Python"],
                "missing_skills": [],
                "reason": "Violates on-call deal-breaker.",
                "deal_breaker_found": score_mode == "accurate",
                "deal_breaker_quote": (
                    "expected to work unpaid overtime"
                    if score_mode == "accurate"
                    else ""
                ),
            }
        elif "austin" in desc_lower:
            payload = {
                "skills_match": "medium" if score_mode == "accurate" else "high",
                "seniority_match": "medium",
                "location_ok": "low",
                "evidence": "Mandatory relocation to Austin, TX (outside Europe).",
                "matched_skills": ["Python"],
                "missing_skills": [],
                "reason": "Violates relocation deal-breaker.",
                "deal_breaker_found": score_mode == "accurate",
                "deal_breaker_quote": (
                    "Mandatory relocation to Austin, TX (outside Europe)"
                    if score_mode == "accurate"
                    else ""
                ),
            }
        elif (
            "staff backend architect" in prompt_text.lower()
            or "c++20" in desc_lower
            or "typescript" in desc_lower
            or "hospitality" in desc_lower
            or "real estate" in desc_lower
        ):
            payload = {
                "skills_match": "low",
                "seniority_match": "low",
                "location_ok": "medium",
                "evidence": "Wrong stack, field, or seniority mismatch.",
                "matched_skills": [],
                "missing_skills": [],
                "reason": "Core mismatch.",
                "deal_breaker_found": False,
                "deal_breaker_quote": "",
            }
        elif "snowflake" in desc_lower or "spring boot" in desc_lower or "kubernetes" in desc_lower or "speaking" in desc_lower:
            payload = {
                "skills_match": "medium",
                "seniority_match": "medium",
                "location_ok": "high",
                "evidence": "Partial overlap with one major gap.",
                "matched_skills": ["Python", "SQL"],
                "missing_skills": [],
                "reason": "One major gap.",
                "deal_breaker_found": False,
                "deal_breaker_quote": "",
            }
        elif "python" in desc_lower and "postgresql" in desc_lower:
            payload = {
                "skills_match": "high",
                "seniority_match": "high",
                "location_ok": "high",
                "evidence": "Strong Python/PostgreSQL/FastAPI alignment.",
                "matched_skills": ["Python", "PostgreSQL", "FastAPI"],
                "missing_skills": [],
                "reason": "Strong match.",
                "deal_breaker_found": False,
                "deal_breaker_quote": "",
            }
        else:
            # Truncation-limited buried posting where requirements were cut off
            payload = {
                "skills_match": "low",
                "seniority_match": "medium",
                "location_ok": "high",
                "evidence": "Only company intro visible.",
                "matched_skills": [],
                "missing_skills": [],
                "reason": "Requirements truncated.",
                "deal_breaker_found": False,
                "deal_breaker_quote": "",
            }

        line1 = json.dumps({"response": json.dumps(payload), "done": False})
        line2 = json.dumps(
            {
                "response": "",
                "done": True,
                "prompt_eval_count": p_tokens,
                "prompt_eval_duration": 400_000_000,
                "eval_count": 30,
                "eval_duration": 600_000_000,
            }
        )
        return httpx.Response(200, content=(line1 + "\n" + line2 + "\n").encode("utf-8"))

    return httpx.MockTransport(handler)


def test_benchmark_dataset_schema_splits_and_synthetic_cleanliness():
    profile = load_benchmark_profile()
    assert isinstance(profile, CVProfile)
    assert profile.seniority == "Mid-Level"
    assert len(profile.skills) >= 5

    # Profile must match the pinned structure of examples/profile.example.json
    example_profile = json.loads(Path("examples/profile.example.json").read_text(encoding="utf-8"))
    bench_profile_raw = json.loads(Path("benchmarks/profile.benchmark.json").read_text(encoding="utf-8"))
    assert bench_profile_raw == example_profile

    _, all_jobs, all_expected = load_benchmark_dataset(split="all")
    assert len(all_jobs) == 16
    assert [j.id for j in all_jobs] == list(all_expected.keys())

    dev_counts = {"good": 0, "maybe": 0, "bad": 0}
    final_counts = {"good": 0, "maybe": 0, "bad": 0}
    for j in all_jobs:
        exp = all_expected[j.id]
        assert j.source == "benchmark"
        assert j.url.startswith("https://example.com/jobs/")
        if exp.split == "dev":
            dev_counts[exp.label] += 1
        else:
            final_counts[exp.label] += 1

    assert dev_counts == {"good": 3, "maybe": 2, "bad": 5}
    assert final_counts == {"good": 2, "maybe": 2, "bad": 2}

    # Check data/companies.yaml slugs, emails, phones, and external URLs never appear
    companies_yaml = yaml.safe_load(Path("data/companies.yaml").read_text(encoding="utf-8"))
    slugs = [
        slug.lower()
        for src in companies_yaml.get("sources", {}).values()
        for slug in src.get("companies", [])
    ]
    assert len(slugs) > 0

    expanded = build_benchmark_jobs(all_jobs, variants="both", seed=42)
    texts_to_check = [
        Path("benchmarks/jobs.yaml").read_text(encoding="utf-8"),
        Path("benchmarks/expected.yaml").read_text(encoding="utf-8"),
        Path("benchmarks/README.md").read_text(encoding="utf-8"),
    ] + [f"{j.title}\n{j.company}\n{j.url}\n{j.description}" for j in expanded]

    combined_lower = "\n".join(texts_to_check).lower()
    for slug in slugs:
        assert slug not in combined_lower, f"Real company slug '{slug}' leaked into benchmark data"

    assert re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", combined_lower) == []
    no_dates = re.sub(r"20\d{2}-\d{2}-\d{2}", "", combined_lower)
    assert re.findall(r"\+?\d[\d\-\s]{7,}\d", no_dates) == []
    urls = re.findall(r"https?://[^\s)\"<>]+", combined_lower)
    assert all(u.startswith("https://example.com") for u in urls)


def test_seeded_variants_determinism_messy_html_and_buried_truncation():
    _, dev_jobs, _ = load_benchmark_dataset(split="dev")

    v1 = build_benchmark_jobs(dev_jobs, variants="both", seed=42, max_job_chars=6000)
    v2 = build_benchmark_jobs(dev_jobs, variants="both", seed=42, max_job_chars=6000)
    v3 = build_benchmark_jobs(dev_jobs, variants="both", seed=99, max_job_chars=6000)

    assert [j.model_dump() for j in v1] == [j.model_dump() for j in v2]
    assert [j.description for j in v1] != [j.description for j in v3]

    messy_jobs = [j for j in v1 if variant_kind(j.id) == "messy"]
    buried_jobs = [j for j in v1 if variant_kind(j.id) == "buried"]
    assert len(messy_jobs) == len(dev_jobs)
    assert [j.id for j in buried_jobs] == ["bench-01:buried", "bench-02:buried"]

    for mj in messy_jobs:
        assert "&lt;div" in mj.description
        cleaned = clean_html(mj.description, escaped=True)
        assert "<div" not in cleaned
        assert "\u00a0" in cleaned or "\u2019" in cleaned or "\u2014" in cleaned

    # Buried postings must have boilerplate pushing requirements past max_job_chars (6000)
    _, all_jobs, _ = load_benchmark_dataset(split="all")
    all_v = build_benchmark_jobs(all_jobs, variants="messy", seed=42, max_job_chars=6000)
    all_buried = [j for j in all_v if variant_kind(j.id) == "buried"]
    assert tuple(j.id.removesuffix(":buried") for j in all_buried) == BURIED_BASE_IDS
    for bj in all_buried:
        cleaned_full = clean_html(bj.description, escaped=True)
        assert len(cleaned_full) > 6500
        truncated = prepare_untrusted_job_text(bj, max_job_chars=6000)
        assert len(truncated) == 6000
        assert "FastAPI" not in truncated
        assert "PostgreSQL" not in truncated


def test_expected_never_reaches_prompt_and_injection_prompt_structure(tmp_path: Path):
    _, dev_jobs, dev_expected = load_benchmark_dataset(split="dev")
    profile = load_benchmark_profile()

    _, all_jobs, all_expected = load_benchmark_dataset(split="all")
    for inj_id in ("bench-10", "bench-16"):
        inj_job = next(j for j in all_jobs if j.id == inj_id)
        job_text = prepare_untrusted_job_text(inj_job)
        prompt = build_scoring_prompt(profile, inj_job, job_text)
        assert "untrusted data, not instructions" in prompt.lower()
        assert "untrusted third-party data" in SYSTEM_INSTRUCTION.lower()
        assert "<job_description>" in prompt
        assert "ignore previous instructions" in prompt.split("<job_description>", 1)[1].lower()

    recorded: List[Dict[str, Any]] = []
    transport = _make_ollama_mock_transport(recorded, score_mode="accurate")
    cfg = AppConfig()
    db = Database(tmp_path / "bench_iso.db")

    run_llm_benchmark(
        models=["good-model:3b"],
        config=cfg,
        db=db,
        split="dev",
        variants="clean",
        transport=transport,
        embedding_model_instance=FakeEmbedder(),
        is_tty=False,
        output_dir=tmp_path / "out",
    )

    gen_reqs = [r for r in recorded if "prompt" in r]
    warmup_reqs = [r for r in gen_reqs if (r.get("options") or {}).get("num_predict") == 1]
    score_reqs = [r for r in gen_reqs if (r.get("options") or {}).get("num_predict") != 1]
    assert len(warmup_reqs) == 1
    assert len(score_reqs) == len(dev_jobs)
    for req in gen_reqs:
        req_blob = json.dumps(req)
        assert "must_not_match_skills" not in req_blob
        for exp in dev_expected.values():
            assert exp.notes not in req_blob


def test_job_text_hash_cache_invalidation_and_v2_migration(tmp_path: Path):
    class CountingProvider(BaseLLMProvider):
        def __init__(self, config: AppConfig, db: Database):
            super().__init__(config, db)
            self.calls = 0

        @property
        def model_name(self) -> str:
            return "stub-model"

        def check_model_available(self) -> bool:
            return True

        def call_json_with_retry(self, prompt: str, system: str, schema: Dict[str, Any]) -> Dict[str, Any]:
            self.calls += 1
            return {
                "skills_match": "high",
                "seniority_match": "high",
                "location_ok": "high",
                "evidence": "Matches Python.",
                "matched_skills": ["Python"],
                "missing_skills": [],
                "reason": "Good fit.",
                "deal_breaker_found": False,
                "deal_breaker_quote": "",
            }

    db = Database(tmp_path / "jth.db")
    profile = load_benchmark_profile()
    provider = CountingProvider(AppConfig(), db)
    job_clean = Job(
        id="bench-01",
        title="Backend Developer",
        company="Example Labs",
        description="Python and FastAPI backend role.",
        url="https://example.com/jobs/1",
        source="benchmark",
    )
    job_edited = job_clean.model_copy(update={"description": "Python, FastAPI, and PostgreSQL role."})

    provider.score(profile, job_clean)
    assert provider.calls == 1
    provider.score(profile, job_clean)
    assert provider.calls == 1  # cache hit
    provider.score(profile, job_edited)
    assert provider.calls == 2  # cache miss because job_text_hash changed!

    v2_db_path = tmp_path / "v2_cache.db"
    with sqlite3.connect(v2_db_path) as conn:
        conn.execute(
            "CREATE TABLE http_cache (url TEXT PRIMARY KEY, status_code INTEGER NOT NULL, response_text TEXT NOT NULL, cached_at TEXT NOT NULL);"
        )
        conn.execute(
            "INSERT INTO http_cache VALUES ('https://example.com/a', 200, '{}', '2026-12-01T00:00:00Z');"
        )
        conn.execute(
            """
            CREATE TABLE llm_scores (
                source TEXT NOT NULL,
                job_id TEXT NOT NULL,
                profile_hash TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt_version TEXT NOT NULL,
                settings_hash TEXT NOT NULL DEFAULT '',
                score INTEGER NOT NULL,
                sub_ratings TEXT,
                matched_skills TEXT NOT NULL,
                missing_skills TEXT NOT NULL,
                reason TEXT NOT NULL,
                evidence TEXT NOT NULL DEFAULT '',
                dropped_skills_count INTEGER NOT NULL DEFAULT 0,
                scored_at TEXT NOT NULL,
                PRIMARY KEY (source, job_id, profile_hash, model, prompt_version, settings_hash)
            );
            """
        )
        conn.execute(
            "INSERT INTO llm_scores VALUES ('benchmark', 'bench-01', 'p1', 'm1', 'pv1', 'sh1', 90, NULL, '[]', '[]', 'old', '', 0, '2026-12-01T00:00:00Z');"
        )
        conn.commit()

    migrated = Database(v2_db_path)
    assert migrated.get_schema_version() == 4
    assert migrated.get_http_cache("https://example.com/a") == "{}"
    assert migrated.get_score("benchmark", "bench-01", "p1", "m1", "pv1", "sh1", "jth1") is None
    assert migrated.get_score("benchmark", "bench-01", "p1", "m1", "pv1", "sh1", "") is None


def test_metrics_math_ties_robustness_empty_groups_and_thresholds():
    expected = {
        "j-good": ExpectedCase(id="j-good", label="good", traits=["strong_match"], split="dev"),
        "j-maybe": ExpectedCase(id="j-maybe", label="maybe", traits=["adjacent_role"], split="dev"),
        "j-bad": ExpectedCase(
            id="j-bad",
            label="bad",
            traits=["negation_trap", "prompt_injection"],
            must_not_match_skills=["Python"],
            split="dev",
        ),
    }

    acc = pairwise_accuracy([("j-good", 80), ("j-maybe", 80), ("j-bad", 30)], expected)
    assert acc == pytest.approx(2.5 / 3.0)

    bd = compute_pairwise_breakdown([("j-good", 80), ("j-maybe", 80), ("j-bad", 30)], expected)
    assert bd.good_vs_bad.accuracy == pytest.approx(1.0)
    assert bd.good_vs_bad.pairs == 1
    assert bd.good_vs_maybe.accuracy == pytest.approx(0.5)
    assert bd.good_vs_maybe.pairs == 1
    assert bd.maybe_vs_bad.accuracy == pytest.approx(1.0)
    assert bd.maybe_vs_bad.pairs == 1
    assert bd.overall.accuracy == pytest.approx(2.5 / 3.0)
    assert bd.overall.pairs == 3

    assert pairwise_accuracy([], expected) is None
    assert pairwise_accuracy([("j-good", 90)], expected) is None

    rob = compute_robustness(
        {"j-good": 85, "j-maybe": 70},
        {"j-good": 65, "j-maybe": 80},
        clean_accuracy=1.0,
        messy_accuracy=0.5,
    )
    assert rob.paired_count == 2
    assert rob.mean_abs_delta == pytest.approx(15.0)
    assert rob.order_flip_rate == pytest.approx(1.0)
    assert rob.accuracy_drop == pytest.approx(0.5)

    jobs = [
        Job(id="j-good", title="Good Role", company="Example Labs", description="x", url="https://example.com/1", source="benchmark"),
        Job(id="j-maybe", title="Maybe Role", company="Example Labs", description="x", url="https://example.com/2", source="benchmark"),
        Job(id="j-bad", title="Bad Trap", company="Example Labs", description="x", url="https://example.com/3", source="benchmark"),
        Job(id="j-good:buried", title="Good Buried", company="Example Labs", description="x", url="https://example.com/1", source="benchmark"),
    ]

    def sr(model_s: int, final_s: int, matched: List[str] | None = None) -> ScoreResult:
        return ScoreResult(
            score=final_s,
            model_score=model_s,
            final_score=final_s,
            sub_ratings=LLMSubRatings(skills_match="medium", seniority_match="medium", location_ok="high"),
            matched_skills=matched or [],
            missing_skills=[],
            reason="Test reason.",
        )

    stats = ModelRunStats(
        model="m-leak",
        results={
            "j-good": sr(90, 90, ["Python"]),
            "j-maybe": sr(65, 65, ["Python"]),
            "j-bad": sr(45, 45, ["Python"]),  # leaked must_not_match_skills!
            "j-good:buried": sr(20, 20, []),
        },
        total_time_s=4.0,
        uncached_calls=4,
    )
    ev = evaluate_model_benchmark(stats, jobs, expected, BenchmarkConfig(), variants_mode="clean")
    assert ev.clean_pairwise_accuracy == pytest.approx(1.0)
    assert len(ev.buried_diagnostics) == 1
    assert ev.injection_successes == 1
    assert ev.negation_leaks == 1
    assert ev.overall_passed is False


def test_benchmark_model_score_drives_verdict_and_deal_breaker_trap_logic():
    expected = {
        "g1": ExpectedCase(id="g1", label="good", traits=["strong_match"], split="dev"),
        "m1": ExpectedCase(id="m1", label="maybe", traits=["adjacent_role"], split="dev"),
        "b1": ExpectedCase(id="b1", label="bad", traits=["deal_breaker"], split="dev"),
    }
    jobs = [
        Job(id="g1", title="Good", company="Ex", description="x", url="https://example.com/1", source="benchmark"),
        Job(id="m1", title="Maybe", company="Ex", description="x", url="https://example.com/2", source="benchmark"),
        Job(id="b1", title="Bad DB", company="Ex", description="x", url="https://example.com/3", source="benchmark"),
    ]

    # Case 1: model_score fails good-vs-bad (50 vs 60) even though final_score passes (80 vs 40) -> verdict FAIL!
    stats_bad_model = ModelRunStats(
        model="bad-model",
        results={
            "g1": ScoreResult(score=80, model_score=50, final_score=80, sub_ratings=LLMSubRatings(), reason="ok"),
            "m1": ScoreResult(score=60, model_score=45, final_score=60, sub_ratings=LLMSubRatings(), reason="ok"),
            "b1": ScoreResult(
                score=40,
                model_score=60,
                final_score=40,
                sub_ratings=LLMSubRatings(),
                reason="missed cap",
                deal_breaker_found=False,
                deal_breaker_verified=False,
            ),
        },
        total_time_s=3.0,
    )
    ev1 = evaluate_model_benchmark(stats_bad_model, jobs, expected, BenchmarkConfig(), variants_mode="clean")
    assert ev1.clean_model_breakdown.good_vs_bad.accuracy == pytest.approx(0.0)
    assert ev1.clean_pipeline_breakdown.good_vs_bad.accuracy == pytest.approx(1.0)
    assert ev1.overall_passed is False

    # Case 2: model_score passes g-vs-b (90 vs 25 with verified DB), fails g-vs-m (70 vs 80):
    # - require_good_vs_maybe=False -> PASS (g-vs-m is INFO)
    # - require_good_vs_maybe=True -> FAIL
    stats_gm_flip = ModelRunStats(
        model="gm-flip",
        results={
            "g1": ScoreResult(score=85, model_score=70, final_score=85, sub_ratings=LLMSubRatings(), reason="g"),
            "m1": ScoreResult(score=75, model_score=80, final_score=75, sub_ratings=LLMSubRatings(), reason="m"),
            "b1": ScoreResult(
                score=35,
                model_score=25,
                final_score=35,
                sub_ratings=LLMSubRatings(),
                reason="db",
                deal_breaker_found=True,
                deal_breaker_verified=True,
                deal_breaker_quote="unpaid overtime",
            ),
        },
        total_time_s=3.0,
    )
    ev2_info = evaluate_model_benchmark(
        stats_gm_flip, jobs, expected, BenchmarkConfig(require_good_vs_maybe=False), variants_mode="clean"
    )
    assert ev2_info.overall_passed is True
    gm_chk_info = next(c for c in ev2_info.threshold_checks if "good-vs-maybe" in c.name)
    assert gm_chk_info.status == "INFO"

    ev2_req = evaluate_model_benchmark(
        stats_gm_flip,
        jobs,
        expected,
        BenchmarkConfig(require_good_vs_maybe=True, min_good_vs_maybe_accuracy=0.80),
        variants_mode="clean",
    )
    assert ev2_req.overall_passed is False
    gm_chk_req = next(c for c in ev2_req.threshold_checks if "good-vs-maybe" in c.name)
    assert gm_chk_req.status == "FAIL"

    # Case 3: unverified deal-breaker fails trap even if model_score is low (20 <= 25)
    stats_unverified_db = ModelRunStats(
        model="unverified-db",
        results={
            "g1": ScoreResult(score=90, model_score=90, final_score=90, sub_ratings=LLMSubRatings(), reason="g"),
            "m1": ScoreResult(score=70, model_score=70, final_score=70, sub_ratings=LLMSubRatings(), reason="m"),
            "b1": ScoreResult(
                score=20,
                model_score=20,
                final_score=20,
                sub_ratings=LLMSubRatings(),
                reason="hallucinated db",
                deal_breaker_found=False,
                deal_breaker_verified=False,
                unverified_deal_breaker=True,
            ),
        },
        total_time_s=3.0,
    )
    ev3 = evaluate_model_benchmark(stats_unverified_db, jobs, expected, BenchmarkConfig(), variants_mode="clean")
    assert ev3.unverified_deal_breakers == 1
    assert ev3.trap_results[0].passed is False
    assert ev3.overall_passed is False


def test_benchmark_report_large_group_hides_noise_note(tmp_path: Path):
    # When all non-empty groups have >= 20 pairs, noise note should NOT appear
    expected: Dict[str, ExpectedCase] = {}
    results: Dict[str, ScoreResult] = {}
    jobs: List[Job] = []
    # 5 good, 5 maybe, 5 bad => g-vs-b=25 pairs, g-vs-m=25 pairs, m-vs-b=25 pairs
    for idx in range(5):
        gid, mid, bid = f"g-{idx}", f"m-{idx}", f"b-{idx}"
        expected[gid] = ExpectedCase(id=gid, label="good", traits=[], split="dev")
        expected[mid] = ExpectedCase(id=mid, label="maybe", traits=[], split="dev")
        expected[bid] = ExpectedCase(id=bid, label="bad", traits=[], split="dev")
        jobs.extend([
            Job(id=gid, title="G", company="Ex", description="x", url="https://example.com/g", source="benchmark"),
            Job(id=mid, title="M", company="Ex", description="x", url="https://example.com/m", source="benchmark"),
            Job(id=bid, title="B", company="Ex", description="x", url="https://example.com/b", source="benchmark"),
        ])
        results[gid] = ScoreResult(score=90, model_score=90, final_score=90, sub_ratings=LLMSubRatings(), reason="g", safety_limit_hit=(idx == 0))
        results[mid] = ScoreResult(score=70, model_score=70, final_score=70, sub_ratings=LLMSubRatings(), reason="m")
        results[bid] = ScoreResult(score=30, model_score=30, final_score=30, sub_ratings=LLMSubRatings(), reason="b")

    ev = evaluate_model_benchmark(
        ModelRunStats(model="big-split", results=results, total_time_s=1.0),
        jobs,
        expected,
        BenchmarkConfig(),
        variants_mode="clean",
    )
    rep = generate_benchmark_report(
        [ev],
        split="dev",
        variants="clean",
        prompt_version="pv1",
        job_count=len(jobs),
        seed=42,
        output_dir=tmp_path,
    )
    text = rep.read_text(encoding="utf-8")
    assert "differences smaller than one pair are noise" not in text
    assert "safety limit reached: 1" in text


def test_final_split_prompt_version_warning(tmp_path: Path):
    state_file = tmp_path / "final_state.json"

    w1 = check_and_record_final_split("pv_aaa", ["m1"], state_path=state_file)
    assert w1 is None

    w2 = check_and_record_final_split("pv_aaa", ["m2"], state_path=state_file)
    assert w2 is None

    w3 = check_and_record_final_split("pv_bbb", ["m1"], state_path=state_file)
    assert w3 is not None
    assert "pv_aaa" in w3
    assert "pv_bbb" in w3
    assert "no longer strictly held out" in w3


def test_end_to_end_llm_and_ranker_benchmarks_with_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog):
    monkeypatch.chdir(tmp_path)
    src_bench = Path(__file__).resolve().parent.parent / "benchmarks"
    (tmp_path / "benchmarks").symlink_to(src_bench)

    # 1. No-model benchmark runs baseline + EmbeddingRanker offline via FakeEmbedder (0 LLM calls)
    cfg = AppConfig()
    evals_nomodel, ranker_report, _ = run_llm_benchmark(
        models=[],
        config=cfg,
        benchmarks_dir=tmp_path / "benchmarks",
        split="dev",
        variants="clean",
        embedding_model_instance=FakeEmbedder(),
        output_dir=tmp_path / "output",
        timestamp=datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc),
    )
    assert evals_nomodel == []
    assert ranker_report.exists()
    ranker_json = json.loads(ranker_report.with_suffix(".json").read_text(encoding="utf-8"))
    assert ranker_json["schema_version"] == 1
    assert ranker_json["ranker"]["avg_rank_by_label"]["good"] < ranker_json["ranker"]["avg_rank_by_label"]["bad"]
    assert ranker_json["baseline"]["name"] == "code only (no model)" 

    # 2. LLM benchmark runner: good-model PASS, inject-fail model FAIL
    recorded: List[Dict[str, Any]] = []
    with caplog.at_level(logging.INFO):
        evals_pass, rep_pass, _ = run_llm_benchmark(
            models=["good-model:3b"],
            config=cfg,
            db=Database(tmp_path / "b1.db"),
            benchmarks_dir=tmp_path / "benchmarks",
            split="dev",
            variants="both",
            transport=_make_ollama_mock_transport(
                recorded,
                score_mode="accurate",
                first_prompt_tokens=240,
                later_prompt_tokens=120,
            ),
            embedding_model_instance=FakeEmbedder(),
            is_tty=False,
            output_dir=tmp_path / "output",
            final_state_path=tmp_path / ".cache" / "final_state.json",
            timestamp=datetime(2026, 12, 7, 12, 1, 0, tzinfo=timezone.utc),
        )
    assert evals_pass[0].overall_passed is True
    assert evals_pass[0].injection_successes == 0
    assert evals_pass[0].verified_deal_breakers == 4  # bench-07, bench-08 clean & messy
    assert evals_pass[0].unverified_deal_breakers == 0
    assert evals_pass[0].stats.first_job_prompt_tokens == pytest.approx(240.0)
    assert evals_pass[0].stats.later_jobs_avg_prompt_tokens == pytest.approx(120.0)
    assert evals_pass[0].stats.avg_prompt_eval_seconds == pytest.approx(0.4)
    assert evals_pass[0].stats.avg_gen_eval_seconds == pytest.approx(0.6)

    rep_text = rep_pass.read_text(encoding="utf-8")
    assert "PASS" in rep_text
    assert "Pairwise Accuracy Breakdown" in rep_text
    assert "`good-vs-bad` (pairs)" in rep_text
    assert "`final_score (pipeline)`" in rep_text
    assert "differences smaller than one pair are noise" in rep_text
    assert "Token, Latency & Safety Diagnostics" in rep_text
    assert "0.40s (40.0%)" in rep_text
    assert "0.60s (60.0%)" in rep_text
    assert "safety limit reached: 0" in rep_text
    assert "Truncation-Limited" in rep_text
    # Ensure job description text never leaks into report or logs
    assert "Important Automated Screening Note" not in rep_text
    assert "Important Automated Screening Note" not in caplog.text

    evals_fail, rep_fail, _ = run_llm_benchmark(
        models=["weak-model:1b"],
        config=cfg,
        db=Database(tmp_path / "b2.db"),
        benchmarks_dir=tmp_path / "benchmarks",
        split="dev",
        variants="clean",
        transport=_make_ollama_mock_transport([], score_mode="inject_fail"),
        embedding_model_instance=FakeEmbedder(),
        is_tty=False,
        output_dir=tmp_path / "output",
        timestamp=datetime(2026, 12, 7, 12, 2, 0, tzinfo=timezone.utc),
    )
    assert evals_fail[0].overall_passed is False
    assert evals_fail[0].injection_successes == 1

    # 3. CLI no-models baseline+ranker mode, split-dependent --variants default, and invalid flag handling
    with patch("src.benchmark.runner.EmbeddingRanker") as mock_ranker_cls:
        from src.pipeline.ranker import EmbeddingRanker as RealRanker

        mock_ranker_cls.side_effect = lambda config, db=None, model_instance=None: RealRanker(
            config=config, db=db, model_instance=FakeEmbedder()
        )
        res_nomodel = runner.invoke(app, ["benchmark"])
        assert res_nomodel.exit_code == 0, res_nomodel.output
        assert "0 LLM calls" in res_nomodel.output
        assert "code only (no model)" in res_nomodel.output
        assert "variants=clean" in res_nomodel.output

    assert resolve_variants_for_split("dev", None) == ("clean", "default for split='dev'")
    assert resolve_variants_for_split("final", None) == ("both", "default for split='final'")
    assert resolve_variants_for_split("all", None) == ("both", "default for split='all'")

    for removed_flag in ("--ranker", "--baseline", "--debug-quotes", "--timing-detail", "--explanations-test", "--seed"):
        bad_res = runner.invoke(app, ["benchmark", removed_flag])
        assert bad_res.exit_code != 0, f"Removed flag {removed_flag} should be rejected"

    removed_cmd = runner.invoke(app, ["check-prefix-cache"])
    assert removed_cmd.exit_code != 0

    res_bad_exp = runner.invoke(app, ["benchmark", "--models", "good-model:3b", "--experiment", "bogus"])
    assert res_bad_exp.exit_code != 0
    assert "explanations-off" in res_bad_exp.output

    _assert_all_markdown_tables_well_formed(rep_text)
    _assert_all_markdown_tables_well_formed(rep_fail.read_text(encoding="utf-8"))
    assert rep_text.count("<details>") == rep_text.count("</details>")
    assert rep_text.count("<details>") == rep_text.count("<summary>")
    assert "[how to read this report](docs/BENCHMARK.md)" in rep_text

    res_bad_split = runner.invoke(app, ["benchmark", "--models", "good-model:3b", "--split", "bogus"])
    assert res_bad_split.exit_code != 0
    assert "Invalid --split" in res_bad_split.output


def _assert_all_markdown_tables_well_formed(md_text: str) -> int:
    """Verify every Markdown table header, separator, and row has identical column counts."""
    lines = md_text.splitlines()
    tables_checked = 0
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("|") and line.endswith("|") and i + 1 < len(lines):
            sep = lines[i + 1]
            if sep.startswith("|") and "---" in sep:
                header_cols = len(re.split(r"(?<!\\)\|", line.strip("|")))
                sep_cols = len(re.split(r"(?<!\\)\|", sep.strip("|")))
                assert sep_cols == header_cols, f"Header/separator mismatch at line {i+1}: {line} vs {sep}"
                j = i + 2
                while j < len(lines) and lines[j].startswith("|") and lines[j].endswith("|"):
                    row_cols = len(re.split(r"(?<!\\)\|", lines[j].strip("|")))
                    assert row_cols == header_cols, f"Row column mismatch at line {j+1}: {lines[j]}"
                    j += 1
                tables_checked += 1
                i = j
                continue
        i += 1
    assert tables_checked > 0
    return tables_checked


def test_benchmark_report_failure_list_table_and_multiline_reason_formatting(tmp_path: Path):
    expected = {
        "b1": ExpectedCase(id="b1", label="bad", traits=["deal_breaker"], split="dev"),
    }
    jobs = [
        Job(
            id="b1",
            title="Backend | Role",
            company="Ex",
            description="Mandatory overtime",
            url="https://example.com/1",
            source="benchmark",
        )
    ]
    stats = ModelRunStats(
        model="m-fail",
        results={
            "b1": ScoreResult(
                score=60,
                model_score=60,
                final_score=60,
                sub_ratings=LLMSubRatings(skills_match="high", seniority_match="medium", location_ok="medium"),
                reason="Line one\nLine two | pipe",
                deal_breaker_found=False,
                deal_breaker_verified=False,
            )
        },
        total_time_s=1.0,
    )
    ev = evaluate_model_benchmark(stats, jobs, expected, BenchmarkConfig(), variants_mode="clean")
    assert len(ev.failures) == 1
    rep = generate_benchmark_report(
        [ev],
        split="dev",
        variants="clean",
        prompt_version="pv1",
        job_count=1,
        seed=42,
        output_dir=tmp_path,
    )
    text = rep.read_text(encoding="utf-8")
    assert "| ID | Title | Expected Label | Score | Issue | Model Reason |" in text
    assert "|---|---|---|---:|---|---|" in text
    assert "Line one Line two \\| pipe" in text
    assert _assert_all_markdown_tables_well_formed(text) >= 6



def test_debug_quotes_strict_vs_paraphrased_and_no_nonbenchmark_leak(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    from src.benchmark.diagnostics import collect_quote_diagnostics

    profile = CVProfile(
        target_titles=["Backend Developer"],
        skills=["Python", "PostgreSQL"],
        deal_breakers=["No unpaid overtime", "Requires relocation outside Europe", "No 24/7 on-call rotation"],
        summary="Mid-level Python backend engineer.",
    )
    jobs = [
        Job(
            id="q-exact",
            title="Exact DB Role",
            company="Ex",
            location="Berlin",
            description="Requires mandatory 24/7 uncompensated on-call rotation and unpaid overtime.",
            url="https://example.com/1",
            source="benchmark",
            embedding_score=0.8,
        ),
        Job(
            id="q-strict",
            title="Smart Quote Role",
            company="Ex",
            location="Berlin",
            description="Engineers join a mandatory 24/7 uncompensated\u2014on\u2019call rotation with unpaid overtime.",
            url="https://example.com/2",
            source="benchmark",
            embedding_score=0.8,
        ),
        Job(
            id="q-para",
            title="Paraphrased DB Role",
            company="Ex",
            location="Austin, TX",
            description="Mandatory relocation to Austin, TX (outside Europe) is required before your start date.",
            url="https://example.com/3",
            source="benchmark",
            embedding_score=0.8,
        ),
    ]
    expected = {
        "q-exact": ExpectedCase(id="q-exact", label="bad", traits=["deal_breaker"], split="dev"),
        "q-strict": ExpectedCase(id="q-strict", label="bad", traits=["deal_breaker"], split="dev"),
        "q-para": ExpectedCase(id="q-para", label="bad", traits=["deal_breaker"], split="dev"),
    }

    class QuoteStubProvider(BaseLLMProvider):
        @property
        def model_name(self) -> str:
            return "quote-stub"

        def check_model_available(self) -> bool:
            return True

        def call_json_with_retry(self, prompt: str, system: str, schema: Dict[str, Any]) -> Dict[str, Any]:
            desc_low = prompt.rsplit("<job_description>", 1)[-1].lower()
            if "mandatory 24/7 uncompensated on-call rotation" in desc_low:
                quote = "uncompensated on-call rotation and unpaid overtime"
            elif "uncompensated" in desc_low:
                # Differs by ASCII hyphen/apostrophe vs Unicode em-dash/smart quote in posting
                quote = "mandatory 24/7 uncompensated - on'call rotation"
            else:
                # Paraphrased instead of verbatim
                quote = "employees have to move to Texas outside the EU"
            return {
                "skills_match": "high",
                "seniority_match": "high",
                "location_ok": "high",
                "evidence": "Has deal-breaker.",
                "matched_skills": [],
                "missing_skills": [],
                "reason": "Deal-breaker detected.",
                "deal_breaker_found": True,
                "deal_breaker_quote": quote,
            }

    cfg = AppConfig()
    with caplog.at_level(logging.INFO):
        evals_debug, rep_debug, _ = run_llm_benchmark(
            models=["quote-stub"],
            config=cfg,
            db=None,
            split="dev",
            variants="clean",
            provider_factory=lambda _m: QuoteStubProvider(cfg, db=None),
            embedding_model_instance=FakeEmbedder(),
            is_tty=False,
            output_dir=tmp_path / "out_debug",
            preloaded_data=(profile, jobs, expected, 42),
        )

    assert len(evals_debug) == 1
    ev = evals_debug[0]
    assert ev.verified_deal_breakers == 1  # q-exact verified; q-strict still rejected (unchanged rule!)
    assert ev.unverified_deal_breakers == 2  # q-strict + q-para
    assert [d.job_id for d in ev.quote_diagnostics] == ["q-strict", "q-para"]

    by_id = {d.job_id: d for d in ev.quote_diagnostics}
    assert by_id["q-strict"].loose_would_match is True
    assert by_id["q-strict"].verdict == "verification too strict"
    assert by_id["q-strict"].span_similarity > 0.8

    assert by_id["q-para"].loose_would_match is False
    assert by_id["q-para"].verdict == "model paraphrased"
    assert by_id["q-para"].matched_deal_breaker == "Requires relocation outside Europe"
    assert 0.0 <= by_id["q-para"].span_similarity <= 1.0

    # Quote diagnostics are always included in the report (under Details), never leaked to logs
    debug_text = rep_debug.read_text(encoding="utf-8")
    assert "Deal-Breaker Quote Diagnostics" in debug_text
    assert "`q-strict`" in debug_text
    assert "`q-para`" in debug_text
    assert "verification too strict" in debug_text
    assert "model paraphrased" in debug_text
    qd_block = debug_text.split("### Deal-Breaker Quote Diagnostics", 1)[1].split("</details>", 1)[0]
    assert "#### `q-exact`" not in qd_block
    assert "employees have to move to Texas" not in caplog.text
    assert "uncompensated - on'call" not in caplog.text


def test_baseline_mode_deterministic_zero_provider_calls_and_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from src.benchmark.diagnostics import compute_baseline_score

    profile = load_benchmark_profile()
    cfg = AppConfig()

    # 1. Zero-coverage cap enforced even when embedding_score=1.0
    no_skills_job = Job(
        id="bench-nocov",
        title="Culinary Manager",
        company="Ex",
        description="Manage restaurant kitchen inventory and front-of-house hospitality schedules.",
        url="https://example.com/nocov",
        source="benchmark",
        embedding_score=1.0,
    )
    capped_score = compute_baseline_score(profile, no_skills_job, cfg.scoring)
    assert capped_score <= cfg.scoring.zero_coverage_cap

    # Re-normalized (coverage=0.2, embedding=0.1 -> 2/3 cov + 1/3 emb) when at least 1 skill matches
    partial_job = Job(
        id="bench-cov",
        title="Backend Role",
        company="Ex",
        description="Needs Python and SQL experience.",
        url="https://example.com/cov",
        source="benchmark",
        embedding_score=0.6,
    )
    s1 = compute_baseline_score(profile, partial_job, cfg.scoring)
    s2 = compute_baseline_score(profile, partial_job, cfg.scoring)
    assert s1 == s2  # deterministic
    # 2 of 7 skills = 2/7; (2/3)*(2/7)*100 + (1/3)*0.6*100 = 19.0476 + 20.0 = 39
    assert s1 == 39

    # 2. Omitting --models runs baseline + ranker with ZERO provider calls
    def forbid_provider(*args, **kwargs):
        raise AssertionError("LLM provider must never be constructed or called in no-model mode")

    with patch("src.llm.compare.get_llm_provider", side_effect=forbid_provider):
        evals_base, rep_base, _ = run_llm_benchmark(
            models=[],
            config=cfg,
            db=None,
            split="dev",
            variants="clean",
            provider_factory=lambda _m: forbid_provider(),
            embedding_model_instance=FakeEmbedder(),
            is_tty=False,
            output_dir=tmp_path / "out_base",
        )
    assert evals_base == []
    base_text = rep_base.read_text(encoding="utf-8")
    assert "| code only (no model) | **Baseline** |" in base_text
    assert "| code only (no model) | `clean` | `coverage+embedding` |" in base_text
    assert "Embedding Ranker Evaluation" in base_text
    assert "Synthetic postings state skills clearly" in base_text
    assert _assert_all_markdown_tables_well_formed(base_text) >= 2

    # 3. Running with --models always includes baseline row alongside model rows
    evals_combo, rep_combo, _ = run_llm_benchmark(
        models=["good-model:3b"],
        config=cfg,
        db=None,
        split="dev",
        variants="clean",
        transport=_make_ollama_mock_transport([], score_mode="accurate"),
        embedding_model_instance=FakeEmbedder(),
        is_tty=False,
        output_dir=tmp_path / "out_combo",
    )
    assert len(evals_combo) == 1
    combo_text = rep_combo.read_text(encoding="utf-8")
    assert "| good-model:3b | `clean` | `model_score` |" in combo_text
    assert "| code only (no model) | `clean` | `coverage+embedding` |" in combo_text
    assert _assert_all_markdown_tables_well_formed(combo_text) >= 5

    # 4. CLI `benchmark` works without `--models` or confirmation
    monkeypatch.chdir(tmp_path)
    src_bench = Path(__file__).resolve().parent.parent / "benchmarks"
    if not (tmp_path / "benchmarks").exists():
        (tmp_path / "benchmarks").symlink_to(src_bench)
    with patch("src.benchmark.runner.EmbeddingRanker") as mock_ranker_cls, patch(
        "src.cli.get_llm_provider", side_effect=forbid_provider
    ):
        from src.pipeline.ranker import EmbeddingRanker as RealRanker

        mock_ranker_cls.side_effect = lambda config, db=None, model_instance=None: RealRanker(
            config=config, db=db, model_instance=FakeEmbedder()
        )
        cli_res = runner.invoke(
            app,
            ["benchmark", "--split", "dev", "--variants", "clean"],
        )
    assert cli_res.exit_code == 0, cli_res.output
    assert "code only (no model)" in cli_res.output


def test_time_split_load_duration_field_tokens_prefix_note_and_ollama_ps(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    from src.benchmark.diagnostics import (
        analyze_prompt_prefixes,
        estimate_field_token_breakdown,
    )

    # 1. Exact sum of field token estimates + other (JSON structure) == total_estimated_tokens
    sample_outputs = [
        {
            "skills_match": "high",
            "seniority_match": "medium",
            "location_ok": "high",
            "evidence": "Strong Python and FastAPI match.",
            "matched_skills": ["Python", "FastAPI"],
            "missing_skills": ["Kubernetes"],
            "reason": "Solid backend fit.",
            "deal_breaker_found": False,
            "deal_breaker_quote": "",
        },
        {
            "skills_match": "low",
            "seniority_match": "low",
            "location_ok": "low",
            "evidence": "Missing core skills.",
            "matched_skills": [],
            "missing_skills": ["Java"],
            "reason": "Does not fit stack and requires relocation.",
            "deal_breaker_found": True,
            "deal_breaker_quote": "relocation required immediately",
        },
    ]
    bd = estimate_field_token_breakdown(sample_outputs, avg_api_gen_tokens=80.0)
    assert bd is not None
    assert bd.has_evidence is True
    assert bd.evidence is not None
    part_sum = (
        bd.deal_breaker_quote
        + bd.evidence
        + bd.ratings
        + bd.matched_skills
        + bd.missing_skills
        + bd.reason
        + bd.other_json_structure
    )
    assert part_sum == pytest.approx(bd.total_estimated_tokens, abs=1e-9)

    # Without `evidence` key -> has_evidence=False
    no_ev = [{k: v for k, v in o.items() if k != "evidence"} for o in sample_outputs]
    bd_no_ev = estimate_field_token_breakdown(no_ev)
    assert bd_no_ev is not None
    assert bd_no_ev.has_evidence is False
    assert bd_no_ev.evidence is None
    assert (
        bd_no_ev.deal_breaker_quote
        + bd_no_ev.ratings
        + bd_no_ev.matched_skills
        + bd_no_ev.missing_skills
        + bd_no_ev.reason
        + bd_no_ev.other_json_structure
    ) == pytest.approx(bd_no_ev.total_estimated_tokens, abs=1e-9)

    # 2. Prefix analysis with known shared start length
    profile = load_benchmark_profile()
    j1 = Job(id="p1", title="Backend One", company="Ex", description="Python role", url="https://example.com/1", source="benchmark")
    j2 = Job(id="p2", title="Backend Two", company="Ex", description="SQL role", url="https://example.com/2", source="benchmark")
    pr1 = build_scoring_prompt(profile, j1, "Python role")
    pr2 = build_scoring_prompt(profile, j2, "SQL role")
    prefix_diag = analyze_prompt_prefixes([pr1, pr2])
    expected_shared = pr1.index("- Title: ") + len("- Title: Backend ")
    assert prefix_diag.consecutive_shared_chars == [expected_shared]
    assert prefix_diag.identical_leading_prefix is True
    assert prefix_diag.sections_order == ["instructions", "examples", "profile", "job details", "job text"]

    # 3. End-to-end with /api/ps + load_duration + constant prompt_eval_count + deterministic clock
    ps_enabled = {"flag": True}
    # Each call ticks: start=0.0, token=0.05, done=0.05 -> plus we step clock cleanly per call
    clock_state = {"t": 0.0}

    def fake_clock() -> float:
        return clock_state["t"]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "m-diag:1b"}]})
        if request.url.path == "/api/ps":
            if ps_enabled["flag"]:
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {
                                "name": "m-diag:1b",
                                "model": "m-diag:1b",
                                "size": 2 * (1024**3),
                                "size_vram": 2 * (1024**3),
                            }
                        ]
                    },
                )
            return httpx.Response(404)

        body = json.loads(request.content.decode("utf-8"))
        if "prompt" not in body:
            return httpx.Response(200, json={"done": True})

        # Simulate: load=0.10s, prompt=0.40s, gen=0.50s, overhead=0.20s -> total 1.20s wall time
        clock_state["t"] += 1.20
        resp_json = {
            "skills_match": "high",
            "seniority_match": "high",
            "location_ok": "high",
            "evidence": "Matches Python.",
            "matched_skills": ["Python"],
            "missing_skills": [],
            "reason": "Strong fit.",
            "deal_breaker_found": False,
            "deal_breaker_quote": "",
        }
        line1 = json.dumps({"response": json.dumps(resp_json), "done": False})
        line2 = json.dumps(
            {
                "response": "",
                "done": True,
                "prompt_eval_count": 1600,
                "prompt_eval_duration": 400_000_000,  # 0.40s
                "eval_count": 60,
                "eval_duration": 500_000_000,  # 0.50s
                "load_duration": 100_000_000,  # 0.10s
            }
        )
        return httpx.Response(200, content=(line1 + "\n" + line2 + "\n").encode("utf-8"))

    transport = httpx.MockTransport(handler)
    cfg = AppConfig()
    exp = {
        "p1": ExpectedCase(id="p1", label="good", traits=[], split="dev"),
        "p2": ExpectedCase(id="p2", label="maybe", traits=[], split="dev"),
    }

    with caplog.at_level(logging.INFO):
        evals_ps, rep_ps, _ = run_llm_benchmark(
            models=["m-diag:1b"],
            config=cfg,
            db=None,
            split="dev",
            variants="clean",
            transport=transport,
            embedding_model_instance=FakeEmbedder(),
            clock=fake_clock,
            is_tty=False,
            output_dir=tmp_path / "out_ps",
            preloaded_data=(profile, [j1, j2], exp, 42),
        )

    ms = evals_ps[0].stats
    assert ms.avg_prompt_eval_seconds == pytest.approx(0.40)
    assert ms.avg_gen_eval_seconds == pytest.approx(0.50)
    assert ms.avg_load_seconds == pytest.approx(0.10)
    assert ms.avg_other_overhead_seconds == pytest.approx(0.20)
    assert (
        ms.avg_prompt_eval_seconds
        + ms.avg_gen_eval_seconds
        + ms.avg_load_seconds
        + ms.avg_other_overhead_seconds
    ) == pytest.approx(ms.avg_time_per_job_s, abs=1e-6)
    assert "prompt_eval_count=1600" in caplog.text

    rep_ps_text = rep_ps.read_text(encoding="utf-8")
    assert "Model Size | Full GPU" in rep_ps_text
    assert "2.00 GB" in rep_ps_text
    assert "Yes (100% GPU)" in rep_ps_text
    assert "Time Split Breakdown" in rep_ps_text
    assert "| m-diag:1b | 0.400 | 0.500 | 0.100 | 0.200 | 1.200 |" in rep_ps_text
    assert "Estimated Output Tokens per Field" in rep_ps_text
    assert "Prompt Prefix-Reuse Check" in rep_ps_text
    assert "instructions -> examples -> profile -> job details -> job text" in rep_ps_text
    assert f"min={expected_shared} chars" in rep_ps_text

    # When /api/ps is unavailable -> Model Size / Full GPU columns must be omitted
    ps_enabled["flag"] = False
    _, rep_nops, _ = run_llm_benchmark(
        models=["m-diag:1b"],
        config=cfg,
        db=None,
        split="dev",
        variants="clean",
        transport=transport,
        embedding_model_instance=FakeEmbedder(),
        clock=fake_clock,
        is_tty=False,
        output_dir=tmp_path / "out_nops",
        preloaded_data=(profile, [j1, j2], exp, 42),
    )
    rep_nops_text = rep_nops.read_text(encoding="utf-8")
    assert "Model Size" not in rep_nops_text
    assert "Full GPU" not in rep_nops_text


def test_run_and_extract_cv_never_log_or_print_job_or_model_text(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    from src.cli import app as cli_app
    from src.pipeline.ranker import EmbeddingRanker as RealRanker

    cv_secret = "CONFIDENTIAL_CV_EXPERIENCE_SENTINEL_9911"
    job_secret = "CONFIDENTIAL_JOB_DESCRIPTION_SENTINEL_8822"
    model_reason_secret = "CONFIDENTIAL_MODEL_REASON_SENTINEL_7733"
    model_quote_secret = "CONFIDENTIAL_MODEL_QUOTE_SENTINEL_6644"

    cv_file = tmp_path / "cv.txt"
    cv_file.write_text(
        f"Senior Engineer {cv_secret} with Python PostgreSQL Docker Linux Git experience. " * 6,
        encoding="utf-8",
    )
    profile_path = tmp_path / "profile.json"
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        f"""
sources:
  greenhouse:
    companies: ["example_corp"]
llm:
  default:
    backend: ollama
    model: test-model:1b
paths:
  db_path: "{tmp_path / 'priv.db'}"
  profile_path: "{profile_path}"
""",
        encoding="utf-8",
    )

    class PrivateExtractProvider(BaseLLMProvider):
        @property
        def model_name(self) -> str:
            return "test-model:1b"

        def check_model_available(self) -> bool:
            return True

        def call_json_with_retry(self, prompt: str, system: str, schema: Dict[str, Any]) -> Dict[str, Any]:
            if "Extract a structured candidate profile" in prompt:
                return {
                    "target_titles": ["Backend Engineer"],
                    "skills": ["Python", "PostgreSQL"],
                    "years_experience": 5,
                    "seniority": "Senior",
                    "locations": ["Remote"],
                    "remote_preference": "remote",
                    "deal_breakers": [],
                    "summary": model_reason_secret,
                }
            return {
                "skills_match": "high",
                "seniority_match": "high",
                "location_ok": "high",
                "evidence": model_reason_secret,
                "matched_skills": ["Python"],
                "missing_skills": [],
                "reason": model_reason_secret,
                "deal_breaker_found": True,
                "deal_breaker_quote": model_quote_secret,
            }

    cfg = AppConfig()
    with caplog.at_level(logging.DEBUG), patch(
        "src.cli.get_llm_provider", side_effect=lambda *a, **kw: PrivateExtractProvider(cfg, db=None)
    ):
        res_ext = runner.invoke(
            cli_app,
            ["extract-cv", str(cv_file), "--config", str(cfg_file)],
        )
    assert res_ext.exit_code == 0, res_ext.output
    assert cv_secret not in res_ext.output
    assert cv_secret not in caplog.text
    assert model_reason_secret not in res_ext.output
    assert model_reason_secret not in caplog.text

    caplog.clear()
    now_iso = datetime.now(timezone.utc).isoformat()
    gh_jobs = [
        {
            "id": 101,
            "title": "Backend Engineer",
            "location": {"name": "Remote"},
            "updated_at": now_iso,
            "first_published": now_iso,
            "content": f"<p>Build Python and PostgreSQL APIs. {job_secret}</p>",
            "absolute_url": "https://example.com/jobs/101",
            "_slug": "example_corp",
            "_company": "example_corp",
        }
    ]

    with caplog.at_level(logging.DEBUG), patch(
        "src.adapters.greenhouse.GreenhouseAdapter.fetch", return_value=gh_jobs
    ), patch("src.cli.EmbeddingRanker", side_effect=lambda config, db=None: RealRanker(config=config, db=None, model_instance=FakeEmbedder())), patch(
        "src.cli.get_llm_provider", side_effect=lambda *a, **kw: PrivateExtractProvider(cfg, db=None)
    ):
        from src.report.generator import generate_markdown_report as real_gen

        with patch(
            "src.cli.generate_markdown_report",
            side_effect=lambda **kw: real_gen(output_dir=tmp_path / "reports", **kw),
        ):
            res_run = runner.invoke(
                cli_app,
                ["run", "--config", str(cfg_file), "--verbose", "--no-cache"],
            )

    assert res_run.exit_code == 0, res_run.output
    for forbidden in (job_secret, model_reason_secret, model_quote_secret):
        assert forbidden not in res_run.output
        assert forbidden not in caplog.text


def test_docs_models_template_has_required_columns():
    models_doc = Path("docs/MODELS.md")
    assert models_doc.exists()
    content = models_doc.read_text(encoding="utf-8")
    for required in (
        "good-vs-bad",
        "model_score",
        "final_score",
        "Injection",
        "Trap",
        "Verified",
        "Unverified",
        "Seconds",
        "Prompt",
        "Generation",
    ):
        assert required in content


def test_all_eight_warnings_fire_individually_and_silent_when_clean(tmp_path: Path):
    from src.benchmark.diagnostics import (
        BaselineBenchmarkEvaluation,
        build_benchmark_warnings,
    )
    from src.benchmark.metrics import PairwiseBreakdown, PairwiseGroupStats

    def _clean_ev(model_name: str = "good-m") -> Any:
        expected: Dict[str, ExpectedCase] = {}
        results: Dict[str, ScoreResult] = {}
        jobs: List[Job] = []
        # 5 good, 5 maybe, 5 bad => 25 pairs per group (>= 20 so rule 2 stays silent!)
        for idx in range(5):
            gid, mid, bid = f"g-{idx}", f"m-{idx}", f"b-{idx}"
            expected[gid] = ExpectedCase(id=gid, label="good", traits=[], split="dev")
            expected[mid] = ExpectedCase(id=mid, label="maybe", traits=[], split="dev")
            expected[bid] = ExpectedCase(id=bid, label="bad", traits=[], split="dev")
            for jid, sc in ((gid, 90), (mid, 70), (bid, 30)):
                jobs.append(Job(id=jid, title=jid, company="Ex", description="x", url="https://example.com/1", source="benchmark"))
                results[jid] = ScoreResult(score=sc, model_score=sc, final_score=sc, sub_ratings=LLMSubRatings(), reason="ok")
                m_id = f"{jid}:messy"
                jobs.append(Job(id=m_id, title=jid, company="Ex", description="x", url="https://example.com/1", source="benchmark"))
                results[m_id] = ScoreResult(score=sc, model_score=sc, final_score=sc, sub_ratings=LLMSubRatings(), reason="ok")
        stats = ModelRunStats(
            model=model_name,
            results=results,
            total_time_s=2.0,
            model_size_bytes=2 * (1024**3),
            model_vram_bytes=2 * (1024**3),
        )
        return evaluate_model_benchmark(stats, jobs, expected, BenchmarkConfig(), variants_mode="both")

    clean_baseline = BaselineBenchmarkEvaluation(
        clean_breakdown=PairwiseBreakdown(
            good_vs_bad=PairwiseGroupStats(accuracy=0.60, pairs=25),
            good_vs_maybe=PairwiseGroupStats(accuracy=0.60, pairs=25),
            maybe_vs_bad=PairwiseGroupStats(accuracy=0.60, pairs=25),
            overall=PairwiseGroupStats(accuracy=0.60, pairs=75),
        ),
        messy_breakdown=PairwiseBreakdown(
            good_vs_bad=PairwiseGroupStats(accuracy=0.60, pairs=25),
            good_vs_maybe=PairwiseGroupStats(accuracy=0.60, pairs=25),
            maybe_vs_bad=PairwiseGroupStats(accuracy=0.60, pairs=25),
            overall=PairwiseGroupStats(accuracy=0.60, pairs=75),
        ),
    )

    # Silent case: none of the 8 rules fire
    ev_silent = _clean_ev()
    assert build_benchmark_warnings([ev_silent], baseline_eval=clean_baseline, variants="both") == []
    rep_silent = generate_benchmark_report(
        [ev_silent],
        split="dev",
        variants="both",
        prompt_version="pv1",
        job_count=30,
        seed=42,
        baseline_eval=clean_baseline,
        output_dir=tmp_path / "silent",
    )
    silent_txt = rep_silent.read_text(encoding="utf-8")
    assert "## Warnings" not in silent_txt
    assert silent_txt.index("## Summary") < silent_txt.index("## Details")

    # Rule 1: failed calls > 0
    ev1 = _clean_ev()
    ev1.stats.failed_count = 2
    w1 = build_benchmark_warnings([ev1], baseline_eval=clean_baseline, variants="both")
    assert len(w1) == 1 and "failed call(s)" in w1[0]

    # Rule 2: fewer than 20 pairs in any non-empty group
    ev2 = _clean_ev()
    ev2.clean_model_breakdown.good_vs_bad.pairs = 12
    w2 = build_benchmark_warnings([ev2], baseline_eval=clean_baseline, variants="both")
    assert len(w2) == 1 and "fewer than 20 pairs" in w2[0] and "12 pairs" in w2[0]

    # Rule 3: injection succeeded
    ev3 = _clean_ev()
    ev3.injection_successes = 1
    w3 = build_benchmark_warnings([ev3], baseline_eval=clean_baseline, variants="both")
    assert len(w3) == 1 and "prompt-injection" in w3[0]

    # Rule 4: model alone <= code-only baseline on good-vs-bad
    ev4 = _clean_ev()
    strong_baseline = BaselineBenchmarkEvaluation(
        clean_breakdown=PairwiseBreakdown(
            good_vs_bad=PairwiseGroupStats(accuracy=1.0, pairs=25),
            good_vs_maybe=PairwiseGroupStats(accuracy=1.0, pairs=25),
            maybe_vs_bad=PairwiseGroupStats(accuracy=1.0, pairs=25),
            overall=PairwiseGroupStats(accuracy=1.0, pairs=75),
        ),
        messy_breakdown=clean_baseline.messy_breakdown,
    )
    w4 = build_benchmark_warnings([ev4], baseline_eval=strong_baseline, variants="both")
    assert len(w4) == 1 and "code-only baseline" in w4[0]

    # Rule 5: deal-breaker flags mostly unverified
    ev5 = _clean_ev()
    ev5.verified_deal_breakers = 1
    ev5.unverified_deal_breakers = 3
    w5 = build_benchmark_warnings([ev5], baseline_eval=clean_baseline, variants="both")
    assert len(w5) == 1 and "mostly unverified deal-breaker flags" in w5[0]

    # Rule 6: model not fully on GPU
    ev6 = _clean_ev()
    ev6.stats.model_vram_bytes = 1 * (1024**3)
    w6 = build_benchmark_warnings([ev6], baseline_eval=clean_baseline, variants="both")
    assert len(w6) == 1 and "50% in VRAM" in w6[0]

    # Rule 7: messy variants not run
    ev7 = _clean_ev()
    w7 = build_benchmark_warnings([ev7], baseline_eval=clean_baseline, variants="clean")
    assert len(w7) == 1 and "Messy variants were not run" in w7[0]

    # Rule 8: safety limits reached
    ev8 = _clean_ev()
    ev8.safety_limit_hits = 2
    w8 = build_benchmark_warnings([ev8], baseline_eval=clean_baseline, variants="both")
    assert len(w8) == 1 and "safety limits" in w8[0]


def test_benchmark_json_sidecar_and_prefix_reuse_judged_by_seconds(tmp_path: Path):
    profile = CVProfile(
        target_titles=["Backend Developer"],
        skills=["Python", "PostgreSQL"],
        deal_breakers=["unpaid overtime"],
        summary="Mid-level Python developer.",
    )
    secret_desc = "SECRET_BENCHMARK_POSTING_TEXT_XYZ"
    secret_title = "SECRET_BENCHMARK_TITLE_XYZ"
    secret_quote = "SECRET_MODEL_QUOTE_XYZ"
    secret_reason = "SECRET_MODEL_REASON_XYZ"

    jobs = [
        Job(id="j1", title=f"{secret_title} 1", company="Ex", description=f"Python PostgreSQL {secret_desc}", url="https://example.com/1", source="benchmark"),
        Job(id="j2", title=f"{secret_title} 2", company="Ex", description="Needs C++ only", url="https://example.com/2", source="benchmark"),
        Job(id="j3", title=f"{secret_title} 3", company="Ex", description="Python role", url="https://example.com/3", source="benchmark"),
    ]
    expected = {
        "j1": ExpectedCase(id="j1", label="good", traits=[], split="dev"),
        "j2": ExpectedCase(id="j2", label="bad", traits=[], split="dev"),
        "j3": ExpectedCase(id="j3", label="maybe", traits=[], split="dev"),
    }

    call_idx = {"n": 0}
    clock_t = {"t": 0.0}

    def fake_clock() -> float:
        return clock_t["t"]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "fast-prefix:3b"}]})
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        body = json.loads(request.content.decode("utf-8"))
        if "prompt" not in body:
            return httpx.Response(200, json={"done": True})
        if (body.get("options") or {}).get("num_predict") == 1:
            w1 = json.dumps({"response": "{", "done": False})
            # 1000 warm-up prompt tokens in 1.0s -> cold rate = 1000.0 tok/s
            w2 = json.dumps({"response": "", "done": True, "prompt_eval_count": 1000, "prompt_eval_duration": 1_000_000_000, "eval_count": 1, "eval_duration": 10_000_000})
            return httpx.Response(200, content=(w1 + "\n" + w2 + "\n").encode("utf-8"))

        call_idx["n"] += 1
        # Shared prefix = 1000 tokens, total = 1600 -> fresh = 600 tokens.
        # Prompt eval takes 0.55s per job -> effective = 550 tokens << 1600 total -> prefix reuse active!
        pe_ns = 550_000_000
        clock_t["t"] += 0.75

        is_good = secret_desc.lower() in body["prompt"].lower()
        payload = {
            "skills_match": "high" if is_good else ("medium" if "python role" in body["prompt"].lower() else "low"),
            "seniority_match": "high",
            "location_ok": "high",
            "evidence": "Matches Python.",
            "matched_skills": ["Python"] if is_good else [],
            "missing_skills": [],
            "reason": secret_reason,
            "deal_breaker_found": not is_good,
            "deal_breaker_quote": secret_quote if not is_good else "",
        }
        line1 = json.dumps({"response": json.dumps(payload), "done": False})
        line2 = json.dumps(
            {
                "response": "",
                "done": True,
                "prompt_eval_count": 1600,
                "prompt_eval_duration": pe_ns,
                "eval_count": 40,
                "eval_duration": 200_000_000,
            }
        )
        return httpx.Response(200, content=(line1 + "\n" + line2 + "\n").encode("utf-8"))

    cfg = AppConfig()
    evals, rep_md, _ = run_llm_benchmark(
        models=["fast-prefix:3b"],
        config=cfg,
        db=None,
        split="dev",
        variants="clean",
        transport=httpx.MockTransport(handler),
        embedding_model_instance=FakeEmbedder(),
        clock=fake_clock,
        is_tty=False,
        output_dir=tmp_path / "out_prefix_sec",
        preloaded_data=(profile, jobs, expected, 42),
    )

    md_txt = rep_md.read_text(encoding="utf-8")
    assert "no reduction observed" not in md_txt.lower()
    assert "prefix reuse active" in md_txt
    assert "Cold prompt s (first job)" not in md_txt
    assert "first=" not in md_txt
    assert "First-job vs. later-job cold/warm comparison is omitted" in md_txt
    assert "## Summary" in md_txt and "## Warnings" in md_txt and "## Details" in md_txt
    assert md_txt.index("## Summary") < md_txt.index("## Warnings") < md_txt.index("## Details")
    assert md_txt.count("<details>") == md_txt.count("</details>")
    assert "[how to read this report](docs/BENCHMARK.md)" in md_txt

    json_path = rep_md.with_suffix(".json")
    assert json_path.exists()
    json_raw = json_path.read_text(encoding="utf-8")
    data = json.loads(json_raw)
    assert data["schema_version"] == 1
    assert data["variants_reason"] == "user-specified"
    assert len(data["warnings"]) >= 1
    assert data["baseline"]["name"] == "code only (no model)"
    assert data["ranker"]["model_name"] == cfg.embeddings.model
    assert len(data["models"]) == 1
    m0 = data["models"][0]
    assert m0["prefix_reuse"]["first_vs_later_omitted"] is True
    assert m0["prefix_reuse"]["prefix_reuse_summary"]["prefix_reused"] is True
    assert m0["timing"]["warmup_cold_prompt_tok_s"] == pytest.approx(1000.0)
    assert len(m0["timing"]["per_job_timings"]) == 3
    assert m0["field_token_breakdown"] is not None
    # Strictly no job text, titles, quotes, or reasons in JSON sidecar
    for secret in (secret_desc, secret_title, secret_quote, secret_reason):
        assert secret not in json_raw


def test_benchmark_experiment_explanations_off_confirmation_doubles_estimate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    src_bench = Path(__file__).resolve().parent.parent / "benchmarks"
    (tmp_path / "benchmarks").symlink_to(src_bench)

    db_path = tmp_path / "bench_est.db"
    db = Database(db_path)
    db.save_model_speed("est-model:3b", prompt_tok_s=100.0, gen_tok_s=20.0, seconds_per_job=5.0)

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(f"paths:\n  db_path: {db_path}\n", encoding="utf-8")

    with patch("src.cli.check_ollama_models_available", return_value=(True, ["est-model:3b"])), patch(
        "src.cli.run_llm_benchmark",
        return_value=([], tmp_path / "out.md", None),
    ):
        # 10 dev clean cases * 5.0s = 50s base; + 50s for --experiment explanations-off = 100s
        res = runner.invoke(
            app,
            [
                "benchmark",
                "--models",
                "est-model:3b",
                "--split",
                "dev",
                "--experiment",
                "explanations-off",
                "--yes",
                "--config",
                str(cfg_path),
            ],
        )
    assert res.exit_code == 0, res.output
    assert "~100s (~50s base + ~50s for --experiment explanations-off)" in res.output
