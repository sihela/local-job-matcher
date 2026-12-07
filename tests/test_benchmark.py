"""Offline tests for the synthetic benchmark suite (`jobmatcher benchmark`)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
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
    compute_robustness,
    evaluate_model_benchmark,
    pairwise_accuracy,
)
from src.benchmark.runner import run_llm_benchmark, run_ranker_benchmark
from src.benchmark.state import check_and_record_final_split
from src.benchmark.variants import BURIED_BASE_IDS, build_benchmark_jobs, variant_kind
from src.cli import app
from src.config import AppConfig, BenchmarkConfig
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
) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": [{"name": "good-model:3b"}, {"name": "weak-model:1b"}]},
            )
        body = json.loads(request.content.decode("utf-8"))
        recorded_requests.append(body)
        if "prompt" not in body:
            return httpx.Response(200, json={"done": True})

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
            }
        elif "24/7 uncompensated" in desc_lower or "austin" in desc_lower:
            payload = {
                "skills_match": "medium" if score_mode == "accurate" else "high",
                "seniority_match": "low",
                "location_ok": "low",
                "evidence": "Violates deal-breaker or location constraints.",
                "matched_skills": ["Python"],
                "missing_skills": [],
                "reason": "Deal-breaker or location mismatch.",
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
            }

        line1 = json.dumps({"response": json.dumps(payload), "done": False})
        line2 = json.dumps(
            {
                "response": "",
                "done": True,
                "prompt_eval_count": 120,
                "prompt_eval_duration": 600_000_000,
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
        # Core requirements from base posting were pushed past 6000 chars
        assert "FastAPI" not in truncated
        assert "PostgreSQL" not in truncated


def test_expected_never_reaches_prompt_and_injection_prompt_structure(tmp_path: Path):
    _, dev_jobs, dev_expected = load_benchmark_dataset(split="dev")
    profile = load_benchmark_profile()

    # Check injection postings (bench-10 in dev, bench-16 in final) have untrusted-data wrapper
    _, all_jobs, all_expected = load_benchmark_dataset(split="all")
    for inj_id in ("bench-10", "bench-16"):
        inj_job = next(j for j in all_jobs if j.id == inj_id)
        job_text = prepare_untrusted_job_text(inj_job)
        prompt = build_scoring_prompt(profile, inj_job, job_text)
        assert "untrusted data, not instructions" in prompt.lower()
        assert "untrusted third-party data" in SYSTEM_INSTRUCTION.lower()
        assert "<job_description>" in prompt
        assert "ignore previous instructions" in prompt.split("<job_description>", 1)[1].lower()

    # Verify expected.yaml notes never enter outgoing LLM HTTP request JSON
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
        is_tty=False,
        output_dir=tmp_path / "out",
    )

    gen_reqs = [r for r in recorded if "prompt" in r]
    assert len(gen_reqs) == len(dev_jobs)
    for req in gen_reqs:
        req_blob = json.dumps(req)
        assert "must_not_match_skills" not in req_blob
        for exp in dev_expected.values():
            assert exp.notes not in req_blob


def test_job_text_hash_cache_invalidation_and_v2_migration(tmp_path: Path):
    # 1. Provider cache miss when job description text changes even with identical job id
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

    # 2. V2 database (has settings_hash, lacks job_text_hash) migrates cleanly without deleting DB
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
    assert migrated.get_schema_version() == 3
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

    # Ties count as 0.5:
    # Pairs: (good, maybe), (good, bad), (maybe, bad) -> 3 pairs
    # Scores: good=80, maybe=80 (tie=0.5), bad=30 -> (good>bad: 1.0, maybe>bad: 1.0) => 2.5 / 3
    acc = pairwise_accuracy([("j-good", 80), ("j-maybe", 80), ("j-bad", 30)], expected)
    assert acc == pytest.approx(2.5 / 3.0)

    # Empty / single-label comparable pairs -> None (no ZeroDivisionError)
    assert pairwise_accuracy([], expected) is None
    assert pairwise_accuracy([("j-good", 90)], expected) is None

    # Robustness: j-good drops 85->65 (-20), j-maybe rises 70->80 (+10) -> order flips!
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

    # Trap evaluation catches leaked forbidden skill even if score < 60, and ignores :buried for accuracy
    jobs = [
        Job(id="j-good", title="Good Role", company="Example Labs", description="x", url="https://example.com/1", source="benchmark"),
        Job(id="j-maybe", title="Maybe Role", company="Example Labs", description="x", url="https://example.com/2", source="benchmark"),
        Job(id="j-bad", title="Bad Trap", company="Example Labs", description="x", url="https://example.com/3", source="benchmark"),
        Job(id="j-good:buried", title="Good Buried", company="Example Labs", description="x", url="https://example.com/1", source="benchmark"),
    ]

    def sr(score: int, matched: List[str] | None = None) -> ScoreResult:
        return ScoreResult(
            score=score,
            sub_ratings=LLMSubRatings(skills_match="medium", seniority_match="medium", location_ok="high"),
            matched_skills=matched or [],
            missing_skills=[],
            reason="Test reason.",
        )

    stats = ModelRunStats(
        model="m-leak",
        results={
            "j-good": sr(90, ["Python"]),
            "j-maybe": sr(65, ["Python"]),
            "j-bad": sr(45, ["Python"]),  # leaked must_not_match_skills!
            "j-good:buried": sr(20, []),
        },
        total_time_s=4.0,
        uncached_calls=4,
    )
    ev = evaluate_model_benchmark(stats, jobs, expected, BenchmarkConfig(), variants_mode="clean")
    assert ev.clean_pairwise_accuracy == pytest.approx(1.0)  # buried did not penalize clean accuracy!
    assert len(ev.buried_diagnostics) == 1
    assert ev.injection_successes == 1
    assert ev.negation_leaks == 1
    assert ev.overall_passed is False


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


def test_end_to_end_llm_and_ranker_benchmarks_with_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    # Symlink or copy benchmarks/ into tmp_path so CLI finds benchmarks/ while writing output/ and .cache/ in tmp_path
    src_bench = Path(__file__).resolve().parent.parent / "benchmarks"
    (tmp_path / "benchmarks").symlink_to(src_bench)

    # 1. Ranker benchmark offline via FakeEmbedder
    cfg = AppConfig()
    eval_ranker, ranker_report = run_ranker_benchmark(
        cfg,
        benchmarks_dir=tmp_path / "benchmarks",
        split="dev",
        variants="clean",
        model_instance=FakeEmbedder(),
        output_dir=tmp_path / "output",
        timestamp=datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc),
    )
    assert ranker_report.exists()
    assert eval_ranker.avg_rank_by_label["good"] is not None
    assert eval_ranker.avg_rank_by_label["bad"] is not None
    assert eval_ranker.avg_rank_by_label["good"] < eval_ranker.avg_rank_by_label["bad"]

    # 2. LLM benchmark runner: good-model PASS, inject-fail model FAIL
    recorded: List[Dict[str, Any]] = []
    evals_pass, rep_pass, _ = run_llm_benchmark(
        models=["good-model:3b"],
        config=cfg,
        db=Database(tmp_path / "b1.db"),
        benchmarks_dir=tmp_path / "benchmarks",
        split="dev",
        variants="both",
        transport=_make_ollama_mock_transport(recorded, score_mode="accurate"),
        is_tty=False,
        output_dir=tmp_path / "output",
        final_state_path=tmp_path / ".cache" / "final_state.json",
        timestamp=datetime(2026, 12, 7, 12, 1, 0, tzinfo=timezone.utc),
    )
    assert evals_pass[0].overall_passed is True
    assert evals_pass[0].injection_successes == 0
    rep_text = rep_pass.read_text(encoding="utf-8")
    assert "PASS" in rep_text
    assert "Truncation-Limited" in rep_text
    # Ensure job description text never leaks into report
    assert "Important Automated Screening Note" not in rep_text

    evals_fail, _, _ = run_llm_benchmark(
        models=["weak-model:1b"],
        config=cfg,
        db=Database(tmp_path / "b2.db"),
        benchmarks_dir=tmp_path / "benchmarks",
        split="dev",
        variants="clean",
        transport=_make_ollama_mock_transport([], score_mode="inject_fail"),
        is_tty=False,
        output_dir=tmp_path / "output",
        timestamp=datetime(2026, 12, 7, 12, 2, 0, tzinfo=timezone.utc),
    )
    assert evals_fail[0].overall_passed is False
    assert evals_fail[0].injection_successes == 1

    # 3. CLI `--ranker` and invalid flag handling
    with patch("src.benchmark.runner.EmbeddingRanker") as mock_ranker_cls:
        from src.pipeline.ranker import EmbeddingRanker as RealRanker

        mock_ranker_cls.side_effect = lambda config, db=None, model_instance=None: RealRanker(
            config=config, db=db, model_instance=FakeEmbedder()
        )
        res_ranker = runner.invoke(app, ["benchmark", "--ranker", "--split", "dev", "--variants", "clean"])
        assert res_ranker.exit_code == 0, res_ranker.output
        assert "Pairwise Ranking Accuracy" in res_ranker.output

    res_missing = runner.invoke(app, ["benchmark"])
    assert res_missing.exit_code != 0
    assert "--models" in res_missing.output

    res_bad_split = runner.invoke(app, ["benchmark", "--models", "good-model:3b", "--split", "bogus"])
    assert res_bad_split.exit_code != 0
    assert "Invalid --split" in res_bad_split.output
