"""Offline tests for compare-models, Spearman correlation (with ties), report, and cache resume."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch
import httpx
import pytest
from typer.testing import CliRunner

from src.cli import app
from src.config import AppConfig
from src.db import Database
from src.llm.base import BaseLLMProvider
from src.llm.compare import (
    ModelRunStats,
    compute_label_agreement,
    compute_pairwise_comparisons,
    generate_compare_report,
    load_labels_yaml,
    rank_disagreements,
    run_model_comparison,
    spearman_correlation,
)
from src.models import CVProfile, Job, LLMSubRatings, ScoreResult

runner = CliRunner()


def test_spearman_correlation_including_ties():
    # Perfect positive and negative
    assert spearman_correlation([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman_correlation([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)

    # Known tied input:
    # xs = [10, 20, 20, 30] -> average ranks [1.0, 2.5, 2.5, 4.0]
    # ys = [1, 2, 3, 4]     -> ranks         [1.0, 2.0, 3.0, 4.0]
    # Exact Pearson on ranks = 4.5 / sqrt(4.5 * 5.0) = 0.948683298...
    rho = spearman_correlation([10, 20, 20, 30], [1, 2, 3, 4])
    assert rho == pytest.approx(4.5 / math.sqrt(22.5), rel=1e-6)

    # Constant scores (zero variance) -> None
    assert spearman_correlation([50, 50, 50], [1, 2, 3]) is None


def test_pairwise_overlap_disagreements_and_labels(tmp_path: Path):
    jobs = [
        Job(
            id=f"j-{i}",
            title=f"Role {i}",
            company="Example Corp",
            description=f"UNIQUE_DESCRIPTION_{i}",
            url=f"https://example.com/jobs/{i}",
            source="greenhouse",
            embedding_score=0.9 - i * 0.05,
        )
        for i in range(1, 8)
    ]
    profile = CVProfile(target_titles=["Backend Engineer"], skills=["Python"], summary="Dev")

    def make_res(score: int, reason: str, dropped: int = 0) -> ScoreResult:
        return ScoreResult(
            score=score,
            sub_ratings=LLMSubRatings(skills_match="high", seniority_match="medium", location_ok="high"),
            matched_skills=["Python"],
            missing_skills=[],
            evidence="Evidence",
            reason=reason,
            dropped_skills_count=dropped,
        )

    # Model A scores: j-1=95, j-2=90, j-3=85, j-4=80, j-5=75, j-6=50, j-7=30
    # Model B scores: j-1=92, j-2=88, j-3=82, j-4=40, j-5=70, j-6=90, j-7=25
    # Top 5 A: {j-1, j-2, j-3, j-4, j-5}
    # Top 5 B: {j-1, j-6, j-2, j-3, j-5} -> overlap = 4/5!
    # Disagreement spreads: j-6 (|50-90|=40), j-4 (|80-40|=40), j-5 (5), j-7 (5), j-1 (3), j-3 (3), j-2 (2)
    stats_a = ModelRunStats(
        model="model-a",
        results={
            "j-1": make_res(95, "A reason 1", dropped=1),
            "j-2": make_res(90, "A reason 2"),
            "j-3": make_res(85, "A reason 3"),
            "j-4": make_res(80, "A reason 4"),
            "j-5": make_res(75, "A reason 5"),
            "j-6": make_res(50, "A reason 6"),
            "j-7": make_res(30, "A reason 7"),
        },
        total_time_s=14.0,
        uncached_calls=7,
        dropped_skills_count=1,
        prompt_tok_s_samples=[100.0],
        gen_tok_s_samples=[20.0],
    )
    stats_b = ModelRunStats(
        model="model-b",
        results={
            "j-1": make_res(92, "B reason 1"),
            "j-2": make_res(88, "B reason 2"),
            "j-3": make_res(82, "B reason 3"),
            "j-4": make_res(40, "B reason 4"),
            "j-5": make_res(70, "B reason 5"),
            "j-6": make_res(90, "B reason 6"),
            "j-7": make_res(25, "B reason 7"),
        },
        total_time_s=21.0,
        uncached_calls=7,
        prompt_tok_s_samples=[80.0],
        gen_tok_s_samples=[15.0],
    )

    pairwise = compute_pairwise_comparisons(jobs, [stats_a, stats_b], top_k=5)
    assert len(pairwise) == 1
    assert pairwise[0].top_k_overlap == 4
    assert pairwise[0].top_k == 5
    expected_mae = (3 + 2 + 3 + 40 + 5 + 40 + 5) / 7
    assert pairwise[0].mean_abs_diff == pytest.approx(expected_mae)

    disagreements = rank_disagreements(jobs, [stats_a, stats_b], limit=5)
    assert len(disagreements) == 5
    top_disagree_ids = {j.id for j, _ in disagreements[:2]}
    assert top_disagree_ids == {"j-4", "j-6"}

    # Labels summary
    labels_file = tmp_path / "labels.yaml"
    labels_file.write_text(
        "j-1: good\nj-2: good\nj-4: maybe\nj-7: bad\n",
        encoding="utf-8",
    )
    labels = load_labels_yaml(labels_file)
    agr_a = compute_label_agreement(jobs, stats_a, labels)
    assert agr_a["avg_by_label"]["good"] == pytest.approx(92.5)
    assert agr_a["avg_by_label"]["maybe"] == pytest.approx(80.0)
    assert agr_a["avg_by_label"]["bad"] == pytest.approx(30.0)
    # 7 scored jobs -> top half is top 4; j-1 and j-2 are both in top 4 -> 2/2 = 1.0
    assert agr_a["good_top_half_rate"] == pytest.approx(1.0)

    report_path = generate_compare_report(
        jobs=jobs,
        model_stats=[stats_a, stats_b],
        profile=profile,
        labels=labels,
        output_dir=tmp_path,
    )
    text = report_path.read_text(encoding="utf-8")
    assert "Agreement between models does not prove correctness" in text
    assert "labels (`--labels`) are the only ground truth" in text
    assert "model-a" in text
    assert "model-b" in text
    assert "A reason 4" in text
    assert "B reason 4" in text
    assert "https://example.com/jobs/4" in text
    # Descriptions must NEVER appear in the report
    for i in range(1, 8):
        assert f"UNIQUE_DESCRIPTION_{i}" not in text


def test_compare_models_resumes_from_cache_and_lifecycle(tmp_path: Path):
    db = Database(tmp_path / "compare.db")
    cfg = AppConfig()
    profile = CVProfile(target_titles=["Backend Engineer"], skills=["Python"], summary="Dev")
    jobs = [
        Job(
            id="j-1",
            title="Python Developer",
            company="Example Corp",
            description="Python and Docker backend role.",
            url="https://example.com/1",
            source="greenhouse",
        ),
        Job(
            id="j-2",
            title="SQL Developer",
            company="Example Corp",
            description="PostgreSQL and Python role.",
            url="https://example.com/2",
            source="greenhouse",
        ),
    ]

    recorded_requests: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        recorded_requests.append(body)
        if "prompt" not in body:
            return httpx.Response(200, json={"done": True})
        payload = json.dumps(
            {
                "skills_match": "high",
                "seniority_match": "high",
                "location_ok": "high",
                "evidence": "Python matches.",
                "matched_skills": ["Python"],
                "missing_skills": [],
                "reason": f"Scored by {body['model']}.",
            }
        )
        line1 = json.dumps({"response": payload, "done": False})
        line2 = json.dumps(
            {
                "response": "",
                "done": True,
                "prompt_eval_count": 100,
                "prompt_eval_duration": 500_000_000,
                "eval_count": 20,
                "eval_duration": 500_000_000,
            }
        )
        return httpx.Response(200, content=(line1 + "\n" + line2 + "\n").encode("utf-8"))

    transport = httpx.MockTransport(handler)
    stats = run_model_comparison(
        models=["m1", "m2"],
        jobs=jobs,
        profile=profile,
        config=cfg,
        db=db,
        transport=transport,
        is_tty=False,
    )
    assert len(stats) == 2
    assert len(stats[0].results) == 2
    assert len(stats[1].results) == 2

    # Expected requests:
    # m1 warmup + m1 job1, m1 job2, unload m1, m2 warmup + m2 job1, m2 job2, unload m2
    gen_calls = [r for r in recorded_requests if "prompt" in r]
    warmup_calls = [r for r in gen_calls if (r.get("options") or {}).get("num_predict") == 1]
    score_calls = [r for r in gen_calls if (r.get("options") or {}).get("num_predict") != 1]
    unload_calls = [r for r in recorded_requests if "prompt" not in r]
    assert len(warmup_calls) == 2
    assert len(score_calls) == 4
    assert all("JOB DETAILS" not in r["prompt"] and "\n<job_description>\n" not in r["prompt"] for r in warmup_calls)
    assert unload_calls == [
        {"model": "m1", "keep_alive": 0},
        {"model": "m2", "keep_alive": 0},
    ]

    # Rerun with same models + add m3 -> m1 and m2 resume completely from cache!
    recorded_requests.clear()
    stats_rerun = run_model_comparison(
        models=["m1", "m2", "m3"],
        jobs=jobs,
        profile=profile,
        config=cfg,
        db=db,
        transport=transport,
        is_tty=False,
    )
    assert len(stats_rerun) == 3
    gen_calls_2 = [r for r in recorded_requests if "prompt" in r]
    # Only m3 should have made warm-up + generation calls!
    assert len(gen_calls_2) == 3
    assert all(r["model"] == "m3" for r in gen_calls_2)

    # Changing operational timeout/keep_alive still hits cache for m1
    recorded_requests.clear()
    cfg_op = AppConfig.model_validate(
        {"llm": {"default": {"timeout_seconds": 300.0, "keep_alive": "20m"}}}
    )
    stats_op = run_model_comparison(
        models=["m1"],
        jobs=jobs,
        profile=profile,
        config=cfg_op,
        db=db,
        transport=transport,
        is_tty=False,
    )
    assert stats_op[0].cached_hits == 2
    assert [r for r in recorded_requests if "prompt" in r] == []

    # Changing temperature (or other settings_hash field) MUST miss cache for m1
    recorded_requests.clear()
    cfg_temp = AppConfig.model_validate({"llm": {"steps": {"score": {"temperature": 0.3}}}})
    stats_temp = run_model_comparison(
        models=["m1"],
        jobs=jobs,
        profile=profile,
        config=cfg_temp,
        db=db,
        transport=transport,
        is_tty=False,
    )
    assert stats_temp[0].uncached_calls == 2
    gen_calls_temp = [
        r
        for r in recorded_requests
        if "prompt" in r and (r.get("options") or {}).get("num_predict") != 1
    ]
    assert len(gen_calls_temp) == 2
    assert all(r["options"]["temperature"] == 0.3 for r in gen_calls_temp)


def test_cli_compare_models_startup_check_and_estimate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        json.dumps({"target_titles": ["Backend Engineer"], "skills": ["Python"], "summary": "Dev"}),
        encoding="utf-8",
    )
    db_path = tmp_path / "cli_compare.db"
    db = Database(db_path)
    db.save_model_speed("m1", prompt_tok_s=100.0, gen_tok_s=20.0, seconds_per_job=5.0)
    db.save_jobs(
        [
            {
                "id": "gh-1",
                "source": "greenhouse",
                "company": "Example Corp",
                "title": "Python Engineer",
                "location": "Remote",
                "remote": True,
                "description": "Python and Docker",
                "url": "https://example.com/1",
                "posted_at": None,
            }
        ]
    )
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"""
paths:
  db_path: "{db_path}"
  profile_path: "{profile_path}"
""",
        encoding="utf-8",
    )

    # 1. Missing model check prints ollama pull <name>
    with patch("src.cli.check_ollama_models_available", return_value=(False, ["missing:1b"])) as chk:
        res_missing = runner.invoke(
            app,
            ["compare-models", "--models", "m1,missing:1b", "--config", str(cfg_path), "--yes"],
        )
        assert res_missing.exit_code != 0
        chk.assert_called_once()
        assert chk.call_args.args[1] == ["m1", "missing:1b"]

    # 2. Non-interactive without --yes fails after printing time estimate
    class FakeRanker:
        def __init__(self, config, db=None):
            pass

        def rank(self, jobs, profile):
            for j in jobs:
                j.embedding_score = 0.8
            return jobs

    with patch("src.cli.check_ollama_models_available", return_value=(True, [])):
        with patch("src.cli.EmbeddingRanker", FakeRanker):
            res_no_yes = runner.invoke(
                app,
                ["compare-models", "--models", "m1,m2", "--jobs", "1", "--config", str(cfg_path)],
            )
    assert res_no_yes.exit_code != 0
    assert "Estimated time:" in res_no_yes.output
    assert "--yes" in res_no_yes.output
