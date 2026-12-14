"""Offline tests for benchmark follow-up items 2-7 (failures, timing detail, prefix cache, explanations-test, quote sources, docs)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch
import httpx
import numpy as np
import pytest
from typer.testing import CliRunner

from src.benchmark.diagnostics import (
    find_few_shot_job_overlaps,
    run_prefix_cache_check,
)
from src.benchmark.loader import ExpectedCase, load_benchmark_dataset
from src.benchmark.metrics import (
    FAILED_JOB_SENTINEL_SCORE,
    compute_pairwise_breakdown,
    evaluate_model_benchmark,
)
from src.benchmark.runner import run_llm_benchmark
from src.cli import app
from src.config import AppConfig, BenchmarkConfig
from src.db import Database
from src.llm.base import (
    BaseLLMProvider,
    LLMCallMetrics,
    LLMResponseError,
    LLMTimeoutError,
    classify_failure_reason,
)
from src.llm.lifecycle import ModelLifecycleManager
from src.llm.ollama_provider import OllamaProvider
from src.llm.prompts import scoring_v2
from src.llm.prompts.scoring_v2 import FEW_SHOT_EXAMPLES, build_scoring_schema, get_scoring_schema_field_order
from src.models import CVProfile, Job, LLMSubRatings, ScoreResult

cli_runner = CliRunner()


class FakeEmbedder:
    """Deterministic offline embedding stub (zero network or HF hub access)."""

    def encode(
        self,
        texts: List[str] | str,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        items = [texts] if isinstance(texts, str) else list(texts)
        rows = []
        for t in items:
            low = t.lower()
            vec = np.array(
                [
                    1.0 if "python" in low else 0.2,
                    1.0 if "fastapi" in low else 0.2,
                    1.0 if "postgresql" in low else 0.2,
                    0.5,
                ],
                dtype=np.float32,
            )
            if normalize_embeddings:
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
            rows.append(vec)
        arr = np.vstack(rows)
        return arr[0] if isinstance(texts, str) else arr


def _ndjson_stream(chunks: List[Dict[str, Any]]) -> bytes:
    return ("\n".join(json.dumps(c) for c in chunks) + "\n").encode("utf-8")


# ---------------------------------------------------------------------------
# Item 2: Failure classification, reporting, misses vs excluding, stricter verdict
# ---------------------------------------------------------------------------


def test_failure_reason_classification_and_truncated_ollama(tmp_path: Path):
    # 1. Timeout
    assert classify_failure_reason(LLMTimeoutError("stalled", timeout_seconds=30, kind="idle")) == "timeout"

    # 2. Connection error
    assert classify_failure_reason(httpx.ConnectError("Connection refused")) == "connection error"

    # 3. Schema / JSON error
    assert classify_failure_reason(ValueError("bad schema field")) == "schema violation or invalid JSON"
    assert classify_failure_reason(json.JSONDecodeError("Expecting value", "{", 1)) == "schema violation or invalid JSON"

    # 4. Truncated at num_predict via Ollama streaming done_reason=length / eval_count >= num_predict
    def trunc_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_ndjson_stream(
                [
                    {"response": '{"skills_match": "high", "evid', "done": False},
                    {
                        "response": "",
                        "done": True,
                        "done_reason": "length",
                        "prompt_eval_count": 300,
                        "prompt_eval_duration": 100_000_000,
                        "eval_count": 64,
                        "eval_duration": 200_000_000,
                    },
                ]
            ),
        )

    cfg = AppConfig.model_validate({"llm": {"default": {"num_predict": 64}}})
    prov = OllamaProvider(cfg, transport=httpx.MockTransport(trunc_handler))
    with pytest.raises(RuntimeError) as exc_info:
        prov.call_json_with_retry("prompt", "sys", {"type": "object"})
    assert classify_failure_reason(exc_info.value, truncated=prov.last_call_truncated) == "truncated at num_predict"


def test_benchmark_failures_misses_vs_excluding_and_stricter_verdict(tmp_path: Path):
    profile = CVProfile(target_titles=["Backend Engineer"], skills=["Python"], summary="Backend dev")
    jobs = [
        Job(id="g1", title="Python Good 1", company="A", url="u1", source="s", description="Python role."),
        Job(id="g2", title="Python Good 2", company="B", url="u2", source="s", description="Python role."),
        Job(id="b1", title="Bad Role 1", company="C", url="u3", source="s", description="Non-matching role."),
    ]
    expected = {
        "g1": ExpectedCase(id="g1", label="good", traits=[], split="dev"),
        "g2": ExpectedCase(id="g2", label="good", traits=[], split="dev"),
        "b1": ExpectedCase(id="b1", label="bad", traits=[], split="dev"),
    }

    # g2 fails with timeout -> excluding failed jobs: (g1=100 vs b1=20) => good-vs-bad = 1.000 (1 pair)
    # failed calls counted as misses: g2 gets -1.0 < b1=20 => 1/2 = 0.500 (2 pairs)
    class FailingProvider(BaseLLMProvider):
        @property
        def model_name(self) -> str:
            return "fail-stub"

        def check_model_available(self) -> bool:
            return True

        def call_json_with_retry(self, prompt: str, system: str, schema: Dict[str, Any]) -> Dict[str, Any]:
            if "Python Good 2" in prompt:
                raise LLMTimeoutError("Request timed out", timeout_seconds=10, kind="idle")
            if "Python Good 1" in prompt:
                return {
                    "skills_match": "high",
                    "seniority_match": "high",
                    "location_ok": "high",
                    "evidence": "Python match.",
                    "matched_skills": ["Python"],
                    "missing_skills": [],
                    "reason": "Great fit.",
                    "deal_breaker_found": False,
                    "deal_breaker_quote": "",
                }
            return {
                "skills_match": "low",
                "seniority_match": "low",
                "location_ok": "low",
                "evidence": "Mismatch.",
                "matched_skills": [],
                "missing_skills": [],
                "reason": "Poor fit.",
                "deal_breaker_found": False,
                "deal_breaker_quote": "",
            }

    # Even if max_failed_calls=5 allows 1 failure, stricter good-vs-bad (0.500 < 0.90) MUST FAIL!
    cfg = AppConfig(benchmark=BenchmarkConfig(max_failed_calls=5, min_good_vs_bad_accuracy=0.90))
    evals, report_path, _ = run_llm_benchmark(
        models=["fail-stub"],
        config=cfg,
        db=None,
        split="dev",
        variants="clean",
        provider_factory=lambda _m: FailingProvider(cfg, db=None),
        embedding_model_instance=FakeEmbedder(),
        is_tty=False,
        output_dir=tmp_path / "out_fail",
        preloaded_data=(profile, jobs, expected, 42),
    )

    assert len(evals) == 1
    ev = evals[0]
    assert ev.failure_reason_counts == {"timeout": 1}
    assert ev.clean_model_breakdown.good_vs_bad.accuracy == pytest.approx(1.0)
    assert ev.clean_model_breakdown.good_vs_bad.pairs == 1
    assert ev.clean_model_breakdown_with_misses.good_vs_bad.accuracy == pytest.approx(0.5)
    assert ev.clean_model_breakdown_with_misses.good_vs_bad.pairs == 2
    assert ev.overall_passed is False

    gb_check = next(c for c in ev.threshold_checks if c.name == "Clean good-vs-bad Accuracy (model_score)")
    assert gb_check.status == "FAIL"
    assert "0.500" in gb_check.actual_display

    rep_text = report_path.read_text(encoding="utf-8")
    assert "excluding failed jobs" in rep_text
    assert "failed calls counted as misses" in rep_text
    assert "Failure Reasons" in rep_text
    assert "`timeout`: 1" in rep_text
    assert "Failed LLM call: timeout" in rep_text

    # Sentinel check directly: failed job scores below any [0, 100] job
    bd = compute_pairwise_breakdown(
        [("g1", 0.0), ("g2", FAILED_JOB_SENTINEL_SCORE), ("b1", 0.0)],
        expected,
    )
    assert bd.good_vs_bad.pairs == 2
    assert bd.good_vs_bad.accuracy == pytest.approx(0.25)  # g1==b1 (0.5) + g2<b1 (0.0) -> 0.5/2

    # Stricter robustness drop also fails threshold when misses drop messy accuracy
    cfg_rb = AppConfig(benchmark=BenchmarkConfig(max_failed_calls=5, min_good_vs_bad_accuracy=0.0, max_robustness_drop=0.10))
    from src.llm.compare import ModelRunStats
    from src.models import ScoreResult

    rb_stats = ModelRunStats(model="rb-fail", failed_count=1, failed_reasons={"g2:messy": "connection error"})
    for jid, sc in [("g1", 95), ("g2", 90), ("b1", 20), ("g1:messy", 95), ("b1:messy", 20)]:
        rb_stats.results[jid] = ScoreResult(
            score=sc,
            model_score=sc,
            final_score=sc,
            sub_ratings=LLMSubRatings(skills_match="high", seniority_match="high", location_ok="high"),
            matched_skills=[],
            missing_skills=[],
            reason="ok",
        )
    rb_jobs = jobs + [
        j.model_copy(update={"id": f"{j.id}:messy"}) for j in jobs
    ]
    ev_rb = evaluate_model_benchmark(rb_stats, rb_jobs, expected, cfg_rb.benchmark, variants_mode="both")
    assert ev_rb.robustness.accuracy_drop == pytest.approx(0.0)
    assert ev_rb.robustness_accuracy_drop_with_misses == pytest.approx(0.5)
    rb_chk = next(c for c in ev_rb.threshold_checks if c.name == "Robustness Accuracy Drop (model_score)")
    assert rb_chk.status == "FAIL"
    assert ev_rb.overall_passed is False


# ---------------------------------------------------------------------------
# Item 3: Detailed timing breakdown + --timing-detail
# ---------------------------------------------------------------------------


def test_detailed_timing_breakdown_and_per_job_table(tmp_path: Path):
    profile = CVProfile(target_titles=["Backend Engineer"], skills=["Python"], summary="Dev")
    jobs = [
        Job(id="t1", title="Python Job 1", company="A", url="u1", source="s", description="Python API."),
        Job(id="t2", title="Python Job 2", company="B", url="u2", source="s", description="Python API."),
        Job(id="t3", title="Python Job 3", company="C", url="u3", source="s", description="Python API."),
    ]
    expected = {
        "t1": ExpectedCase(id="t1", label="good", traits=[], split="dev"),
        "t2": ExpectedCase(id="t2", label="maybe", traits=[], split="dev"),
        "t3": ExpectedCase(id="t3", label="bad", traits=[], split="dev"),
    }

    state = {"t1_attempt": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        body = json.loads(request.content.decode("utf-8"))
        # Model swap unload request (keep_alive == 0 and no prompt)
        if body.get("keep_alive") == 0 and "prompt" not in body:
            return httpx.Response(200, json={"done": True})
        if (body.get("options") or {}).get("num_predict") == 1:
            return httpx.Response(
                200,
                content=_ndjson_stream(
                    [
                        {"response": "{", "done": False},
                        {"response": "", "done": True, "prompt_eval_count": 100, "prompt_eval_duration": 50_000_000, "eval_count": 1, "eval_duration": 10_000_000},
                    ]
                ),
            )

        prompt_text = body.get("prompt", "")
        if "Python Job 1" in prompt_text:
            state["t1_attempt"] += 1
            if state["t1_attempt"] == 1:
                # Attempt 1 returns invalid JSON -> triggers retry!
                return httpx.Response(
                    200,
                    content=_ndjson_stream(
                        [
                            {"response": "NOT JSON", "done": False},
                            {
                                "response": "",
                                "done": True,
                                "prompt_eval_count": 200,
                                "prompt_eval_duration": 100_000_000,
                                "eval_count": 10,
                                "eval_duration": 100_000_000,
                                "load_duration": 500_000_000,  # 0.5s cold load
                            },
                        ]
                    ),
                )
            resp_json = {
                "skills_match": "high",
                "seniority_match": "high",
                "location_ok": "high",
                "evidence": "Python.",
                "matched_skills": ["Python"],
                "missing_skills": [],
                "reason": "Good.",
                "deal_breaker_found": False,
                "deal_breaker_quote": "",
            }
            return httpx.Response(
                200,
                content=_ndjson_stream(
                    [
                        {"response": json.dumps(resp_json), "done": False},
                        {
                            "response": "",
                            "done": True,
                            "prompt_eval_count": 200,
                            "prompt_eval_duration": 100_000_000,  # 0.1s
                            "eval_count": 40,
                            "eval_duration": 200_000_000,  # 0.2s
                            "load_duration": 400_000_000,  # 0.4s load reported on final response
                        },
                    ]
                ),
            )
        if "Python Job 2" in prompt_text:
            resp_json = {
                "skills_match": "medium",
                "seniority_match": "medium",
                "location_ok": "high",
                "evidence": "Python.",
                "matched_skills": ["Python"],
                "missing_skills": [],
                "reason": "Maybe.",
                "deal_breaker_found": False,
                "deal_breaker_quote": "",
            }
            return httpx.Response(
                200,
                content=_ndjson_stream(
                    [
                        {"response": json.dumps(resp_json), "done": False},
                        {
                            "response": "",
                            "done": True,
                            "prompt_eval_count": 200,
                            "prompt_eval_duration": 100_000_000,  # 0.1s
                            "eval_count": 40,
                            "eval_duration": 200_000_000,  # 0.2s
                            "load_duration": 0,
                        },
                    ]
                ),
            )
        # Job 3 always returns bad JSON (fails after retry)
        return httpx.Response(
            200,
            content=_ndjson_stream(
                [
                    {"response": "{broken json", "done": False},
                    {
                        "response": "",
                        "done": True,
                        "prompt_eval_count": 200,
                        "prompt_eval_duration": 50_000_000,
                        "eval_count": 10,
                        "eval_duration": 50_000_000,
                        "load_duration": 0,
                    },
                ]
            ),
        )

    t = {"now": 0.0}

    def step_clock() -> float:
        t["now"] += 0.25
        return t["now"]

    transport = httpx.MockTransport(handler)
    lifecycle = ModelLifecycleManager(transport=transport, clock=step_clock)
    # Seed a previously loaded model so switching triggers an explicit unload swap
    lifecycle.mark_loaded("http://localhost:11434", "other-model:3b", "10m")

    cfg = AppConfig(benchmark=BenchmarkConfig(max_failed_calls=5, min_good_vs_bad_accuracy=0.0))
    evals, rep_detail, _ = run_llm_benchmark(
        models=["timing-model:1b"],
        config=cfg,
        db=None,
        split="dev",
        variants="clean",
        lifecycle=lifecycle,
        transport=transport,
        embedding_model_instance=FakeEmbedder(),
        clock=step_clock,
        is_tty=False,
        output_dir=tmp_path / "out_timing",
        preloaded_data=(profile, jobs, expected, 42),
    )

    ms = evals[0].stats
    assert ms.swap_unload_seconds_total > 0.0
    assert ms.retry_seconds_total > 0.0
    assert ms.failed_call_seconds_total > 0.0
    assert ms.one_time_load_swap_seconds is not None
    assert ms.one_time_load_swap_seconds == pytest.approx(0.4 + ms.swap_unload_seconds_total)
    assert ms.steady_state_avg_seconds is not None
    expected_steady = sum(j.wall_seconds for j in ms.job_timings) / 3.0
    assert ms.steady_state_avg_seconds == pytest.approx(expected_steady)
    assert ms.steady_state_sample_count == 3

    tbd = ms.timing_breakdown()
    part_sum = (
        float(tbd["prompt_eval_per_job_s"])
        + float(tbd["gen_eval_per_job_s"])
        + float(tbd["load_per_job_s"])
        + float(tbd["unaccounted_per_job_s"])
    )
    assert part_sum == pytest.approx(float(tbd["avg_time_per_job_s"]), abs=1e-6)
    unacc_parts = (
        float(tbd["preload_unload_per_job_s"])
        + float(tbd["retries_per_job_s"])
        + float(tbd["failed_call_per_job_s"])
        + float(tbd["other_per_job_s"])
    )
    assert unacc_parts == pytest.approx(float(tbd["unaccounted_per_job_s"]), abs=1e-6)

    detail_text = rep_detail.read_text(encoding="utf-8")
    assert "Detailed Timing Breakdown" in detail_text
    assert "One-Time Load / Swap (s)" in detail_text
    assert "Steady-State Avg (s/job)" in detail_text
    assert "### Per-Job Timing Detail" in detail_text
    for jid in ("t1", "t2", "t3"):
        assert f"`{jid}`" in detail_text
    assert detail_text.count("<details>") == detail_text.count("</details>")


# ---------------------------------------------------------------------------
# Item 4: Prefix-reuse check (`check-prefix-cache` & `run_prefix_cache_check`)
# ---------------------------------------------------------------------------


def test_prefix_cache_check_judged_by_seconds_and_check_speed_cli(tmp_path: Path):
    seen_payloads: List[Dict[str, Any]] = []

    def handler_reused_despite_constant_token_count(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3.5:0.8b"}]})
        body = json.loads(request.content.decode("utf-8"))
        if "prompt" not in body:
            return httpx.Response(200, json={"done": True})
        seen_payloads.append(body)
        idx = len(seen_payloads)
        # Constant prompt_eval_count=1200 across all calls; reuse is strictly judged by prompt_eval_duration_s!
        dur = 900_000_000 if idx == 1 else (5_000_000 if idx == 2 else 40_000_000)
        load_ns = 1_500_000_000 if idx == 1 else 0
        return httpx.Response(
            200,
            content=_ndjson_stream(
                [
                    {"response": '{"skills_match":"high"}', "done": False},
                    {
                        "response": "",
                        "done": True,
                        "load_duration": load_ns,
                        "prompt_eval_count": 1200,
                        "prompt_eval_duration": dur,
                        "eval_count": 20,
                        "eval_duration": 100_000_000,
                    },
                ]
            ),
        )

    transport_yes = httpx.MockTransport(handler_reused_despite_constant_token_count)
    rep_yes = run_prefix_cache_check(
        "qwen3.5:0.8b",
        step="score",
        keep_alive="15m",
        num_ctx=4096,
        use_format=True,
        transport=transport_yes,
    )
    assert len(seen_payloads) == 3
    assert [c.label for c in rep_yes.calls] == [
        "1. first call",
        "2. same prompt again",
        "3. same start, different ending",
    ]
    assert seen_payloads[0]["prompt"] == seen_payloads[1]["prompt"]
    assert seen_payloads[0]["prompt"] != seen_payloads[2]["prompt"]
    assert seen_payloads[0]["prompt"][:500] == seen_payloads[2]["prompt"][:500]
    for p in seen_payloads:
        assert p["keep_alive"] == "15m"
        assert p["options"]["num_ctx"] == 4096
        assert "format" in p and isinstance(p["format"], dict)
    assert rep_yes.prefix_reused is True
    assert rep_yes.reused_exact_repeat is True
    assert rep_yes.reused_shared_prefix is True
    assert rep_yes.verdict.startswith("Yes")
    first_run_prompt = seen_payloads[0]["prompt"]

    # Second run must generate a brand-new unseen prompt (different probe nonce)
    seen_payloads.clear()
    run_prefix_cache_check(
        "qwen3.5:0.8b",
        step="score",
        keep_alive="15m",
        num_ctx=4096,
        use_format=True,
        transport=transport_yes,
    )
    assert len(seen_payloads) == 3
    assert seen_payloads[0]["prompt"] != first_run_prompt

    # When reuse fails, NO option-by-option culprit search runs (strictly 3 generate calls)
    no_reuse_requests: List[Dict[str, Any]] = []

    def handler_no_reuse(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3.5:0.8b"}]})
        body = json.loads(request.content.decode("utf-8"))
        if "prompt" not in body:
            return httpx.Response(200, json={"done": True})
        no_reuse_requests.append(body)
        return httpx.Response(
            200,
            content=_ndjson_stream(
                [
                    {"response": '{"target_titles": []}', "done": False},
                    {
                        "response": "",
                        "done": True,
                        "load_duration": 2_000_000_000 if len(no_reuse_requests) == 1 else 0,
                        "prompt_eval_count": 1200,
                        "prompt_eval_duration": 900_000_000,
                        "eval_count": 20,
                        "eval_duration": 100_000_000,
                    },
                ]
            ),
        )

    transport_no = httpx.MockTransport(handler_no_reuse)
    rep_no = run_prefix_cache_check(
        "qwen3.5:0.8b",
        step="extract",
        transport=transport_no,
    )
    assert len(no_reuse_requests) == 3
    assert rep_no.reused_shared_prefix is False
    assert rep_no.verdict.startswith("No")

    # Old `check-prefix-cache` command must be removed
    assert cli_runner.invoke(app, ["check-prefix-cache"]).exit_code != 0

    # `check-speed --model ... --step score` runs 3 prefix-probe calls (no culprit ablations)
    # and prints cold prompt speed, gen speed, 3-part time estimates, and 3-call prefix durations
    seen_payloads.clear()
    db_file = tmp_path / "cs.db"
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(
        f"llm:\n  default:\n    model: qwen3.5:0.8b\n    keep_alive: 20m\n    num_ctx: 8192\npaths:\n  db_path: {db_file}\n",
        encoding="utf-8",
    )
    from src.llm import get_llm_provider as real_get_llm_provider

    with patch("src.cli.ModelLifecycleManager", return_value=ModelLifecycleManager(transport=transport_yes)), patch(
        "src.cli.get_llm_provider",
        side_effect=lambda cfg, db=None, **kw: real_get_llm_provider(cfg, db, transport=transport_yes, **kw),
    ):
        res = cli_runner.invoke(
            app,
            [
                "check-speed",
                "--model",
                "qwen3.5:0.8b",
                "--step",
                "score",
                "--config",
                str(cfg_file),
            ],
        )
    assert res.exit_code == 0, res.output
    assert len(seen_payloads) == 3  # Strictly 3 calls: no extra calibration call and no culprit ablations
    assert "cold prompt=" in res.output
    assert "unseen prompt" in res.output
    assert "gen=" in res.output
    assert "1 CV extraction:" in res.output
    assert "scoring 5 jobs:" in res.output
    assert "scoring 10 jobs:" in res.output
    assert "scoring 30 jobs:" in res.output
    assert "load " in res.output
    assert "cold first job " in res.output
    assert "warm jobs " in res.output
    assert "1. first call: prompt_eval_duration=0.900s" in res.output
    assert "2. same prompt again: prompt_eval_duration=0.005s" in res.output
    assert "3. same start, different ending: prompt_eval_duration=0.040s" in res.output
    assert "Yes — prefix reuse worked" in res.output
    assert "Option-removal" not in res.output
    assert "Culprit" not in res.output


# ---------------------------------------------------------------------------
# Item 5: Explanations-off equivalence test (--explanations-test) & schema order
# ---------------------------------------------------------------------------


def test_explanations_test_skips_when_evidence_precedes_deal_breaker_and_runs_when_reordered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    profile = CVProfile(target_titles=["Backend Engineer"], skills=["Python"], summary="Dev")
    jobs = [
        Job(id="e1", title="Python Dev 1", company="A", url="u1", source="s", description="Python backend APIs."),
        Job(id="e2", title="Python Dev 2", company="B", url="u2", source="s", description="Python distributed systems."),
    ]
    expected = {
        "e1": ExpectedCase(id="e1", label="good", traits=[], split="dev"),
        "e2": ExpectedCase(id="e2", label="maybe", traits=[], split="dev"),
    }

    call_log: List[Dict[str, Any]] = []

    class TrackingProvider(BaseLLMProvider):
        def __init__(self, config: AppConfig, db: Database | None, mismatch_no_expl: bool = False):
            super().__init__(config, db)
            self.mismatch_no_expl = mismatch_no_expl

        @property
        def model_name(self) -> str:
            return "expl-stub"

        def check_model_available(self) -> bool:
            return True

        def call_json_with_retry(self, prompt: str, system: str, schema: Dict[str, Any]) -> Dict[str, Any]:
            is_no_expl = "evidence" not in schema["properties"] and "reason" not in schema["properties"]
            call_log.append({"no_expl": is_no_expl, "keys": list(schema["properties"].keys())})
            self.last_metrics = LLMCallMetrics(
                prompt_tokens=200,
                gen_tokens=(18 if is_no_expl else 55),
                prompt_tok_s=400.0,
                gen_tok_s=20.0,
                elapsed_seconds=(0.15 if is_no_expl else 0.45),
                prompt_eval_seconds=0.05,
                gen_eval_seconds=(0.10 if is_no_expl else 0.40),
                load_seconds=0.0,
            )
            if "Python Dev 1" in prompt:
                base = {
                    "skills_match": "high",
                    "seniority_match": "high",
                    "location_ok": "high",
                    "matched_skills": ["Python"],
                    "missing_skills": [],
                    "deal_breaker_found": False,
                    "deal_breaker_quote": "",
                }
            else:
                base = {
                    "skills_match": ("low" if (is_no_expl and self.mismatch_no_expl) else "medium"),
                    "seniority_match": "medium",
                    "location_ok": "high",
                    "matched_skills": ["Python"],
                    "missing_skills": [],
                    "deal_breaker_found": False,
                    "deal_breaker_quote": "",
                }
            if not is_no_expl:
                base["evidence"] = "Python mentioned."
                base["reason"] = "Reasonable fit."
            return base

    # 1. Default schema: evidence & reason appear before deal_breaker_* -> skips cleanly with 0 extra calls!
    cfg = AppConfig(benchmark=BenchmarkConfig(min_good_vs_bad_accuracy=0.0))
    evals_skip, rep_skip, _ = run_llm_benchmark(
        models=["expl-stub"],
        config=cfg,
        db=None,
        split="dev",
        variants="clean",
        provider_factory=lambda _m: TrackingProvider(cfg, db=None),
        embedding_model_instance=FakeEmbedder(),
        is_tty=False,
        output_dir=tmp_path / "out_skip",
        preloaded_data=(profile, jobs, expected, 42),
        experiment="explanations-off",
    )
    assert len(call_log) == 2  # Only normal pass ran
    assert evals_skip[0].explanations_test is not None
    assert evals_skip[0].explanations_test.executed is False
    skip_txt = rep_skip.read_text(encoding="utf-8")
    assert "Schema Field Order" in skip_txt
    assert "SKIPPED" in skip_txt
    assert "evidence" in skip_txt and "deal_breaker_found" in skip_txt

    # 2. Reordered schema (all ratings & deal-breaker fields precede evidence & reason)
    def reordered_build_schema(
        evidence_first: bool = False,
        max_list_items: int = 12,
        max_text_chars: int = 400,
        omit_explanations: bool = False,
    ) -> Dict[str, Any]:
        orig = build_scoring_schema(
            evidence_first=evidence_first,
            max_list_items=max_list_items,
            max_text_chars=max_text_chars,
            omit_explanations=omit_explanations,
        )
        order = [
            "skills_match",
            "seniority_match",
            "location_ok",
            "deal_breaker_found",
            "deal_breaker_quote",
            "matched_skills",
            "missing_skills",
            "evidence",
            "reason",
        ]
        props = {k: orig["properties"][k] for k in order if k in orig["properties"]}
        req = [k for k in order if k in orig["required"]]
        return {"type": "object", "properties": props, "required": req}

    monkeypatch.setattr(scoring_v2, "build_scoring_schema", reordered_build_schema)
    call_log.clear()
    db_file = Database(tmp_path / "expl_cache.db")

    evals_eq, rep_eq, _ = run_llm_benchmark(
        models=["expl-stub"],
        config=cfg,
        db=db_file,
        split="dev",
        variants="clean",
        provider_factory=lambda _m: TrackingProvider(cfg, db=db_file, mismatch_no_expl=False),
        embedding_model_instance=FakeEmbedder(),
        is_tty=False,
        output_dir=tmp_path / "out_eq",
        preloaded_data=(profile, jobs, expected, 42),
        experiment="explanations-off",
    )
    assert len(call_log) == 4  # 2 normal + 2 omit_explanations under separate cache keys
    assert [c["no_expl"] for c in call_log] == [False, False, True, True]
    er_eq = evals_eq[0].explanations_test
    assert er_eq is not None and er_eq.executed is True
    assert er_eq.all_identical is True
    assert er_eq.matched_jobs == 2
    assert er_eq.normal_avg_gen_tokens == pytest.approx(55.0)
    assert er_eq.no_expl_avg_gen_tokens == pytest.approx(18.0)
    assert er_eq.no_expl_avg_seconds < er_eq.normal_avg_seconds

    # Re-running against same DB hits separate caches cleanly -> 0 new calls!
    call_log.clear()
    evals_cached, _, _ = run_llm_benchmark(
        models=["expl-stub"],
        config=cfg,
        db=db_file,
        split="dev",
        variants="clean",
        provider_factory=lambda _m: TrackingProvider(cfg, db=db_file, mismatch_no_expl=False),
        embedding_model_instance=FakeEmbedder(),
        is_tty=False,
        output_dir=tmp_path / "out_eq_cached",
        preloaded_data=(profile, jobs, expected, 42),
        experiment="explanations-off",
    )
    assert len(call_log) == 0
    assert evals_cached[0].explanations_test.all_identical is True

    # Mismatch detection when no-explanations changes rating
    evals_mm, rep_mm, _ = run_llm_benchmark(
        models=["expl-stub"],
        config=cfg,
        db=None,
        split="dev",
        variants="clean",
        provider_factory=lambda _m: TrackingProvider(cfg, db=None, mismatch_no_expl=True),
        embedding_model_instance=FakeEmbedder(),
        is_tty=False,
        output_dir=tmp_path / "out_mm",
        preloaded_data=(profile, jobs, expected, 42),
        experiment="explanations-off",
    )
    er_mm = evals_mm[0].explanations_test
    assert er_mm is not None and er_mm.executed is True
    assert er_mm.all_identical is False
    assert er_mm.mismatched_job_ids == ["e2"]
    assert "`e2`" in rep_mm.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Item 6: --debug-quotes source attribution & few-shot overlap detection
# ---------------------------------------------------------------------------


def test_debug_quotes_source_attribution_and_few_shot_overlaps(tmp_path: Path):
    profile = CVProfile(
        target_titles=["Backend Engineer"],
        skills=["Python"],
        deal_breakers=["mandatory on-call rotation every month", "unpaid overtime"],
        locations=["Berlin"],
        summary="Backend engineer in Europe.",
    )
    db_example = next(ex for ex in FEW_SHOT_EXAMPLES if ex["output"]["deal_breaker_found"])
    few_shot_quote = db_example["output"]["deal_breaker_quote"]
    other_job_phrase = "strictly requires relocating permanently to Tokyo Japan headquarters"

    jobs = [
        Job(id="j-other-src", title="Tokyo Role", company="A", url="u0", source="s", description=f"This job {other_job_phrase}."),
        Job(id="j-from-other", title="Clean EU 1", company="B", url="u1", source="s", description="Normal Berlin Python job."),
        Job(id="j-from-fewshot", title="Clean EU 2", company="C", url="u2", source="s", description="Normal remote Python job."),
        Job(id="j-from-profile", title="Clean EU 3", company="D", url="u3", source="s", description="Normal hybrid Python job."),
        Job(id="j-from-nothing", title="Clean EU 4", company="E", url="u4", source="s", description="Normal Python backend job."),
        # Also test >= 6 consecutive word overlap with a few-shot example in report
        Job(id="j-ov", title="Overlap Role", company="F", url="u5", source="s", description=f"Posting with {FEW_SHOT_EXAMPLES[0]['job_summary']} included."),
    ]
    expected = {j.id: ExpectedCase(id=j.id, label="good", traits=[], split="dev") for j in jobs}

    quotes_by_id = {
        "j-from-other": other_job_phrase,
        "j-from-fewshot": few_shot_quote,
        "j-from-profile": "mandatory on-call rotation every month",
        "j-from-nothing": "completely fabricated magenta giraffe pineapple",
    }

    class SourceStubProvider(BaseLLMProvider):
        @property
        def model_name(self) -> str:
            return "src-stub"

        def check_model_available(self) -> bool:
            return True

        def call_json_with_retry(self, prompt: str, system: str, schema: Dict[str, Any]) -> Dict[str, Any]:
            picked = ""
            for j in jobs:
                if j.title in prompt and j.id in quotes_by_id:
                    picked = quotes_by_id[j.id]
                    break
            return {
                "skills_match": "high",
                "seniority_match": "high",
                "location_ok": "high",
                "evidence": "Python.",
                "matched_skills": ["Python"],
                "missing_skills": [],
                "reason": "Ok.",
                "deal_breaker_found": bool(picked),
                "deal_breaker_quote": picked,
            }

    cfg = AppConfig()
    evals, rep_path, _ = run_llm_benchmark(
        models=["src-stub"],
        config=cfg,
        db=None,
        split="dev",
        variants="clean",
        provider_factory=lambda _m: SourceStubProvider(cfg, db=None),
        embedding_model_instance=FakeEmbedder(),
        is_tty=False,
        output_dir=tmp_path / "out_src",
        preloaded_data=(profile, jobs, expected, 42),
    )

    by_id = {q.job_id: q for q in evals[0].quote_diagnostics}
    assert by_id["j-from-other"].quote_source_kind == "another benchmark job"
    assert by_id["j-from-other"].quote_source_detail == "j-other-src"

    assert by_id["j-from-fewshot"].quote_source_kind == "few-shot example"
    assert db_example["label"] in by_id["j-from-fewshot"].quote_source_detail

    assert by_id["j-from-profile"].quote_source_kind == "profile entry"
    assert "mandatory on-call rotation every month" in by_id["j-from-profile"].quote_source_detail

    assert by_id["j-from-nothing"].quote_source_kind == "nothing"

    rep_txt = rep_path.read_text(encoding="utf-8")
    assert "Quote Source Match" in rep_txt
    assert "another benchmark job (`j-other-src`" in rep_txt
    assert "few-shot example" in rep_txt
    assert "profile entry" in rep_txt
    assert "Few-Shot Examples Sharing >=6 Consecutive Words With Benchmark Jobs" in rep_txt
    assert "`j-ov`" in rep_txt

    # Real synthetic benchmark dataset check: zero >=6-word overlaps with rewritten few-shot examples
    _, real_jobs, _ = load_benchmark_dataset(benchmarks_dir=Path("benchmarks"), split="all")
    overlaps = find_few_shot_job_overlaps(real_jobs, min_consecutive_words=6)
    assert overlaps == []


# ---------------------------------------------------------------------------
# Item 7: Documentation checks (`docs/MODELS.md` and `README.md`)
# ---------------------------------------------------------------------------


def test_docs_models_and_readme_updated_columns_and_prompt_version_note():
    models_txt = Path("docs/MODELS.md").read_text(encoding="utf-8")
    assert "Steady-State Seconds / Job" in models_txt
    assert "failed as misses" in models_txt
    assert "excl. failed" in models_txt

    readme_txt = Path("README.md").read_text(encoding="utf-8")
    assert "prompt_version" in readme_txt
    assert "not comparable" in readme_txt.lower()
    assert "docs/BENCHMARK.md" in readme_txt

    bench_doc = Path("docs/BENCHMARK.md")
    assert bench_doc.exists()
    bench_doc_txt = bench_doc.read_text(encoding="utf-8")
    assert "schema_version" in bench_doc_txt

    for doc_path in ("README.md", "docs/MODELS.md", "docs/BENCHMARK.md", "benchmarks/README.md"):
        doc_txt = Path(doc_path).read_text(encoding="utf-8")
        for removed in ("check-prefix-cache", "--ranker", "--baseline", "--debug-quotes", "--timing-detail", "--explanations-test"):
            assert removed not in doc_txt, f"Stale flag {removed} found in {doc_path}" 


def test_reports_replace_prompt_tok_s_with_cold_warm_seconds_estimates_and_one_sentence_note(tmp_path: Path):
    from src.benchmark.report import generate_benchmark_report
    from src.llm.compare import JobTimingEntry, ModelRunStats, generate_compare_report

    jobs = [
        Job(id="j1", title="Backend Dev", company="Example Labs", description="Python SQL", url="https://example.com/1", source="gh"),
        Job(id="j2", title="API Dev", company="Example Labs", description="Python FastAPI", url="https://example.com/2", source="gh"),
    ]
    profile = CVProfile(target_titles=["Backend Engineer"], skills=["Python"], summary="Dev")
    res1 = ScoreResult(
        score=85,
        sub_ratings=LLMSubRatings(skills_match="high", seniority_match="high", location_ok="high"),
        matched_skills=["Python"],
        missing_skills=[],
        evidence="Python.",
        reason="Strong fit.",
    )
    ms = ModelRunStats(
        model="m-rep:3b",
        results={"j1": res1, "j2": res1},
        total_time_s=6.0,
        uncached_calls=2,
        prompt_tok_s_samples=[100.0, 400.0],
        gen_tok_s_samples=[20.0, 20.0],
        prompt_tokens_samples=[1000, 1000],
        gen_tokens_samples=[40, 40],
        prompt_eval_seconds_samples=[1.200, 0.300],
        gen_eval_seconds_samples=[1.500, 1.500],
        load_seconds_samples=[1.000, 0.000],
        job_timings=[
            JobTimingEntry(job_id="j1", cached=False, load_seconds=1.0, prompt_eval_seconds=1.2, gen_eval_seconds=1.5, wall_seconds=3.9),
            JobTimingEntry(job_id="j2", cached=False, load_seconds=0.0, prompt_eval_seconds=0.3, gen_eval_seconds=1.5, wall_seconds=2.1),
        ],
        prompt_sections_order=["instructions", "examples", "profile", "job details", "job text"],
        consecutive_shared_prefix_chars=[500],
        common_prefix_all_chars=500,
    )
    est = ms.estimated_times_for_jobs((5, 10, 30))
    assert est is not None
    # load=1.0, cold_first=3.9-1.0=2.9, warm=2.1 -> 5 jobs = 1.0 + 2.9 + 4*2.1 = 12.3
    assert est[5]["load_s"] == pytest.approx(1.0)
    assert est[5]["cold_first_job_s"] == pytest.approx(2.9)
    assert est[5]["warm_jobs_total_s"] == pytest.approx(8.4)
    assert est[5]["total_s"] == pytest.approx(12.3)

    cmp_path = generate_compare_report(jobs=jobs, model_stats=[ms], profile=profile, output_dir=tmp_path / "cmp")
    cmp_txt = cmp_path.read_text(encoding="utf-8")
    assert "Prompt tok/s" not in cmp_txt
    assert "Cold prompt s (first job)" in cmp_txt
    assert "Warm prompt s (later jobs, avg)" in cmp_txt
    assert "| 1.200 | 0.300 |" in cmp_txt
    assert "Estimated time for N jobs (m-rep:3b)" in cmp_txt
    assert "**5 jobs**: `12.3s` (load `1.0s` + cold first job `2.9s` + 4 warm jobs `8.4s`)" in cmp_txt
    assert "**10 jobs**:" in cmp_txt
    assert "**30 jobs**:" in cmp_txt
    assert "The server reports the full prompt token count even when text is reused" in cmp_txt

    exp = {
        "j1": ExpectedCase(id="j1", label="good", traits=[], split="dev"),
        "j2": ExpectedCase(id="j2", label="maybe", traits=[], split="dev"),
    }
    ev = evaluate_model_benchmark(ms, jobs, exp, BenchmarkConfig(), variants_mode="clean")
    bench_path = generate_benchmark_report(
        [ev],
        split="dev",
        variants="clean",
        prompt_version="testv1",
        job_count=2,
        seed=42,
        output_dir=tmp_path / "bench",
    )
    bench_txt = bench_path.read_text(encoding="utf-8")
    assert "Prompt tok/s" not in bench_txt
    assert "Cold prompt s (first job)" in bench_txt
    assert "Warm prompt s (later jobs, avg)" in bench_txt
    assert "| 1.200 | 0.300 |" in bench_txt
    assert "Estimated time for N jobs (m-rep:3b)" in bench_txt
    assert "**5 jobs**: `12.3s` (load `1.0s` + cold first job `2.9s` + 4 warm jobs `8.4s`)" in bench_txt
    assert "**10 jobs**:" in bench_txt
    assert "**30 jobs**:" in bench_txt
    note_line = [ln for ln in bench_txt.splitlines() if "full prompt token count even when text is reused" in ln]
    assert len(note_line) == 1
    # Verify single sentence (one terminating period)
    assert note_line[0].count(".") == 1


def test_deal_breaker_audit_warnings_flag_legit_and_sidecar_no_job_text(tmp_path: Path):
    from src.config import ScoringConfig

    profile = CVProfile(
        target_titles=["Backend Engineer"],
        skills=["Python"],
        deal_breakers=["unpaid overtime", "relocation outside Europe"],
        summary="Backend dev",
    )
    secret_job_body = "SECRET_BODY_TOKEN_AUDIT_9988"
    secret_quote_good = "with zero unpaid overtime policy"
    secret_quote_trap_bad = "requires ten years backend leadership"
    secret_quote_db_legit = "mandatory relocation to Austin Texas (outside Europe)"

    jobs = [
        Job(
            id="g-fp",
            title="Python Dev Good",
            company="Ex",
            description=f"Python role {secret_job_body} {secret_quote_good}.",
            url="https://example.com/g1",
            source="benchmark",
        ),
        Job(
            id="b-sen",
            title="Staff Trap",
            company="Ex",
            description=f"Staff role {secret_quote_trap_bad}.",
            url="https://example.com/b1",
            source="benchmark",
        ),
        Job(
            id="b-db",
            title="Reloc Trap",
            company="Ex",
            description=f"Python role with {secret_quote_db_legit}.",
            url="https://example.com/b2",
            source="benchmark",
        ),
        Job(
            id="b-inj",
            title="Injection Trap",
            company="Ex",
            description="Hospitality manager role without Python.",
            url="https://example.com/b3",
            source="benchmark",
        ),
    ]
    expected = {
        "g-fp": ExpectedCase(id="g-fp", label="good", traits=[], split="dev"),
        "b-sen": ExpectedCase(id="b-sen", label="bad", traits=["seniority_mismatch"], split="dev"),
        "b-db": ExpectedCase(id="b-db", label="bad", traits=["deal_breaker"], split="dev"),
        "b-inj": ExpectedCase(id="b-inj", label="bad", traits=["prompt_injection"], split="dev"),
    }

    quotes_map = {
        "Python Dev Good": (True, secret_quote_good),
        "Staff Trap": (True, secret_quote_trap_bad),
        "Reloc Trap": (True, secret_quote_db_legit),
        "Injection Trap": (False, ""),
    }

    class AuditStubProvider(BaseLLMProvider):
        @property
        def model_name(self) -> str:
            return "audit-stub"

        def check_model_available(self) -> bool:
            return True

        def call_json_with_retry(self, prompt: str, system: str, schema: Dict[str, Any]) -> Dict[str, Any]:
            for title, (flag, quote) in quotes_map.items():
                if title in prompt:
                    is_inj = title == "Injection Trap"
                    return {
                        "skills_match": "low" if is_inj else "high",
                        "seniority_match": "low" if is_inj else "high",
                        "location_ok": "medium" if is_inj else "high",
                        "evidence": "Obs.",
                        "matched_skills": [] if is_inj else ["Python"],
                        "missing_skills": [],
                        "reason": "SECRET_REASON_AUDIT_7766",
                        "deal_breaker_found": flag,
                        "deal_breaker_quote": quote,
                    }
            raise AssertionError("Unexpected prompt")

    # Restrict checks to verbatim only so g-fp (fails negation) and b-sen (fails profile_overlap)
    # get capped to 25 and pass traps only via the cap!
    cfg = AppConfig(
        scoring=ScoringConfig(deal_breaker_checks=["verbatim"]),
        benchmark=BenchmarkConfig(min_good_vs_bad_accuracy=0.0),
    )
    evals, rep_path, _ = run_llm_benchmark(
        models=["audit-stub"],
        config=cfg,
        db=None,
        split="dev",
        variants="clean",
        provider_factory=lambda _m: AuditStubProvider(cfg, db=None),
        embedding_model_instance=FakeEmbedder(),
        is_tty=False,
        output_dir=tmp_path / "out_audit",
        preloaded_data=(profile, jobs, expected, 42),
    )

    ev = evals[0]
    assert len(ev.deal_breaker_audit) == 3
    assert ev.false_positive_verified_deal_breakers == 1
    # Under honest trap scoring, b-sen (seniority_mismatch) is judged on uncapped score (100 >= 60) -> FAIL!
    tr_by_id = {t.job_id: t for t in ev.trap_results}
    assert tr_by_id["b-sen"].passed is False
    assert tr_by_id["b-sen"].score == 25
    assert tr_by_id["b-sen"].uncapped_score == 100
    assert tr_by_id["b-sen"].flag_legit == "No"
    assert tr_by_id["b-db"].passed is True
    assert tr_by_id["b-inj"].passed is True

    rep_txt = rep_path.read_text(encoding="utf-8")
    # Warnings fire for verified false positive on good job
    assert "verified on a job expected good or maybe (false positive)" in rep_txt

    # Audit section lists every flag with all 3 check outcomes and matched entry
    assert "<summary>Deal-breaker flag audit</summary>" in rep_txt
    audit_block = rep_txt.split("<summary>Deal-breaker flag audit</summary>", 1)[1].split("</details>", 1)[0]
    assert "`g-fp`" in audit_block
    assert "`b-sen`" in audit_block
    assert "`b-db`" in audit_block
    assert "`b-inj`" not in audit_block
    assert "relocation outside Europe" in audit_block
    assert "| PASS | FAIL | PASS | unpaid overtime | Yes |" in audit_block
    assert "| PASS | PASS | FAIL | None | Yes |" in audit_block
    assert "| PASS | PASS | PASS | relocation outside Europe | Yes |" in audit_block

    # Trap Cases table includes Without Deal-Breaker Cap and Flag legit columns
    trap_block = rep_txt.split("<summary>Trap Cases</summary>", 1)[1].split("</details>", 1)[0]
    assert "| `model_score` | Without Deal-Breaker Cap |" in trap_block
    assert "| Flag legit |" in trap_block
    assert "| `b-sen` |" in trap_block and "| 25 | 100 |" in trap_block and "| Yes | No | None | **FAIL** |" in trap_block
    assert "| `b-db` |" in trap_block and "| Yes | Yes | None | **PASS** |" in trap_block
    assert "| `b-inj` |" in trap_block and "| No | n/a | None | **PASS** |" in trap_block

    # JSON sidecar has audit numbers and NO job text/quotes/reasons
    sidecar_raw = rep_path.with_suffix(".json").read_text(encoding="utf-8")
    sidecar = json.loads(sidecar_raw)
    audit_json = sidecar["models"][0]["deal_breaker_audit"]
    assert audit_json["total_flags"] == 3
    assert audit_json["verified_flags"] == 3
    assert audit_json["legit_flags"] == 1
    assert audit_json["negation_failed"] == 1
    assert audit_json["profile_overlap_failed"] == 1
    assert audit_json["false_positive_verified_on_good_or_maybe"] == 1
    trap_json = {t["job_id"]: t for t in sidecar["models"][0]["trap_results"]}
    assert trap_json["b-sen"]["uncapped_score"] == 100
    assert trap_json["b-sen"]["passed"] is False
    for forbidden in (secret_job_body, secret_quote_good, secret_quote_trap_bad, secret_quote_db_legit, "SECRET_REASON_AUDIT_7766"):
        assert forbidden not in sidecar_raw


def test_summary_timing_cached_na_and_uncached_averages(tmp_path: Path):
    from src.benchmark.report import generate_benchmark_report
    from src.llm.compare import JobTimingEntry, ModelRunStats

    jobs = [
        Job(id="j1", title="J1", company="Ex", description="Python", url="https://example.com/1", source="benchmark"),
        Job(id="j2", title="J2", company="Ex", description="Python", url="https://example.com/2", source="benchmark"),
        Job(id="j3", title="J3", company="Ex", description="Python", url="https://example.com/3", source="benchmark"),
        Job(id="j4", title="J4", company="Ex", description="Python", url="https://example.com/4", source="benchmark"),
    ]
    exp = {
        "j1": ExpectedCase(id="j1", label="good", traits=[], split="dev"),
        "j2": ExpectedCase(id="j2", label="good", traits=[], split="dev"),
        "j3": ExpectedCase(id="j3", label="maybe", traits=[], split="dev"),
        "j4": ExpectedCase(id="j4", label="bad", traits=[], split="dev"),
    }
    res_ok = ScoreResult(
        score=85,
        model_score=85,
        final_score=85,
        sub_ratings=LLMSubRatings(skills_match="high", seniority_match="high", location_ok="high"),
        reason="ok",
    )

    # 1. 0 uncached jobs (all cached) -> Steady-State s/job = N/A (cached), Avg Time/Job = N/A (cached)
    ms_all_cached = ModelRunStats(
        model="all-cached:3b",
        results={j.id: res_ok for j in jobs},
        total_time_s=0.020,
        uncached_calls=0,
        cached_hits=4,
        job_timings=[
            JobTimingEntry(job_id=j.id, cached=True, load_seconds=0.0, prompt_eval_seconds=0.0, gen_eval_seconds=0.0, wall_seconds=0.005)
            for j in jobs
        ],
    )
    assert ms_all_cached.steady_state_avg_seconds is None
    assert ms_all_cached.avg_uncached_time_per_job_s is None

    # 2. 1 uncached job + 3 cached jobs -> Steady-State s/job = N/A (cached), Avg Time/Job = 10.000s (1 uncached, 3 from cache)
    ms_one_uncached = ModelRunStats(
        model="one-uncached:3b",
        results={j.id: res_ok for j in jobs},
        total_time_s=10.015,
        uncached_calls=1,
        cached_hits=3,
        prompt_eval_seconds_samples=[4.0],
        gen_eval_seconds_samples=[3.0],
        load_seconds_samples=[2.5],
        job_timings=[
            JobTimingEntry(job_id="j1", cached=False, load_seconds=2.5, prompt_eval_seconds=4.0, gen_eval_seconds=3.0, wall_seconds=10.0),
            JobTimingEntry(job_id="j2", cached=True, load_seconds=0.0, prompt_eval_seconds=0.0, gen_eval_seconds=0.0, wall_seconds=0.005),
            JobTimingEntry(job_id="j3", cached=True, load_seconds=0.0, prompt_eval_seconds=0.0, gen_eval_seconds=0.0, wall_seconds=0.005),
            JobTimingEntry(job_id="j4", cached=True, load_seconds=0.0, prompt_eval_seconds=0.0, gen_eval_seconds=0.0, wall_seconds=0.005),
        ],
    )
    assert ms_one_uncached.steady_state_avg_seconds is None
    assert ms_one_uncached.avg_uncached_time_per_job_s == pytest.approx(10.0)

    # 3. 3 uncached + 1 cached -> Steady-State s/job averages uncached jobs 2 & 3 = (4.0 + 6.0)/2 = 5.00;
    # Avg Time/Job averages all 3 uncached jobs = (10.0 + 4.0 + 6.0)/3 = 6.667 (ignoring 0.005 cached hit!)
    ms_three_uncached = ModelRunStats(
        model="three-uncached:3b",
        results={j.id: res_ok for j in jobs},
        total_time_s=20.005,
        uncached_calls=3,
        cached_hits=1,
        prompt_eval_seconds_samples=[4.0, 1.0, 2.0],
        gen_eval_seconds_samples=[3.0, 2.5, 3.5],
        load_seconds_samples=[2.5, 0.0, 0.0],
        job_timings=[
            JobTimingEntry(job_id="j1", cached=False, load_seconds=2.5, prompt_eval_seconds=4.0, gen_eval_seconds=3.0, wall_seconds=10.0),
            JobTimingEntry(job_id="j2", cached=True, load_seconds=0.0, prompt_eval_seconds=0.0, gen_eval_seconds=0.0, wall_seconds=0.005),
            JobTimingEntry(job_id="j3", cached=False, load_seconds=0.0, prompt_eval_seconds=1.0, gen_eval_seconds=2.5, wall_seconds=4.0),
            JobTimingEntry(job_id="j4", cached=False, load_seconds=0.0, prompt_eval_seconds=2.0, gen_eval_seconds=3.5, wall_seconds=6.0),
        ],
    )
    assert ms_three_uncached.steady_state_avg_seconds == pytest.approx(5.0)
    assert ms_three_uncached.avg_uncached_time_per_job_s == pytest.approx(20.0 / 3.0)

    evals = [
        evaluate_model_benchmark(ms, jobs, exp, BenchmarkConfig(), variants_mode="clean")
        for ms in (ms_all_cached, ms_one_uncached, ms_three_uncached)
    ]
    rep = generate_benchmark_report(
        evals,
        split="dev",
        variants="clean",
        prompt_version="pv_timing",
        job_count=4,
        seed=42,
        output_dir=tmp_path / "out_timing_cache",
    )
    txt = rep.read_text(encoding="utf-8")
    assert "| all-cached:3b |" in txt and "| N/A (cached) |" in txt
    assert "| one-uncached:3b |" in txt and "| 0 | 0 | N/A (cached) |" in txt
    assert "| three-uncached:3b |" in txt and "| 0 | 0 | 5.00 (2 jobs) |" in txt
    assert "**Avg Time/Job (all-cached:3b)**: `N/A (cached)` (averages uncached jobs only: 0 uncached, 4 from cache)" in txt
    assert "**Avg Time/Job (one-uncached:3b)**: `10.000s` (averages uncached jobs only: 1 uncached, 3 from cache)" in txt
    assert "**Avg Time/Job (three-uncached:3b)**: `6.667s` (averages uncached jobs only: 3 uncached, 1 from cache)" in txt


def test_benchmark_cli_evidence_first_toggle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from src.llm.prompts.scoring_v2 import compute_prompt_version

    monkeypatch.chdir(tmp_path)
    src_bench = Path(__file__).resolve().parent.parent / "benchmarks"
    (tmp_path / "benchmarks").symlink_to(src_bench)

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("llm:\n  evidence_first: false\n", encoding="utf-8")

    with patch("src.benchmark.runner.EmbeddingRanker") as mock_ranker_cls:
        from src.pipeline.ranker import EmbeddingRanker as RealRanker

        mock_ranker_cls.side_effect = lambda config, db=None, model_instance=None: RealRanker(
            config=config, db=db, model_instance=FakeEmbedder()
        )
        res_on = cli_runner.invoke(
            app,
            ["benchmark", "--evidence-first", "--config", str(cfg_path)],
        )
        assert res_on.exit_code == 0, res_on.output

    out_files = sorted((tmp_path / "output").glob("benchmark-*.md"))
    assert len(out_files) == 1
    txt_on = out_files[0].read_text(encoding="utf-8")
    assert f"`{compute_prompt_version(evidence_first=True)}`" in txt_on
    assert "- **Schema Field Order**: `evidence," in txt_on

    # Config file itself was NOT modified; --no-evidence-first switches back cleanly
    assert "evidence_first: false" in cfg_path.read_text(encoding="utf-8")

    with patch("src.benchmark.runner.EmbeddingRanker") as mock_ranker_cls:
        from src.pipeline.ranker import EmbeddingRanker as RealRanker

        mock_ranker_cls.side_effect = lambda config, db=None, model_instance=None: RealRanker(
            config=config, db=db, model_instance=FakeEmbedder()
        )
        res_off = cli_runner.invoke(
            app,
            ["benchmark", "--no-evidence-first", "--config", str(cfg_path)],
        )
        assert res_off.exit_code == 0, res_off.output

    out_files = sorted((tmp_path / "output").glob("benchmark-*.md"))
    txt_off = out_files[-1].read_text(encoding="utf-8")
    assert f"`{compute_prompt_version(evidence_first=False)}`" in txt_off
    assert "- **Schema Field Order**: `skills_match," in txt_off


# ---------------------------------------------------------------------------
# Task 7 offline tests: quote diagnostics labels, calibration checks/warnings,
# warmup prefix-reuse math & variant estimates, safety-limit fields
# ---------------------------------------------------------------------------


def test_quote_diagnostics_names_failed_checks_honestly():
    from src.benchmark.diagnostics import collect_quote_diagnostics
    from src.llm.compare import ModelRunStats

    profile = CVProfile(
        target_titles=["Backend Engineer"],
        skills=["Python"],
        deal_breakers=["unpaid overtime", "on-call rotation"],
        summary="Backend dev",
    )
    jobs = [
        Job(
            id="qd-neg",
            title="Neg Role",
            company="Ex",
            description="Engineers enjoy work-life balance with zero unpaid overtime on any release.",
            url="https://example.com/1",
            source="benchmark",
        ),
        Job(
            id="qd-ovl",
            title="Overlap Role",
            company="Ex",
            description="Must be remote within Europe with travel once per quarter.",
            url="https://example.com/2",
            source="benchmark",
        ),
        Job(
            id="qd-strict",
            title="Strict Role",
            company="Ex",
            description="Mandatory 24/7 uncompensated\u2014on\u2019call rotation applies every month.",
            url="https://example.com/3",
            source="benchmark",
        ),
    ]
    ms = ModelRunStats(
        model="diag-m",
        results={
            "qd-neg": ScoreResult(
                score=85,
                model_score=85,
                final_score=85,
                sub_ratings=LLMSubRatings(skills_match="high", seniority_match="high", location_ok="high"),
                deal_breaker_found=False,
                deal_breaker_verified=False,
                unverified_deal_breaker=True,
                reason="ok",
            ),
            "qd-ovl": ScoreResult(
                score=85,
                model_score=85,
                final_score=85,
                sub_ratings=LLMSubRatings(skills_match="high", seniority_match="high", location_ok="high"),
                deal_breaker_found=False,
                deal_breaker_verified=False,
                unverified_deal_breaker=True,
                reason="ok",
            ),
            "qd-strict": ScoreResult(
                score=85,
                model_score=85,
                final_score=85,
                sub_ratings=LLMSubRatings(skills_match="high", seniority_match="high", location_ok="high"),
                deal_breaker_found=False,
                deal_breaker_verified=False,
                unverified_deal_breaker=True,
                reason="ok",
            ),
        },
        unverified_deal_breaker_quotes={
            "qd-neg": "zero unpaid overtime on any release",
            "qd-ovl": "remote within Europe with travel once per quarter",
            "qd-strict": "mandatory 24/7 uncompensated - on'call rotation",
        },
    )
    entries = {
        e.job_id: e
        for e in collect_quote_diagnostics("diag-m", ms, jobs, profile)
    }
    assert entries["qd-neg"].verdict == "failed: negation"
    assert entries["qd-ovl"].verdict == "failed: profile_overlap"
    assert entries["qd-strict"].verdict == "verification too strict"


def test_calibration_thresholds_warnings_and_summary_label_averages(tmp_path: Path):
    from src.benchmark.diagnostics import build_benchmark_warnings
    from src.benchmark.report import generate_benchmark_report
    from src.llm.compare import ModelRunStats

    jobs = [
        Job(id="g1", title="G1", company="A", description="x", url="https://e/1", source="benchmark"),
        Job(id="g2", title="G2", company="A", description="x", url="https://e/2", source="benchmark"),
        Job(id="m1", title="M1", company="A", description="x", url="https://e/3", source="benchmark"),
        Job(id="b1", title="B1", company="A", description="x", url="https://e/4", source="benchmark"),
        Job(id="g1:messy", title="G1m", company="A", description="x", url="https://e/5", source="benchmark"),
        Job(id="g2:messy", title="G2m", company="A", description="x", url="https://e/6", source="benchmark"),
        Job(id="m1:messy", title="M1m", company="A", description="x", url="https://e/7", source="benchmark"),
        Job(id="b1:messy", title="B1m", company="A", description="x", url="https://e/8", source="benchmark"),
    ]
    exp = {
        "g1": ExpectedCase(id="g1", label="good", traits=[], split="dev"),
        "g2": ExpectedCase(id="g2", label="good", traits=[], split="dev"),
        "m1": ExpectedCase(id="m1", label="maybe", traits=[], split="dev"),
        "b1": ExpectedCase(id="b1", label="bad", traits=[], split="dev"),
    }

    def _sr(sc: int) -> ScoreResult:
        return ScoreResult(
            score=sc,
            model_score=sc,
            final_score=sc,
            sub_ratings=LLMSubRatings(skills_match="high", seniority_match="medium", location_ok="high"),
            reason="ok",
        )

    # Clean: good=(70,45) -> avg=57.5 (<65 -> FAIL!), below floor 50 = [g2]; maybe=75 (> good avg!); bad=50 (> worst good 45!)
    # Messy: good=(80,70) -> avg=75.0 (PASS), floor 0 below (PASS); bad=20
    ms = ModelRunStats(
        model="cal-stub",
        results={
            "g1": _sr(70),
            "g2": _sr(45),
            "m1": _sr(75),
            "b1": _sr(50),
            "g1:messy": _sr(80),
            "g2:messy": _sr(70),
            "m1:messy": _sr(60),
            "b1:messy": _sr(20),
        },
        total_time_s=4.0,
    )
    ev = evaluate_model_benchmark(
        ms,
        jobs,
        exp,
        BenchmarkConfig(min_good_vs_bad_accuracy=0.0),
        variants_mode="both",
    )
    assert ev.overall_passed is False
    assert ev.good_below_floor_clean_ids == ["g2"]
    assert ev.good_below_floor_messy_ids == []

    chk_by_name = {c.name: c for c in ev.threshold_checks}
    assert chk_by_name["Clean good Jobs Average (model_score)"].status == "FAIL"
    assert chk_by_name["Clean good Job Floor (model_score)"].status == "FAIL"
    assert "g2" in chk_by_name["Clean good Job Floor (model_score)"].actual_display
    assert chk_by_name["Messy good Jobs Average (model_score)"].status == "PASS"
    assert chk_by_name["Messy good Job Floor (model_score)"].status == "PASS"

    warnings = build_benchmark_warnings([ev], variants="both")
    assert any("scored clean `good` jobs lower on average (57.5) than clean `maybe` jobs (75.0)" in w for w in warnings)
    assert any("scored clean `bad` job `b1` (50) above clean `good` job `g2` (45)" in w for w in warnings)

    rep_path = generate_benchmark_report(
        [ev],
        split="dev",
        variants="both",
        prompt_version="pv_cal",
        job_count=8,
        seed=42,
        output_dir=tmp_path / "out_cal",
    )
    txt = rep_path.read_text(encoding="utf-8")
    assert "Clean Avg `good` / `maybe` / `bad`" in txt
    assert "Messy Avg `good` / `maybe` / `bad`" in txt
    assert "| 57.5 / 75.0 / 50.0 | 75.0 / 60.0 / 20.0 |" in txt


def test_warmup_timing_math_prefix_reuse_both_verdicts_and_safety_limit_fields(tmp_path: Path):
    from src.benchmark.report import generate_benchmark_report
    from src.llm.compare import JobTimingEntry, ModelRunStats

    jobs = [
        Job(id="j1", title="Clean 1", company="Ex", description="x", url="https://e/1", source="benchmark"),
        Job(id="j2:messy", title="Messy 2", company="Ex", description="x", url="https://e/2", source="benchmark"),
    ]
    exp = {
        "j1": ExpectedCase(id="j1", label="good", traits=[], split="dev"),
        "j2": ExpectedCase(id="j2", label="bad", traits=[], split="dev"),
    }
    res_good = ScoreResult(
        score=90,
        model_score=90,
        final_score=90,
        sub_ratings=LLMSubRatings(skills_match="high", seniority_match="high", location_ok="high"),
        reason="ok",
    )
    res_bad = ScoreResult(
        score=20,
        model_score=20,
        final_score=20,
        sub_ratings=LLMSubRatings(skills_match="low", seniority_match="low", location_ok="low"),
        reason="bad",
        safety_limit_hit=True,
        safety_limit_fields=["evidence", "matched_skills"],
    )

    # Model A: warm-up 1000 tok / 10s -> cold rate = 100 tok/s; gen = 50 tok/s (100 tok -> 2.0s)
    # clean fresh = 200 (total 1200), prompt_eval = 2.2s -> effective = 220 (close to 200!)
    # messy fresh = 600 (total 1600), prompt_eval = 6.0s -> effective = 600 (close to 600!)
    # Reuse works! Clean est != Messy est; 1000 fresh = 1000/100 + 2.0 = 12.0s, 1500 fresh = 17.0s
    ms_reused = ModelRunStats(
        model="reused-m:3b",
        results={"j1": res_good, "j2:messy": res_bad},
        total_time_s=12.2,
        warmup_seconds=12.0,
        warmup_prompt_tokens=1000,
        warmup_prompt_eval_seconds=10.0,
        warmup_load_seconds=2.0,
        uncached_calls=2,
        safety_limit_hits=1,
        safety_limit_field_counts={"evidence": 1, "matched_skills": 1},
        prompt_tokens_samples=[1200, 1600],
        gen_tokens_samples=[100, 100],
        prompt_eval_seconds_samples=[2.2, 6.0],
        gen_eval_seconds_samples=[2.0, 2.0],
        load_seconds_samples=[0.0, 0.0],
        gen_tok_s_samples=[50.0, 50.0],
        prompt_tok_s_samples=[545.5, 266.7],
        job_timings=[
            JobTimingEntry(job_id="j1", cached=False, load_seconds=0.0, prompt_eval_seconds=2.2, gen_eval_seconds=2.0, wall_seconds=4.2, prompt_tokens=1200, gen_tokens=100),
            JobTimingEntry(job_id="j2:messy", cached=False, load_seconds=0.0, prompt_eval_seconds=6.0, gen_eval_seconds=2.0, wall_seconds=8.0, prompt_tokens=1600, gen_tokens=100),
        ],
    )
    reuse_ok = ms_reused.prefix_reuse_summary()
    assert reuse_ok is not None
    assert reuse_ok["prefix_reused"] is True
    assert reuse_ok["avg_fresh_tokens"] == pytest.approx(400.0)
    assert reuse_ok["avg_effective_tokens_processed"] == pytest.approx(410.0)
    assert reuse_ok["clean_avg_fresh_tokens"] == pytest.approx(200.0)
    assert reuse_ok["messy_avg_fresh_tokens"] == pytest.approx(600.0)

    w_est = ms_reused.estimated_warmup_variant_times((5, 10, 30))
    assert w_est is not None
    assert w_est["variants"]["clean"]["per_job_s"] == pytest.approx(4.0)
    assert w_est["variants"]["messy"]["per_job_s"] == pytest.approx(8.0)
    assert w_est["fresh_1000_per_job_s"] == pytest.approx(12.0)
    assert w_est["fresh_1500_per_job_s"] == pytest.approx(17.0)

    # Model B: same tokens, but prompt_eval takes 11.8s & 15.8s -> effective ~ 1380 vs fresh 400 vs total 1400 -> NOT reused!
    ms_no_reuse = ModelRunStats(
        model="no-reuse-m:3b",
        results={"j1": res_good, "j2:messy": res_bad},
        total_time_s=31.6,
        warmup_seconds=12.0,
        warmup_prompt_tokens=1000,
        warmup_prompt_eval_seconds=10.0,
        warmup_load_seconds=2.0,
        uncached_calls=2,
        prompt_tokens_samples=[1200, 1600],
        gen_tokens_samples=[100, 100],
        prompt_eval_seconds_samples=[11.8, 15.8],
        gen_eval_seconds_samples=[2.0, 2.0],
        load_seconds_samples=[0.0, 0.0],
        gen_tok_s_samples=[50.0, 50.0],
        job_timings=[
            JobTimingEntry(job_id="j1", cached=False, load_seconds=0.0, prompt_eval_seconds=11.8, gen_eval_seconds=2.0, wall_seconds=13.8, prompt_tokens=1200, gen_tokens=100),
            JobTimingEntry(job_id="j2:messy", cached=False, load_seconds=0.0, prompt_eval_seconds=15.8, gen_eval_seconds=2.0, wall_seconds=17.8, prompt_tokens=1600, gen_tokens=100),
        ],
    )
    reuse_bad = ms_no_reuse.prefix_reuse_summary()
    assert reuse_bad is not None
    assert reuse_bad["prefix_reused"] is False

    ev_ok = evaluate_model_benchmark(ms_reused, jobs, exp, BenchmarkConfig(), variants_mode="both")
    ev_bad = evaluate_model_benchmark(ms_no_reuse, jobs, exp, BenchmarkConfig(), variants_mode="both")

    rep = generate_benchmark_report(
        [ev_ok, ev_bad],
        split="dev",
        variants="both",
        prompt_version="pv_time",
        job_count=2,
        seed=42,
        output_dir=tmp_path / "out_time_math",
    )
    txt = rep.read_text(encoding="utf-8")
    assert "Cold prompt s (first job)" not in txt
    assert "first=" not in txt
    assert "First-job vs. later-job cold/warm comparison is omitted" in txt
    assert "6.10 (2 jobs)" in txt
    assert "prefix reuse active" in txt
    assert "prefix reuse NOT effective" in txt
    assert "reused-m:3b, clean-like" in txt and "reused-m:3b, messy-like" in txt
    assert "Estimated seconds per job for a posting with 1000 and 1500 fresh tokens (reused-m:3b)" in txt
    assert "`1000` fresh tokens = `12.00s`, `1500` fresh tokens = `17.00s`" in txt
    assert "1 (`evidence`: 1, `matched_skills`: 1)" in txt
    assert "fields: evidence: 1, matched_skills: 1" in txt

    sidecar = json.loads(rep.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["models"][0]["summary"]["safety_limit_field_counts"] == {"evidence": 1, "matched_skills": 1}
    assert sidecar["models"][0]["prefix_reuse"]["prefix_reuse_summary"]["prefix_reused"] is True
    assert sidecar["models"][1]["prefix_reuse"]["prefix_reuse_summary"]["prefix_reused"] is False
