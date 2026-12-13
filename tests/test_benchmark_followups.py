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
    PREFIX_CACHE_OPTION_DIFFERENCES,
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
from src.models import CVProfile, Job, LLMSubRatings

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
    expected_steady = sum(j.wall_seconds for j in ms.job_timings[1:]) / 2.0
    assert ms.steady_state_avg_seconds == pytest.approx(expected_steady)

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


def test_prefix_cache_check_judged_by_seconds_option_ablations_and_check_speed_cli(tmp_path: Path):
    seen_payloads: List[Dict[str, Any]] = []

    def handler_reused_despite_constant_token_count(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        idx = len(seen_payloads)
        # Constant prompt_eval_count=1200 across all calls; reuse is strictly judged by prompt_eval_duration_s!
        dur = 900_000_000 if idx == 1 else (5_000_000 if idx == 2 else 40_000_000)
        return httpx.Response(
            200,
            content=_ndjson_stream(
                [
                    {"response": '{"skills_match":"high"}', "done": False},
                    {
                        "response": "",
                        "done": True,
                        "prompt_eval_count": 1200,
                        "prompt_eval_duration": dur,
                        "eval_count": 20,
                        "eval_duration": 100_000_000,
                    },
                ]
            ),
        )

    rep_yes = run_prefix_cache_check(
        "qwen3.5:0.8b",
        step="score",
        keep_alive="15m",
        num_ctx=4096,
        use_format=True,
        transport=httpx.MockTransport(handler_reused_despite_constant_token_count),
    )
    assert len(seen_payloads) == 3  # no ablations needed when shared start is reused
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
    assert rep_yes.verdict.startswith("YES")
    assert rep_yes.option_ablations == []

    # Option ablation case: `format` blocks prefix reuse; removing `format` restores reuse!
    ablation_requests: List[Dict[str, Any]] = []
    call_counter = {"round": {}}

    def handler_format_blocks_reuse(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3.5:0.8b"}]})
        body = json.loads(request.content.decode("utf-8"))
        if "prompt" not in body:
            return httpx.Response(200, json={"done": True})
        ablation_requests.append(body)
        # Speed calibration probe is short; prefix probe prompts have >1000 chars
        if len(body["prompt"]) < 400:
            return httpx.Response(
                200,
                content=_ndjson_stream(
                    [
                        {"response": '{"ok": true, "summary": "ok"}', "done": False},
                        {
                            "response": "",
                            "done": True,
                            "prompt_eval_count": 200,
                            "prompt_eval_duration": 1_000_000_000,
                            "eval_count": 50,
                            "eval_duration": 1_000_000_000,
                        },
                    ]
                ),
            )
        sig = (
            "num_ctx" in body.get("options", {}),
            "format" in body,
            "keep_alive" in body,
            "think" in body,
        )
        cnt_idx = call_counter["round"].get(sig, 0) + 1
        call_counter["round"][sig] = cnt_idx
        has_format = sig[1]
        # Reuse happens ONLY when `format` is removed and call > 1
        dur = 40_000_000 if (not has_format and cnt_idx >= 2) else 900_000_000
        return httpx.Response(
            200,
            content=_ndjson_stream(
                [
                    {"response": '{"target_titles": []}', "done": False},
                    {
                        "response": "",
                        "done": True,
                        "prompt_eval_count": 1200,
                        "prompt_eval_duration": dur,
                        "eval_count": 20,
                        "eval_duration": 100_000_000,
                    },
                ]
            ),
        )

    transport_ab = httpx.MockTransport(handler_format_blocks_reuse)
    notices: List[str] = []
    rep_ab = run_prefix_cache_check(
        "qwen3.5:0.8b",
        step="extract",
        transport=transport_ab,
        on_ablation_start=lambda: notices.append("retesting"),
    )
    assert rep_ab.reused_shared_prefix is False
    assert notices == ["retesting"]
    assert [ab.removed_option for ab in rep_ab.option_ablations] == ["num_ctx", "format", "keep_alive", "think"]
    assert rep_ab.culprit_options == ["format"]
    assert rep_ab.verdict.startswith("NO")

    # Old `check-prefix-cache` command must be removed
    assert cli_runner.invoke(app, ["check-prefix-cache"]).exit_code != 0

    # `check-speed --model ... --step extract` runs speed calibration + estimates + prefix check + ablations
    ablation_requests.clear()
    call_counter["round"].clear()
    db_file = tmp_path / "cs.db"
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(
        f"llm:\n  default:\n    model: qwen3.5:0.8b\n    keep_alive: 20m\n    num_ctx: 8192\npaths:\n  db_path: {db_file}\n",
        encoding="utf-8",
    )
    from src.llm import get_llm_provider as real_get_llm_provider

    with patch("src.cli.ModelLifecycleManager", return_value=ModelLifecycleManager(transport=transport_ab)), patch(
        "src.cli.get_llm_provider",
        side_effect=lambda cfg, db=None, **kw: real_get_llm_provider(cfg, db, transport=transport_ab, **kw),
    ):
        res = cli_runner.invoke(
            app,
            [
                "check-speed",
                "--model",
                "qwen3.5:0.8b",
                "--step",
                "extract",
                "--config",
                str(cfg_file),
            ],
        )
    assert res.exit_code == 0, res.output
    assert "1 extraction ~" in res.output
    assert "scoring 5 jobs ~" in res.output
    assert "10 jobs ~" in res.output
    assert "30 jobs ~" in res.output
    assert "Shared start was not reused" in res.output
    assert "prompt_eval_duration=0.900s" in res.output
    assert "Removing format restored shared-prefix reuse" in res.output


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
    few_shot_quote = FEW_SHOT_EXAMPLES[2]["output"]["deal_breaker_quote"]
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
    assert "Example 3" in by_id["j-from-fewshot"].quote_source_detail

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

    # Real synthetic benchmark dataset check: Example 3 vs bench-07 overlap is surfaced automatically
    _, real_jobs, _ = load_benchmark_dataset(benchmarks_dir=Path("benchmarks"), split="all")
    overlaps = find_few_shot_job_overlaps(real_jobs, min_consecutive_words=6)
    assert any("Example 3" in ov.example_label and ov.job_id == "bench-07" and ov.shared_word_count >= 6 for ov in overlaps)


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
