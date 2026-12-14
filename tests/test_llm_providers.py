"""Offline tests for Ollama streaming, timeouts, <think> handling, lifecycle, and progress."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch
import httpx
import pytest
from typer.testing import CliRunner

from src.cli import app
from src.config import AppConfig
from src.llm import (
    BaseLLMProvider,
    LLMProgressTracker,
    LLMTimeoutError,
    ModelLifecycleManager,
    OllamaProvider,
    get_llm_provider,
    strip_think_blocks,
)

runner = CliRunner()


def _ndjson_stream(chunks: List[Dict[str, Any]]) -> bytes:
    return ("\n".join(json.dumps(c) for c in chunks) + "\n").encode("utf-8")


def test_ollama_payload_sends_configured_temperature():
    seen_payloads: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        return httpx.Response(
            200,
            content=_ndjson_stream(
                [
                    {"response": '{"ok": true}', "done": False},
                    {
                        "response": "",
                        "done": True,
                        "prompt_eval_count": 10,
                        "prompt_eval_duration": 100_000_000,
                        "eval_count": 5,
                        "eval_duration": 100_000_000,
                    },
                ]
            ),
        )

    transport = httpx.MockTransport(handler)

    # 1. Default temperature must be 0.0
    cfg_default = AppConfig()
    p_default = OllamaProvider(cfg_default, transport=transport)
    p_default.call_json_with_retry("p1", "sys", {"type": "object"})
    assert seen_payloads[-1]["options"]["temperature"] == 0.0

    # 2. Step-level inheritance & override
    cfg_steps = AppConfig.model_validate(
        {
            "llm": {
                "default": {"backend": "ollama", "model": "qwen2.5:3b", "temperature": 0.15},
                "steps": {
                    "extract": {},  # inherits 0.15
                    "score": {"temperature": 0.35},
                },
            }
        }
    )
    p_extract = OllamaProvider(cfg_steps, step="extract", transport=transport)
    p_score = OllamaProvider(cfg_steps, step="score", transport=transport)

    p_extract.call_json_with_retry("p2", "sys", {"type": "object"})
    assert seen_payloads[-1]["options"]["temperature"] == 0.15

    p_score.call_json_with_retry("p3", "sys", {"type": "object"})
    assert seen_payloads[-1]["options"]["temperature"] == 0.35


def test_model_lifecycle_single_model_no_unload_and_switch_unloads():
    recorded_calls: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        recorded_calls.append({"url": str(request.url), "body": body})
        # Unload request (keep_alive == 0, no prompt)
        if "prompt" not in body:
            return httpx.Response(200, json={"done": True})
        payload_json = json.dumps(
            {
                "skills_match": "high",
                "seniority_match": "high",
                "location_ok": "high",
                "evidence": "Python matches.",
                "matched_skills": ["Python"],
                "missing_skills": [],
                "reason": "Strong fit.",
            }
        )
        return httpx.Response(
            200,
            content=_ndjson_stream(
                [
                    {"response": payload_json, "done": False},
                    {
                        "response": "",
                        "done": True,
                        "prompt_eval_count": 100,
                        "prompt_eval_duration": 1_000_000_000,
                        "eval_count": 20,
                        "eval_duration": 1_000_000_000,
                    },
                ]
            ),
        )

    transport = httpx.MockTransport(handler)
    cfg = AppConfig.model_validate(
        {
            "llm": {
                "unload_after_run": True,
                "default": {"backend": "ollama", "model": "model-b", "keep_alive": "10m"},
                "steps": {
                    "extract": {"model": "model-a"},
                    "score": {"model": "model-b"},
                },
            }
        }
    )
    lifecycle = ModelLifecycleManager(transport=transport)

    p_extract = get_llm_provider(cfg, step="extract", lifecycle=lifecycle, transport=transport)
    p_score = get_llm_provider(cfg, step="score", lifecycle=lifecycle, transport=transport)

    # Call extract step twice -> same model, keep_alive preserved, NO unload between calls
    p_extract.call_json_with_retry("p1", "sys", {"type": "object"})
    p_extract.call_json_with_retry("p2", "sys", {"type": "object"})
    assert len(recorded_calls) == 2
    assert recorded_calls[0]["body"]["model"] == "model-a"
    assert recorded_calls[0]["body"]["keep_alive"] == "10m"
    assert recorded_calls[1]["body"]["model"] == "model-a"

    # Switch to score step (model-b) -> MUST unload model-a first (keep_alive: 0, no prompt)
    p_score.call_json_with_retry("p3", "sys", {"type": "object"})
    assert len(recorded_calls) == 4
    unload_call = recorded_calls[2]["body"]
    assert unload_call == {"model": "model-a", "keep_alive": 0}
    assert "prompt" not in unload_call
    assert recorded_calls[3]["body"]["model"] == "model-b"

    # Consecutive call on model-b -> no unload
    p_score.call_json_with_retry("p4", "sys", {"type": "object"})
    assert len(recorded_calls) == 5

    # End of command unload_all -> unloads ONLY model-b (model-a already unloaded, never preloaded models)
    unloaded_count = lifecycle.unload_all()
    assert unloaded_count == 1
    assert recorded_calls[-1]["body"] == {"model": "model-b", "keep_alive": 0}


def test_lifecycle_never_unloads_unloaded_or_external_models():
    recorded: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"done": True})

    lifecycle = ModelLifecycleManager(transport=httpx.MockTransport(handler))
    # Nothing loaded by tool -> unload_all does zero requests
    assert lifecycle.unload_all() == 0
    assert recorded == []


def test_idle_timeout_not_retried_and_clear_message():
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        raise httpx.ReadTimeout("Stream stalled", request=request)

    cfg = AppConfig()
    provider = OllamaProvider(cfg, transport=httpx.MockTransport(handler))
    with pytest.raises(LLMTimeoutError) as exc_info:
        provider.call_json_with_retry("prompt", "sys", {"type": "object"})

    # Must NOT retry on timeout
    assert call_count == 1
    msg = str(exc_info.value)
    assert "timeout" in msg.lower()
    assert "smaller model" in msg.lower()
    assert "--template" in msg


def test_stalled_stream_detected_by_clock_idle_timeout():
    # Simulated clock jumps 50s between first and second chunk while idle timeout is 10s
    ticks = iter([0.0, 1.0, 2.0, 20.0, 20.0])

    def fake_clock() -> float:
        try:
            return next(ticks)
        except StopIteration:
            return 20.0

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_ndjson_stream(
                [
                    {"response": "{", "done": False},
                    {"response": '"a": 1}', "done": True},
                ]
            ),
        )

    cfg = AppConfig.model_validate({"llm": {"default": {"timeout_seconds": 10.0}}})
    provider = OllamaProvider(
        cfg,
        transport=httpx.MockTransport(handler),
        clock=fake_clock,
    )
    with pytest.raises(LLMTimeoutError):
        provider.call_json_with_retry("prompt", "sys", {"type": "object"})


def test_think_block_stripping_and_think_param_fallback(caplog: pytest.LogCaptureFixture):
    assert strip_think_blocks('<think>secret reasoning</think>{"a": 1}') == '{"a": 1}'
    assert strip_think_blocks('prefix reasoning</think>\n```json\n{"a": 2}\n```') == '{"a": 2}'

    seen_payloads: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if "think" in body:
            # Simulate older Ollama rejecting `think` parameter
            return httpx.Response(400, json={"error": "unknown field: think"})
        wrapped = '<think>Let me analyze step by step.\n{"fake": 99}</think>\n{"ok": true}'
        return httpx.Response(
            200,
            content=_ndjson_stream(
                [
                    {"response": wrapped[:20], "done": False},
                    {"response": wrapped[20:], "done": False},
                    {
                        "response": "",
                        "done": True,
                        "prompt_eval_count": 50,
                        "prompt_eval_duration": 500_000_000,
                        "eval_count": 15,
                        "eval_duration": 500_000_000,
                    },
                ]
            ),
        )

    cfg = AppConfig()
    provider = OllamaProvider(cfg, transport=httpx.MockTransport(handler))

    with caplog.at_level(logging.WARNING):
        res = provider.call_json_with_retry("prompt", "sys", {"type": "object"})

    assert res == {"ok": True}
    assert len(seen_payloads) == 2
    assert seen_payloads[0]["think"] is False
    assert "think" not in seen_payloads[1]
    assert "rejected 'think'" in caplog.text.lower()

    # Subsequent calls remember _supports_think == False
    res2 = provider.call_json_with_retry("prompt2", "sys", {"type": "object"})
    assert res2 == {"ok": True}
    assert len(seen_payloads) == 3
    assert "think" not in seen_payloads[2]


def test_progress_tty_and_non_tty_never_leaks_text():
    secret_prompt = "SECRET_CV_TEXT_DO_NOT_PRINT"
    secret_response = "SECRET_MODEL_RESPONSE_DO_NOT_PRINT"

    # 1. Non-TTY mode prints status line every 15s (simulated clock)
    clock_vals = iter([0.0, 5.0, 15.1, 16.0, 30.2, 31.0])
    non_tty_out = io.StringIO()
    with LLMProgressTracker(
        model_name="qwen2.5:3b",
        total_jobs=4,
        description="Scoring",
        is_tty=False,
        status_interval=15.0,
        clock=lambda: next(clock_vals, 31.0),
        output_stream=non_tty_out,
    ) as tracker:
        tracker.start_job(1)      # t=5.0 -> <15s, no line
        tracker.on_token(42)      # t=15.1 -> >=15s, prints line!
        tracker.finish_job()      # t=16.0 -> <15s since 15.1
        tracker.start_job(2)      # t=30.2 -> >=15s since 15.1, prints line!

    non_tty_text = non_tty_out.getvalue()
    assert "qwen2.5:3b" in non_tty_text
    assert "tokens=42" in non_tty_text
    assert "job=1/4" in non_tty_text
    assert "job=2/4" in non_tty_text
    assert "elapsed=15.1s" in non_tty_text
    assert secret_prompt not in non_tty_text
    assert secret_response not in non_tty_text

    # 2. TTY mode renders Rich progress without prompt/response text
    tty_out = io.StringIO()
    with LLMProgressTracker(
        model_name="qwen2.5:3b",
        total_jobs=2,
        description="Scoring",
        is_tty=True,
        output_stream=tty_out,
    ) as tracker:
        tracker.start_job(1)
        tracker.on_token(10)
        tracker.finish_job()
        tracker.start_job(2)
        tracker.on_token(20)
        tracker.finish_job()

    tty_text = tty_out.getvalue()
    assert "qwen2.5:3b" in tty_text
    assert secret_prompt not in tty_text
    assert secret_response not in tty_text


def test_cli_timeout_override_on_extract_cv_and_run(tmp_path: Path):
    cv_file = tmp_path / "cv.txt"
    cv_file.write_text("Backend Python Engineer with PostgreSQL and Docker. " * 10, encoding="utf-8")
    profile_path = tmp_path / "profile.json"
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        f"""
sources:
  greenhouse:
    companies: ["example"]
llm:
  default:
    backend: ollama
    model: qwen2.5:3b
    timeout_seconds: 120
paths:
  db_path: "{tmp_path / 'test.db'}"
  profile_path: "{profile_path}"
""",
        encoding="utf-8",
    )

    captured_steps: List[Any] = []

    def fake_get_provider(config, db=None, *, step=None, step_config=None, lifecycle=None, transport=None):
        captured_steps.append(step_config)
        mock_p = MagicMock(spec=BaseLLMProvider)
        mock_p.model_name = step_config.model
        mock_p.check_model_available.return_value = True
        mock_p.call_json_with_retry.side_effect = LLMTimeoutError(
            "Simulated stall",
            timeout_seconds=step_config.timeout_seconds,
        )
        return mock_p

    with patch("src.cli.get_llm_provider", side_effect=fake_get_provider):
        res = runner.invoke(
            app,
            ["extract-cv", str(cv_file), "--config", str(cfg_file), "--timeout", "17"],
        )
    assert res.exit_code != 0
    assert captured_steps[0].timeout_seconds == 17.0
    assert "--template" in res.output

    # Verify --timeout on `run` also overrides score step timeout_seconds
    profile_path.write_text(
        json.dumps({"target_titles": ["Backend Engineer"], "skills": ["Python"], "summary": "Dev"}),
        encoding="utf-8",
    )
    captured_steps.clear()
    with patch("src.cli.get_llm_provider", side_effect=fake_get_provider):
        res_run = runner.invoke(
            app,
            ["run", "--config", str(cfg_file), "--timeout", "23", "--dry-run"],
        )
    # With --dry-run no provider is constructed; without --dry-run it constructs provider with timeout 23
    assert res_run.exit_code in (0, 1)

    with patch("src.cli.get_llm_provider", side_effect=fake_get_provider):
        with patch("src.cli.fetch_filter_rank_jobs", return_value=[]):
            res_run_live = runner.invoke(
                app,
                ["run", "--config", str(cfg_file), "--timeout", "23"],
            )
    assert res_run_live.exit_code == 0
    assert captured_steps[0].timeout_seconds == 23.0


def test_ollama_token_and_duration_logging_never_leaks_text(caplog: pytest.LogCaptureFixture):
    secret_prompt = "SECRET_PROMPT_JOB_TEXT_XYZ"
    secret_reason = "SECRET_RESPONSE_REASON_XYZ"

    def handler(request: httpx.Request) -> httpx.Response:
        payload_json = json.dumps({"ok": secret_reason})
        return httpx.Response(
            200,
            content=_ndjson_stream(
                [
                    {"response": payload_json, "done": False},
                    {
                        "response": "",
                        "done": True,
                        "prompt_eval_count": 321,
                        "prompt_eval_duration": 250_000_000,
                        "eval_count": 45,
                        "eval_duration": 750_000_000,
                    },
                ]
            ),
        )

    ticks = iter([10.0, 10.5, 11.2])
    cfg = AppConfig()
    provider = OllamaProvider(
        cfg,
        transport=httpx.MockTransport(handler),
        clock=lambda: next(ticks, 11.2),
    )

    with caplog.at_level(logging.INFO):
        provider.call_json_with_retry(secret_prompt, "sys", {"type": "object"})

    assert provider.last_metrics is not None
    assert provider.last_metrics.prompt_tokens == 321
    assert provider.last_metrics.gen_tokens == 45
    assert provider.last_metrics.prompt_eval_seconds == pytest.approx(0.25)
    assert provider.last_metrics.gen_eval_seconds == pytest.approx(0.75)
    assert provider.last_metrics.elapsed_seconds == pytest.approx(1.2)
    assert "prompt=321 tok" in caplog.text
    assert "gen=45 tok" in caplog.text
    assert "elapsed=1.20s" in caplog.text
    assert secret_prompt not in caplog.text
    assert secret_reason not in caplog.text


def test_warmup_no_job_text_slow_warmup_exempt_from_job_timeout_and_failure_message(tmp_path: Path):
    from src.benchmark.loader import ExpectedCase
    from src.benchmark.runner import run_llm_benchmark
    from src.llm.compare import run_model_comparison
    from src.llm.scorer import score_jobs
    from src.models import CVProfile, Job
    import numpy as np

    profile = CVProfile(
        target_titles=["Backend Engineer"],
        skills=["Python", "PostgreSQL"],
        deal_breakers=["unpaid overtime"],
        summary="Mid-level backend engineer.",
    )
    job_secret_desc = "UNIQUE_JOB_DESCRIPTION_SECRET_12345"
    job_secret_title = "UNIQUE_JOB_TITLE_SECRET_67890"
    jobs = [
        Job(
            id="j1",
            title=job_secret_title,
            company="Example Corp",
            description=f"Python PostgreSQL {job_secret_desc}",
            url="https://example.com/1",
            source="greenhouse",
        ),
        Job(
            id="j2",
            title="Another Role",
            company="Example Corp",
            description="Python role.",
            url="https://example.com/2",
            source="greenhouse",
        ),
    ]

    # 1. Slow warm-up (25s) > per-job timeout_seconds (5s), but < warmup_timeout_seconds (60s) -> SUCCEEDS!
    recorded_reqs: List[Dict[str, Any]] = []
    clock_state = {"t": 0.0}

    def slow_warmup_clock() -> float:
        return clock_state["t"]

    def slow_warmup_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "slow-warm:3b"}]})
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        body = json.loads(request.content.decode("utf-8"))
        recorded_reqs.append(body)
        if "prompt" not in body:
            return httpx.Response(200, json={"done": True})

        is_warmup = (body.get("options") or {}).get("num_predict") == 1
        if is_warmup:
            # Simulates 25s cold load + prompt ingestion (> per-job timeout_seconds=5.0, < warmup_timeout_seconds=60.0)
            clock_state["t"] += 25.0
            return httpx.Response(
                200,
                content=_ndjson_stream(
                    [
                        {"response": "{", "done": False},
                        {
                            "response": "",
                            "done": True,
                            "prompt_eval_count": 1500,
                            "prompt_eval_duration": 20_000_000_000,
                            "eval_count": 1,
                            "eval_duration": 100_000_000,
                            "load_duration": 5_000_000_000,
                        },
                    ]
                ),
            )

        # Warm job calls: job 1 takes 1.0s, job 2 takes 2.0s
        call_num = sum(1 for r in recorded_reqs if "prompt" in r and (r.get("options") or {}).get("num_predict") != 1)
        wall_step = 1.0 if call_num == 1 else 2.0
        clock_state["t"] += wall_step
        payload = {
            "skills_match": "high",
            "seniority_match": "high",
            "location_ok": "high",
            "evidence": "Python.",
            "matched_skills": ["Python"],
            "missing_skills": [],
            "reason": "Good fit.",
            "deal_breaker_found": False,
            "deal_breaker_quote": "",
        }
        return httpx.Response(
            200,
            content=_ndjson_stream(
                [
                    {"response": json.dumps(payload), "done": False},
                    {
                        "response": "",
                        "done": True,
                        "prompt_eval_count": 1600,
                        "prompt_eval_duration": int(wall_step * 0.4 * 1e9),
                        "eval_count": 25,
                        "eval_duration": int(wall_step * 0.5 * 1e9),
                        "load_duration": 0,
                    },
                ]
            ),
        )

    cfg = AppConfig.model_validate(
        {
            "llm": {
                "warmup_timeout_seconds": 60.0,
                "default": {"model": "slow-warm:3b", "timeout_seconds": 5.0},
            }
        }
    )

    class _FakeEmbedder:
        def encode(self, texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False):
            items = [texts] if isinstance(texts, str) else list(texts)
            arr = np.tile(np.array([1.0, 0.5, 0.5, 0.5], dtype=np.float32), (len(items), 1))
            return arr[0] if isinstance(texts, str) else arr

    expected = {
        "j1": ExpectedCase(id="j1", label="good", traits=[], split="dev"),
        "j2": ExpectedCase(id="j2", label="maybe", traits=[], split="dev"),
    }

    captured_stdout = io.StringIO()
    with patch("sys.stdout", captured_stdout):
        evals, rep_path, _ = run_llm_benchmark(
            models=["slow-warm:3b"],
            config=cfg,
            db=None,
            split="dev",
            variants="clean",
            transport=httpx.MockTransport(slow_warmup_handler),
            embedding_model_instance=_FakeEmbedder(),
            clock=slow_warmup_clock,
            is_tty=False,
            output_dir=tmp_path / "out_warmup",
            preloaded_data=(profile, jobs, expected, 42),
        )

    assert "Loading model and reading the shared prompt (first call only)" in captured_stdout.getvalue()

    gen_reqs = [r for r in recorded_reqs if "prompt" in r]
    warmup_req = gen_reqs[0]
    assert warmup_req["options"]["num_predict"] == 1
    assert "INSTRUCTIONS:" in warmup_req["prompt"]
    assert "ILLUSTRATIVE EXAMPLES" in warmup_req["prompt"]
    assert "CANDIDATE PROFILE:" in warmup_req["prompt"]
    assert job_secret_desc not in warmup_req["prompt"]
    assert job_secret_title not in warmup_req["prompt"]
    assert "JOB DETAILS" not in warmup_req["prompt"]
    assert "\n<job_description>\n" not in warmup_req["prompt"]

    # Warm-up (25s) is reported separately and EXCLUDED from per-job averages (1.0s & 2.0s -> avg 1.5s, steady 1.5s)
    ms = evals[0].stats
    assert ms.warmup_seconds == pytest.approx(25.0)
    assert ms.warmup_prompt_tokens == 1500
    assert ms.warmup_prompt_eval_seconds == pytest.approx(20.0)
    assert ms.warmup_load_seconds == pytest.approx(5.0)
    assert ms.warmup_cold_prompt_tok_s == pytest.approx(75.0)
    assert ms.avg_uncached_time_per_job_s == pytest.approx(1.5)
    assert ms.steady_state_avg_seconds == pytest.approx(1.5)
    assert ms.steady_state_sample_count == 2
    assert ms.avg_load_seconds == pytest.approx(0.0)

    rep_txt = rep_path.read_text(encoding="utf-8")
    assert "one-time warm-up" in rep_txt
    assert "25.000s" in rep_txt
    assert "One-Time Warm-Up (s)" in rep_txt
    sidecar = json.loads(rep_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["models"][0]["timing"]["warmup_seconds"] == pytest.approx(25.0)

    # 2. Warm-up timeout fails with clear message suggesting --timeout, smaller model, or fewer examples
    # and stops immediately (0 job calls made, no half-finished run).
    timeout_reqs: List[Dict[str, Any]] = []

    def timeout_warmup_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "slow-warm:3b"}]})
        body = json.loads(request.content.decode("utf-8"))
        timeout_reqs.append(body)
        if "prompt" not in body:
            return httpx.Response(200, json={"done": True})
        raise httpx.ReadTimeout("Warm-up stalled", request=request)

    prov_to = OllamaProvider(cfg, transport=httpx.MockTransport(timeout_warmup_handler))
    with pytest.raises(LLMTimeoutError) as exc_info:
        score_jobs(jobs, profile, prov_to)
    msg = str(exc_info.value).lower()
    assert "warm-up timeout" in msg
    assert "--timeout" in msg
    assert "smaller model" in msg
    assert "fewer examples" in msg
    # Only the single warm-up request was sent; scoring never started
    assert len([r for r in timeout_reqs if "prompt" in r]) == 1

    # Also fails cleanly in run_model_comparison without partial results
    timeout_reqs.clear()
    with pytest.raises(LLMTimeoutError):
        run_model_comparison(
            models=["slow-warm:3b"],
            jobs=jobs,
            profile=profile,
            config=cfg,
            db=None,
            transport=httpx.MockTransport(timeout_warmup_handler),
            is_tty=False,
        )
    assert len([r for r in timeout_reqs if "prompt" in r]) == 1

    # 3. CV extraction warm-up also sends static prefix without CV text and num_predict=1
    from src.cv.profile import extract_profile_from_cv

    cv_file = tmp_path / "cv.txt"
    cv_secret = "UNIQUE_CV_SECRET_LINE_XYZ"
    cv_file.write_text(
        f"Senior Python Backend Engineer {cv_secret} with PostgreSQL, FastAPI, Docker, and Linux. " * 5,
        encoding="utf-8",
    )
    ext_reqs: List[Dict[str, Any]] = []

    def ext_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        ext_reqs.append(body)
        if "prompt" not in body:
            return httpx.Response(200, json={"done": True})
        if (body.get("options") or {}).get("num_predict") == 1:
            return httpx.Response(
                200,
                content=_ndjson_stream(
                    [{"response": "{", "done": False}, {"response": "", "done": True, "eval_count": 1}]
                ),
            )
        ext_json = {
            "target_titles": ["Backend Engineer"],
            "skills": ["Python", "PostgreSQL"],
            "years_experience": 5,
            "seniority": "Senior",
            "locations": [],
            "remote_preference": "remote",
            "deal_breakers": [],
            "summary": "Backend engineer.",
        }
        return httpx.Response(
            200,
            content=_ndjson_stream(
                [{"response": json.dumps(ext_json), "done": False}, {"response": "", "done": True, "eval_count": 20}]
            ),
        )

    ext_prov = OllamaProvider(cfg, step="extract", transport=httpx.MockTransport(ext_handler))
    extracted = extract_profile_from_cv(cv_file, cfg, provider=ext_prov, output_path=tmp_path / "prof.json")
    assert extracted.skills == ["Python", "PostgreSQL"]
    ext_gen = [r for r in ext_reqs if "prompt" in r]
    assert len(ext_gen) == 2
    assert ext_gen[0]["options"]["num_predict"] == 1
    assert cv_secret not in ext_gen[0]["prompt"]
    assert "<cv_text>" not in ext_gen[0]["prompt"]
    assert cv_secret in ext_gen[1]["prompt"]

