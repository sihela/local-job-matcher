"""Offline tests for OpenRouter safeguards, confirmation, PII scan, and key handling."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List
import httpx
import pytest

from src.config import AppConfig
from src.llm.openrouter_provider import (
    OpenRouterConfirmationError,
    OpenRouterProvider,
    confirm_openrouter_usage,
    scan_profile_for_pii,
)
from src.models import CVProfile


def test_scan_profile_for_pii_detects_fields_without_leaking_values():
    profile = CVProfile(
        target_titles=["Backend Developer"],
        skills=["Python", "SQL"],
        years_experience=4,
        seniority="Mid-Level",
        locations=["Berlin, Germany"],
        remote_preference="remote",
        deal_breakers=["Contact me at +49 30 1234567"],
        summary="Reach me at candidate@example.org or https://linkedin.com/in/example-dev.",
    )
    flagged = scan_profile_for_pii(profile)
    assert set(flagged) == {"deal_breakers", "summary"}


def test_openrouter_confirmation_required_non_interactive_and_bypass():
    cfg = AppConfig()
    profile = CVProfile(target_titles=["Dev"], skills=["Python"], summary="Clean summary.")

    # Non-interactive without --yes or acknowledge_third_party -> fails
    with pytest.raises(OpenRouterConfirmationError, match="--yes"):
        confirm_openrouter_usage("score", cfg, profile=profile, yes=False, interactive=False)

    # Config acknowledge_third_party=true bypasses general confirmation when profile has no PII
    cfg_ack = AppConfig.model_validate({"llm": {"acknowledge_third_party": True}})
    confirm_openrouter_usage("score", cfg_ack, profile=profile, yes=False, interactive=False)

    # --yes bypasses confirmation
    confirm_openrouter_usage("extract", cfg, yes=True, interactive=False)


def test_openrouter_pii_scan_reports_field_names_only_and_requires_confirmation(capsys):
    cfg = AppConfig.model_validate({"llm": {"acknowledge_third_party": True}})
    secret_email = "private.person@example.org"
    secret_phone = "+1-555-234-5678"
    profile_with_pii = CVProfile(
        target_titles=["Backend Engineer"],
        skills=["Python"],
        deal_breakers=[f"Phone {secret_phone}"],
        summary=f"Email {secret_email}",
    )

    # Even with acknowledge_third_party=True, non-interactive without --yes refuses PII
    with pytest.raises(OpenRouterConfirmationError) as exc_info:
        confirm_openrouter_usage(
            "score", cfg, profile=profile_with_pii, yes=False, interactive=False
        )

    err_text = str(exc_info.value)
    captured = capsys.readouterr()
    combined = err_text + captured.err + captured.out

    assert "deal_breakers" in combined
    assert "summary" in combined
    # Values MUST NOT be printed!
    assert secret_email not in combined
    assert secret_phone not in combined

    # Interactive prompt declined -> fails
    with pytest.raises(OpenRouterConfirmationError):
        confirm_openrouter_usage(
            "score",
            cfg,
            profile=profile_with_pii,
            yes=False,
            interactive=True,
            prompt_fn=lambda _: "n",
        )

    # Interactive prompt accepted -> succeeds
    confirm_openrouter_usage(
        "score",
        cfg,
        profile=profile_with_pii,
        yes=False,
        interactive=True,
        prompt_fn=lambda _: "y",
    )


def test_openrouter_key_from_env_only_and_never_logged(monkeypatch, caplog):
    secret_key = "sk-or-super-secret-key-99999"
    cfg_key = "sk-or-config-ignored-11111"

    # Config api_key must be ignored if env var is absent
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    cfg = AppConfig.model_validate(
        {
            "llm": {
                "default": {"backend": "openrouter", "model": "org/synthetic-model"},
                "openrouter": {"api_key": cfg_key, "model": "org/synthetic-model"},
            }
        }
    )
    provider_no_env = OpenRouterProvider(cfg)
    assert provider_no_env.api_key == ""
    assert provider_no_env.check_model_available() is False

    # Env var used and never logged
    monkeypatch.setenv("OPENROUTER_API_KEY", secret_key)
    seen_auth: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("Authorization", ""))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"ok": True})}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5},
            },
        )

    provider = OpenRouterProvider(cfg, transport=httpx.MockTransport(handler))
    with caplog.at_level(logging.DEBUG):
        res = provider.call_json_with_retry("SECRET_PROMPT_BODY", "sys", {"type": "object"})

    assert res == {"ok": True}
    assert seen_auth == [f"Bearer {secret_key}"]
    assert secret_key not in caplog.text
    assert "SECRET_PROMPT_BODY" not in caplog.text


def test_openrouter_payload_sends_configured_temperature_and_max_tokens(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    seen_payloads: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"ok": True})}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    transport = httpx.MockTransport(handler)

    # 1. Default temperature (0.0) and default num_predict (1024)
    cfg_default = AppConfig.model_validate(
        {"llm": {"default": {"backend": "openrouter", "model": "org/synthetic-default"}}}
    )
    p_default = OpenRouterProvider(cfg_default, transport=transport)
    p_default.call_json_with_retry("p1", "sys", {"type": "object"})
    assert seen_payloads[-1]["temperature"] == 0.0
    assert seen_payloads[-1]["max_tokens"] == 1024

    # 2. Step-level override vs inherited default
    cfg_steps = AppConfig.model_validate(
        {
            "llm": {
                "default": {
                    "backend": "openrouter",
                    "model": "org/synthetic-model",
                    "temperature": 0.25,
                    "num_predict": 512,
                },
                "steps": {
                    "extract": {},  # inherits 0.25
                    "score": {"temperature": 0.7, "num_predict": 256},
                },
            }
        }
    )
    p_extract = OpenRouterProvider(cfg_steps, step="extract", transport=transport)
    p_score = OpenRouterProvider(cfg_steps, step="score", transport=transport)

    p_extract.call_json_with_retry("p2", "sys", {"type": "object"})
    assert seen_payloads[-1]["temperature"] == 0.25
    assert seen_payloads[-1]["max_tokens"] == 512

    p_score.call_json_with_retry("p3", "sys", {"type": "object"})
    assert seen_payloads[-1]["temperature"] == 0.7
    assert seen_payloads[-1]["max_tokens"] == 256
