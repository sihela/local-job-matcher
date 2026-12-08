"""Tests for examples/profile.example.json schema alignment, PII cleanliness, and --template."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch
import httpx
import pytest
from typer.testing import CliRunner

from src.cli import app
from src.cv.profile import PROFILE_JSON_SCHEMA
from src.db import Database
from src.llm import ModelLifecycleManager, get_llm_provider
from src.llm.openrouter_provider import scan_profile_for_pii
from src.models import CVProfile

runner = CliRunner()


def test_example_profile_validates_has_all_schema_fields_and_no_pii():
    example_path = Path("examples/profile.example.json")
    assert example_path.exists(), "examples/profile.example.json must exist"

    raw = json.loads(example_path.read_text(encoding="utf-8"))
    # Must contain EVERY field defined on CVProfile
    schema_fields = set(CVProfile.model_fields.keys())
    assert set(raw.keys()) == schema_fields

    profile = CVProfile.model_validate(raw)
    assert 2 <= len(profile.target_titles) <= 4
    assert 5 <= len(profile.skills) <= 10
    assert 1 <= len(profile.deal_breakers) <= 3
    assert profile.summary.strip() != ""

    # Must pass PII scan with zero findings
    assert scan_profile_for_pii(profile) == []


def test_profile_files_and_schema_use_noun_phrase_deal_breakers():
    # Schema descriptions must explain the noun-phrase convention
    model_desc = (CVProfile.model_fields["deal_breakers"].description or "").lower()
    json_schema_desc = PROFILE_JSON_SCHEMA["properties"]["deal_breakers"]["description"].lower()
    for desc in (model_desc, json_schema_desc):
        assert "refuses" in desc
        assert "unpaid overtime" in desc

    # Both committed profile files must validate and use noun-phrase deal-breakers
    for path_str in ("examples/profile.example.json", "benchmarks/profile.benchmark.json"):
        p = Path(path_str)
        assert p.exists(), f"{path_str} must exist"
        raw = json.loads(p.read_text(encoding="utf-8"))
        profile = CVProfile.model_validate(raw)
        assert len(profile.deal_breakers) >= 1
        for entry in profile.deal_breakers:
            stripped = entry.strip()
            assert stripped != ""
            assert not stripped.startswith("No "), f"{path_str} entry should be noun-phrase: {entry!r}"
            assert not stripped.startswith("Requires "), f"{path_str} entry should be noun-phrase: {entry!r}"


def test_extract_cv_template_creates_blank_valid_profile(tmp_path: Path):
    out_profile = tmp_path / "profile.json"
    res = runner.invoke(app, ["extract-cv", "--template", "--output", str(out_profile)])
    assert res.exit_code == 0, res.output
    assert out_profile.exists()

    raw = json.loads(out_profile.read_text(encoding="utf-8"))
    profile = CVProfile.model_validate(raw)
    # Blank template, NOT a copy of examples/profile.example.json
    assert profile.skills == []
    assert profile.target_titles == []
    assert profile.summary == ""

    # Refuses overwrite without --force
    res2 = runner.invoke(app, ["extract-cv", "--template", "--output", str(out_profile)])
    assert res2.exit_code != 0


def test_cli_check_speed_records_to_db(tmp_path: Path):
    db_path = tmp_path / "speed.db"
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"""
llm:
  default:
    backend: ollama
    model: test-model:1.5b
paths:
  db_path: "{db_path}"
""",
        encoding="utf-8",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "test-model:1.5b"}]})
        body = json.loads(request.content.decode("utf-8"))
        if "prompt" not in body:
            return httpx.Response(200, json={"done": True})
        line1 = json.dumps({"response": json.dumps({"ok": True, "summary": "ok"}), "done": False})
        line2 = json.dumps(
            {
                "response": "",
                "done": True,
                "prompt_eval_count": 200,
                "prompt_eval_duration": 1_000_000_000,
                "eval_count": 50,
                "eval_duration": 1_000_000_000,
            }
        )
        return httpx.Response(200, content=(line1 + "\n" + line2 + "\n").encode("utf-8"))

    transport = httpx.MockTransport(handler)
    fake_lifecycle = ModelLifecycleManager(transport=transport)

    with patch("src.cli.ModelLifecycleManager", return_value=fake_lifecycle):
        with patch(
            "src.cli.get_llm_provider",
            side_effect=lambda cfg, db=None, **kw: get_llm_provider(
                cfg, db, transport=transport, **kw
            ),
        ):
            res = runner.invoke(app, ["check-speed", "--config", str(cfg_path)])

    assert res.exit_code == 0, res.output
    db = Database(db_path)
    speed = db.get_model_speed("test-model:1.5b")
    assert speed is not None
    assert speed["prompt_tok_s"] == pytest.approx(200.0)
    assert speed["gen_tok_s"] == pytest.approx(50.0)
