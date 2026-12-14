"""Tests for configuration loading and validation."""

import logging
from pathlib import Path
from pydantic import ValidationError
import pytest
from src.config import (
    AppConfig,
    LLMStepConfig,
    OllamaConfig,
    check_ollama_context_limit,
    load_config,
)


def test_ollama_context_limit_warning(caplog: pytest.LogCaptureFixture):
    num_ctx = 4096

    # Below 90% threshold: 3500 < 3686 -> No warning
    with caplog.at_level(logging.WARNING):
        near_limit = check_ollama_context_limit(3500, num_ctx)
        assert not near_limit
        assert "within 10%" not in caplog.text

    caplog.clear()

    # At or above 90% threshold: 3700 >= 3686 -> Logs warning
    with caplog.at_level(logging.WARNING):
        near_limit = check_ollama_context_limit(3700, num_ctx)
        assert near_limit
        assert "within 10%" in caplog.text


def test_load_config_example():
    example_path = Path("config.example.yaml")
    assert example_path.exists(), "config.example.yaml must exist"

    cfg = load_config(example_path)
    assert isinstance(cfg, AppConfig)
    assert cfg.llm.backend == "ollama"
    assert cfg.llm.ollama.model == "qwen2.5:3b"
    assert cfg.llm.ollama.num_ctx == 4096
    assert cfg.llm.ollama.num_predict == 1024
    assert cfg.llm.ollama.temperature == 0.0
    assert cfg.llm.default.temperature == 0.0
    assert cfg.llm.safety_limits.max_list_items == 12
    assert cfg.llm.safety_limits.max_text_chars == 400
    assert cfg.llm.get_step_config("extract").model == "qwen2.5:1.5b"
    assert cfg.llm.get_step_config("extract").temperature == 0.0
    assert cfg.llm.get_step_config("score").model == "qwen2.5:3b"
    assert cfg.llm.get_step_config("score").temperature == 0.0
    assert cfg.scoring.location_low_cap == 50
    assert cfg.scoring.deal_breaker_cap == 25
    assert cfg.scoring.zero_coverage_cap == 35
    assert cfg.scoring.weights.model == 0.7
    assert cfg.scoring.weights.coverage == 0.2
    assert cfg.scoring.weights.embedding == 0.1
    assert cfg.embeddings.device == "cpu"
    assert cfg.report.show_skills_min_score == 40
    assert cfg.benchmark.min_good_vs_bad_accuracy == 0.90
    assert cfg.benchmark.require_good_vs_maybe is False
    assert cfg.benchmark.min_good_vs_maybe_accuracy == 0.80
    assert cfg.filters.max_age_days == 14
    assert "gitlab" in cfg.sources.greenhouse.companies
    assert "netlify" in cfg.sources.lever.companies


def test_load_sources_config_and_data_companies_yaml(tmp_path: Path):
    companies_path = Path("data/companies.yaml")
    assert companies_path.exists(), "data/companies.yaml must exist"

    companies_cfg = load_config(companies_path)
    assert "gitlab" in companies_cfg.sources.greenhouse.companies
    assert "netlify" in companies_cfg.sources.lever.companies

    custom_cfg_path = tmp_path / "sources_config.yaml"
    custom_cfg_path.write_text(
        """
sources:
  greenhouse:
    companies:
      - example-gh
  lever:
    companies:
      - example-lever
""",
        encoding="utf-8",
    )
    custom_cfg = load_config(custom_cfg_path)
    assert custom_cfg.sources.greenhouse.companies == ["example-gh"]
    assert custom_cfg.sources.lever.companies == ["example-lever"]


def test_legacy_ats_key_fails_with_clear_migration_error(tmp_path: Path):
    old_cfg_path = tmp_path / "old_config.yaml"
    secret_slug = "private-company-slug-should-not-leak"
    old_cfg_path.write_text(
        f"""
ats:
  greenhouse:
    companies:
      - {secret_slug}
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError) as exc_info:
        load_config(old_cfg_path)

    msg = str(exc_info.value)
    assert f"The config key `ats` was renamed to `sources`. Please rename it in {old_cfg_path}." in msg
    assert secret_slug not in msg

    with pytest.raises(ValidationError) as val_exc:
        AppConfig.model_validate({"ats": {"greenhouse": {"companies": [secret_slug]}}})
    assert "The config key `ats` was renamed to `sources`." in str(val_exc.value)
    assert secret_slug not in str(val_exc.value)


def test_per_step_config_inheritance_and_overrides(tmp_path: Path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
llm:
  unload_after_run: false
  evidence_first: true
  default:
    backend: ollama
    model: default-model:3b
    host: http://localhost:11434
    timeout_seconds: 150
    max_total_seconds: 800
    num_ctx: 8192
    num_predict: 512
    max_job_chars: 5000
    temperature: 0.15
    thinking: false
    keep_alive: 15m
  steps:
    extract:
      model: small-extract:1.5b
      timeout_seconds: 90
    score:
      backend: openrouter
      model: custom/cloud-model
      max_job_chars: 7000
      temperature: 0.4
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.llm.unload_after_run is False
    assert cfg.llm.evidence_first is True

    ext = cfg.llm.get_step_config("extract")
    assert ext.backend == "ollama"
    assert ext.model == "small-extract:1.5b"
    assert ext.timeout_seconds == 90
    # Inherited from default
    assert ext.max_total_seconds == 800
    assert ext.num_ctx == 8192
    assert ext.num_predict == 512
    assert ext.max_job_chars == 5000
    assert ext.temperature == 0.15
    assert ext.thinking is False
    assert ext.keep_alive == "15m"

    scr = cfg.llm.get_step_config("score")
    assert scr.backend == "openrouter"
    assert scr.model == "custom/cloud-model"
    assert scr.max_job_chars == 7000
    assert scr.temperature == 0.4
    # Inherited from default
    assert scr.timeout_seconds == 150
    assert scr.max_total_seconds == 800


def test_temperature_defaults_and_range_validation():
    # Defaults must be 0.0
    assert OllamaConfig().temperature == 0.0
    assert LLMStepConfig().temperature == 0.0
    default_app = AppConfig()
    assert default_app.llm.default.temperature == 0.0
    assert default_app.llm.get_step_config("extract").temperature == 0.0
    assert default_app.llm.get_step_config("score").temperature == 0.0

    # Valid boundaries 0.0 and 2.0
    cfg_bounds = AppConfig.model_validate(
        {
            "llm": {
                "default": {"temperature": 0.0},
                "steps": {"score": {"temperature": 2.0}},
            }
        }
    )
    assert cfg_bounds.llm.get_step_config("extract").temperature == 0.0
    assert cfg_bounds.llm.get_step_config("score").temperature == 2.0

    # Out-of-range values fail with clear error messages
    for bad_val in (-0.1, 2.1, True):
        with pytest.raises(ValidationError, match="between 0.0 and 2.0"):
            AppConfig.model_validate({"llm": {"default": {"temperature": bad_val}}})
        with pytest.raises(ValidationError, match="between 0.0 and 2.0"):
            AppConfig.model_validate({"llm": {"steps": {"score": {"temperature": bad_val}}}})
        with pytest.raises(ValidationError, match="between 0.0 and 2.0"):
            AppConfig.model_validate({"llm": {"ollama": {"temperature": bad_val}}})


def test_flat_legacy_config_backward_compatibility(tmp_path: Path):
    cfg_file = tmp_path / "legacy.yaml"
    cfg_file.write_text(
        """
llm:
  backend: ollama
  ollama:
    host: http://127.0.0.1:11435
    model: legacy-model:3b
    num_ctx: 2048
    num_predict: 768
    temperature: 0.2
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.llm.backend == "ollama"
    assert cfg.llm.ollama.model == "legacy-model:3b"
    for step in ("extract", "score"):
        step_cfg = cfg.llm.get_step_config(step)
        assert step_cfg.backend == "ollama"
        assert step_cfg.model == "legacy-model:3b"
        assert step_cfg.host == "http://127.0.0.1:11435"
        assert step_cfg.num_ctx == 2048
        assert step_cfg.num_predict == 768
        assert step_cfg.temperature == 0.2


def test_flat_legacy_openrouter_config(tmp_path: Path):
    cfg_file = tmp_path / "legacy_or.yaml"
    cfg_file.write_text(
        """
llm:
  backend: openrouter
  openrouter:
    model: synthetic/model-name
    base_url: https://openrouter.example/api/v1
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    scr = cfg.llm.get_step_config("score")
    assert scr.backend == "openrouter"
    assert scr.model == "synthetic/model-name"
    assert scr.base_url == "https://openrouter.example/api/v1"


def test_scoring_weights_must_have_positive_sum():
    with pytest.raises(ValidationError, match="positive sum"):
        AppConfig.model_validate({"scoring": {"weights": {"model": 0.0, "coverage": 0.0, "embedding": 0.0}}})


def test_scoring_deal_breaker_checks_validation():
    default_cfg = AppConfig()
    assert default_cfg.scoring.deal_breaker_checks == ["verbatim", "negation", "profile_overlap"]

    subset_cfg = AppConfig.model_validate(
        {"scoring": {"deal_breaker_checks": ["Verbatim", " negation "]}}
    )
    assert subset_cfg.scoring.deal_breaker_checks == ["verbatim", "negation"]

    with pytest.raises(ValidationError) as exc_info:
        AppConfig.model_validate({"scoring": {"deal_breaker_checks": ["verbatim", "bogus_check"]}})
    msg = str(exc_info.value)
    assert "verbatim" in msg
    assert "negation" in msg
    assert "profile_overlap" in msg


def test_embeddings_device_validation_and_default():
    default_cfg = AppConfig()
    assert default_cfg.embeddings.device == "cpu"

    for valid in ("cpu", "auto", "cuda", " AUTO "):
        cfg = AppConfig.model_validate({"embeddings": {"device": valid}})
        assert cfg.embeddings.device == valid.strip().lower()

    with pytest.raises(ValidationError) as exc_info:
        AppConfig.model_validate({"embeddings": {"device": "tpu"}})
    msg = str(exc_info.value)
    assert "cpu" in msg
    assert "auto" in msg
    assert "cuda" in msg
