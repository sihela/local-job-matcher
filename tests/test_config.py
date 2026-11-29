"""Tests for configuration loading and validation."""

import logging
from pathlib import Path
import pytest
from src.config import (
    AppConfig,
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
    for name in ["config.yaml.example", "config.example.yaml"]:
        example_path = Path(name)
        assert example_path.exists(), f"{name} must exist"

        cfg = load_config(example_path)
        assert isinstance(cfg, AppConfig)
        assert cfg.llm.backend == "ollama"
        assert cfg.llm.ollama.model == "qwen2.5:3b"
        assert cfg.llm.ollama.num_ctx == 4096
        assert cfg.llm.ollama.num_predict == 1024
        assert cfg.filters.max_age_days == 14
        assert "gitlab" in cfg.ats.greenhouse.companies
        assert "netlify" in cfg.ats.lever.companies
