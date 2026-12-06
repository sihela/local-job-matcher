"""Unit tests for the Typer CLI commands."""

from pathlib import Path
from unittest.mock import MagicMock, patch
import httpx
from typer.testing import CliRunner
from src.cli import app
from src.config import load_config

runner = CliRunner()


def test_cli_init_command(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_file = tmp_path / "config.yaml"

    # First init: creates file using `sources:` (when copying fallback or example)
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 0
    assert config_file.exists()
    content = config_file.read_text(encoding="utf-8")
    assert "sources:" in content
    assert "\nats:" not in content
    loaded = load_config(config_file)
    assert hasattr(loaded, "sources")

    # Second init without --force: must refuse to overwrite
    result_refuse = runner.invoke(app, ["init"])
    assert result_refuse.exit_code != 0
    assert "already exists" in result_refuse.output

    # Third init with --force: succeeds
    result_force = runner.invoke(app, ["init", "--force"])
    assert result_force.exit_code == 0


def test_cli_init_command_copies_example_with_sources(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    example = tmp_path / "config.example.yaml"
    example.write_text("sources:\n  greenhouse:\n    companies: [gitlab]\n", encoding="utf-8")

    result = runner.invoke(app, ["init"])
    assert result.exit_code == 0
    config_file = tmp_path / "config.yaml"
    assert "sources:" in config_file.read_text(encoding="utf-8")
    loaded = load_config(config_file)
    assert loaded.sources.greenhouse.companies == ["gitlab"]


def test_cli_list_sources():
    result = runner.invoke(app, ["list-sources"])
    assert result.exit_code == 0
    assert "Job Source Adapters" in result.output
    assert "Greenhouse" in result.output
    assert "Lever" in result.output
    assert "Job Board API" in result.output
    assert "Postings API" in result.output
    assert "ATS" not in result.output


def test_cli_list_models():
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "models": [
            {"name": "qwen2.5:3b", "size": 1900000000},
            {"name": "llama3:8b", "size": 4500000000},
        ]
    }

    with patch.object(httpx.Client, "get", return_value=mock_resp):
        result = runner.invoke(app, ["list-models"])
        assert result.exit_code == 0
        assert "qwen2.5:3b" in result.output
        assert "llama3:8b" in result.output
        assert "* Configured" in result.output


def test_cli_list_models_connection_failure():
    with patch.object(httpx.Client, "get", side_effect=httpx.ConnectError("Daemon offline")):
        result = runner.invoke(app, ["list-models"])
        assert result.exit_code != 0
        assert "Cannot connect to Ollama daemon" in result.output


def test_cli_extract_cv_show_text(tmp_path: Path):
    cv_file = tmp_path / "my_cv.txt"
    cv_content = "John Doe\nPython and Docker Engineer with 5 years experience.\n" + ("A" * 200)
    cv_file.write_text(cv_content, encoding="utf-8")

    result = runner.invoke(app, ["extract-cv", str(cv_file), "--show-text"])
    assert result.exit_code == 0
    assert "Extracted CV Text" in result.output
    assert "John Doe" in result.output


def test_cli_extract_cv_uses_configured_cv_path_fallback(tmp_path: Path):
    cv_file = tmp_path / "configured_cv.txt"
    cv_file.write_text(
        "Example Candidate\nBackend Engineer with Python and SQL.\n" + ("B" * 200),
        encoding="utf-8",
    )
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        f"""
paths:
  cv_path: "{cv_file}"
""",
        encoding="utf-8",
    )

    result = runner.invoke(app, ["extract-cv", "--config", str(cfg_file), "--show-text"])
    assert result.exit_code == 0
    assert "Example Candidate" in result.output

    # Missing configured cv_path fails cleanly with clear message
    cfg_missing = tmp_path / "missing_cv_config.yaml"
    cfg_missing.write_text(
        f"""
paths:
  cv_path: "{tmp_path / 'does_not_exist.pdf'}"
""",
        encoding="utf-8",
    )
    res_missing = runner.invoke(app, ["extract-cv", "--config", str(cfg_missing)])
    assert res_missing.exit_code != 0
    assert "paths.cv_path" in res_missing.output


def test_cli_extract_cv_no_overwrite(tmp_path: Path):
    cv_file = tmp_path / "my_cv.txt"
    cv_file.write_text("Alice Smith\n" + ("Skills and experience..." * 20), encoding="utf-8")

    existing_profile = tmp_path / "profile.json"
    existing_profile.write_text("{}", encoding="utf-8")

    # Should refuse without --force
    result = runner.invoke(
        app,
        ["extract-cv", str(cv_file), "--output", str(existing_profile)],
    )
    assert result.exit_code != 0
    assert "already exists" in result.output
