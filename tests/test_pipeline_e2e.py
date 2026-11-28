"""End-to-end integration test for the full Job Matcher pipeline."""

from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest
from typer.testing import CliRunner
import yaml

from src.cli import app
from src.llm.base import BaseLLMProvider

runner = CliRunner()


class FakeFastRanker:
    """Mock ranker to keep tests fast and completely offline."""

    def __init__(self, config, db=None, **kwargs):
        self.config = config

    def rank(self, jobs, profile):
        for idx, job in enumerate(jobs):
            job.embedding_score = round(0.9 - (idx * 0.1), 4)
        return jobs


def test_full_pipeline_e2e(tmp_path: Path):
    sample_dir = Path(__file__).parent / "sample_data"
    gh_sample = sample_dir / "greenhouse_sample.json"
    lever_sample = sample_dir / "lever_sample.json"

    # 1. Create candidate profile.json
    profile_path = tmp_path / "profile.json"
    profile_data = {
        "target_titles": ["Senior Backend Engineer", "Full Stack Software Engineer"],
        "skills": ["Python", "FastAPI", "Docker", "REST APIs"],
        "years_experience": 5,
        "seniority": "Senior",
        "locations": ["Remote", "San Francisco, CA"],
        "remote_preference": "remote",
        "deal_breakers": [],
        "summary": "Experienced engineer specializing in distributed backend systems and Python.",
    }
    profile_path.write_text(json.dumps(profile_data, indent=2), encoding="utf-8")

    # 2. Create test config.yaml
    db_path = tmp_path / "pipeline.db"
    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    config_dict = {
        "ats": {
            "greenhouse": {"companies": ["gitlab"]},
            "lever": {"companies": ["postman"]},
        },
        "filters": {
            "max_age_days": 14,
            "remote_only": False,
            "allowed_locations": [],
            "excluded_keywords": ["Intern"],
        },
        "llm": {
            "backend": "ollama",
            "ollama": {
                "host": "http://localhost:11434",
                "model": "qwen2.5:3b",
                "num_ctx": 4096,
                "num_predict": 1024,
            },
        },
        "embeddings": {
            "model": "all-MiniLM-L6-v2",
            "top_n": 10,
        },
        "paths": {
            "db_path": str(db_path),
            "profile_path": str(profile_path),
            "report_path": str(out_dir / "latest.md"),
        },
    }
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.dump(config_dict), encoding="utf-8")

    # 3. Setup mocks with recent timestamps so both pass age filter
    now_utc = datetime.now(timezone.utc)
    gh_raw_jobs = json.loads(gh_sample.read_text(encoding="utf-8"))["jobs"]
    for j in gh_raw_jobs:
        j["_company"] = "gitlab"
        j["updated_at"] = now_utc.isoformat()

    lever_raw_jobs = json.loads(lever_sample.read_text(encoding="utf-8"))
    for j in lever_raw_jobs:
        j["_company"] = "postman"
        j["createdAt"] = int(now_utc.timestamp() * 1000)

    # Mock LLM provider scoring responses
    mock_provider = MagicMock(spec=BaseLLMProvider)
    mock_provider.model_name = "qwen2.5:3b"
    mock_provider.check_model_available.return_value = True

    # Deterministic scoring return
    def fake_score(prof, job):
        from src.models import LLMSubRatings, ScoreResult

        if "gitlab" in job.company.lower() or "greenhouse" in job.source:
            return ScoreResult(
                score=92,
                sub_ratings=LLMSubRatings(skills_match=9.5, seniority_match=9.0, location_ok=True),
                matched_skills=["Python", "FastAPI"],
                missing_skills=[],
                reason="Excellent fit for Senior Python position.",
            )
        else:
            return ScoreResult(
                score=85,
                sub_ratings=LLMSubRatings(skills_match=8.5, seniority_match=8.5, location_ok=True),
                matched_skills=["REST APIs"],
                missing_skills=["Docker"],
                reason="Strong fit for core software role.",
            )

    mock_provider.score.side_effect = fake_score

    # Run CLI 'run' command with patched adapters, ranker, and LLM
    with patch("src.adapters.greenhouse.GreenhouseAdapter.fetch", return_value=gh_raw_jobs):
        with patch("src.adapters.lever.LeverAdapter.fetch", return_value=lever_raw_jobs):
            with patch("src.cli.EmbeddingRanker", FakeFastRanker):
                with patch("src.cli.get_llm_provider", return_value=mock_provider):
                    with patch("src.cli.generate_markdown_report") as mock_report:
                        from src.report.generator import generate_markdown_report as real_gen

                        def report_wrapper(jobs, profile, model_name, funnel, **kwargs):
                            return real_gen(
                                jobs=jobs,
                                profile=profile,
                                model_name=model_name,
                                funnel=funnel,
                                output_dir=out_dir,
                            )

                        mock_report.side_effect = report_wrapper

                        result = runner.invoke(app, ["run", "--config", str(config_file), "--verbose"])

    # 4. Assertions on CLI Execution
    assert result.exit_code == 0, f"CLI run failed with output:\n{result.output}"
    assert "Step 1/5: Fetching jobs" in result.output
    assert "Step 2/5: Applying hard filters" in result.output
    assert "Step 3/5: Semantic ranking" in result.output
    assert "Step 4/5: Scoring candidates" in result.output
    assert "Step 5/5: Generating Markdown report" in result.output
    assert "Pipeline Funnel Summary" in result.output

    # 5. Assertions on Report File
    reports = list(out_dir.glob("jobs-*.md"))
    assert len(reports) == 1, "Expected exactly 1 generated markdown report"

    report_content = reports[0].read_text(encoding="utf-8")
    assert "Job Matcher Report" in report_content
    assert "**Total Fetched**: 2" in report_content
    assert "**Passed Hard Filters**: 2" in report_content
    assert "**Successfully Scored**: 2" in report_content
    assert "Score: 92/100" in report_content
    assert "Score: 85/100" in report_content
    assert "Senior Backend Engineer - Python" in report_content
    assert "Full Stack Software Engineer" in report_content
    assert "Excellent fit for Senior Python position." in report_content
