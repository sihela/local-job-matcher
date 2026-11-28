"""Unit tests for CV text extraction and profile generation."""

from pathlib import Path
from unittest.mock import MagicMock
import pytest
from src.config import AppConfig
from src.cv.extractor import extract_cv_text
from src.cv.profile import extract_profile_from_cv, load_profile, save_profile
from src.llm.base import BaseLLMProvider
from src.models import CVProfile


def test_extract_cv_text_short_error(tmp_path: Path):
    short_file = tmp_path / "short_cv.txt"
    short_file.write_text("Too short cv content.", encoding="utf-8")

    with pytest.raises(ValueError, match="Scanned PDF, no text found"):
        extract_cv_text(short_file)


def test_extract_cv_text_valid_markdown(tmp_path: Path):
    md_file = tmp_path / "cv.md"
    content = (
        "# John Doe - Senior Backend Engineer\n\n"
        "Over 6 years of experience designing distributed systems and microservices in Python and Go.\n"
        "Proficient in Docker, Kubernetes, PostgreSQL, and AWS architecture.\n"
        "Education: B.S. in Computer Science from University of Technology.\n"
    )
    md_file.write_text(content, encoding="utf-8")

    extracted = extract_cv_text(md_file)
    assert "John Doe" in extracted
    assert len(extracted) >= 200


def test_extract_profile_from_cv_with_mock_llm(tmp_path: Path):
    cv_file = tmp_path / "resume.txt"
    cv_text = (
        "Alice Smith - Software Developer\n"
        "Experienced in Python, JavaScript, and Docker.\n"
        "Built web APIs using FastAPI and relational databases (PostgreSQL).\n"
        "Interested in Remote or Hybrid backend positions.\n"
        "Located in San Francisco, CA.\n"
    )
    cv_file.write_text(cv_text, encoding="utf-8")

    mock_llm = MagicMock(spec=BaseLLMProvider)
    # LLM returns Python, JS (as JavaScript), Docker, and hallucinated 'Ruby'
    mock_llm.call_json_with_retry.return_value = {
        "target_titles": ["Software Developer", "Backend Engineer"],
        "skills": ["Python", "JavaScript", "Docker", "Ruby"],
        "years_experience": 4,
        "seniority": "Mid-Level",
        "locations": ["San Francisco, CA"],
        "remote_preference": "remote",
        "deal_breakers": [],
        "summary": "Experienced software developer with Python stack.",
    }

    config = AppConfig()
    output_profile = tmp_path / "profile.json"

    profile = extract_profile_from_cv(
        cv_file_path=cv_file,
        config=config,
        provider=mock_llm,
        output_path=output_profile,
    )

    assert isinstance(profile, CVProfile)
    assert "Software Developer" in profile.target_titles
    # 'Ruby' must be dropped because it does not appear in cv_text!
    assert "Ruby" not in profile.skills
    assert "Python" in profile.skills
    assert "Docker" in profile.skills
    assert output_profile.exists()

    # Test load_profile
    loaded = load_profile(output_profile)
    assert loaded.skills == profile.skills
