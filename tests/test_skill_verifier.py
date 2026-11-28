"""Unit tests for skill verification, word boundaries, and alias handling."""

from src.llm.skill_verifier import (
    filter_verified_skills,
    verify_skill_in_text,
)


def test_verify_skill_basic():
    text = "We are seeking a Python developer with experience in Docker and PostgreSQL."

    assert verify_skill_in_text("Python", text) is True
    assert verify_skill_in_text("python", text) is True
    assert verify_skill_in_text("Docker", text) is True
    assert verify_skill_in_text("PostgreSQL", text) is True
    assert verify_skill_in_text("Ruby", text) is False


def test_verify_skill_word_boundary():
    text = "We build JavaScript applications and promote seniority across engineering."

    # "Java" should NOT match "JavaScript"
    assert verify_skill_in_text("Java", text) is False
    assert verify_skill_in_text("JavaScript", text) is True

    # "Senior" should NOT match "seniority"
    assert verify_skill_in_text("Senior", text) is False


def test_verify_skill_aliases():
    text = "Looking for a JS and TS specialist who knows k8s and postgres."

    # JavaScript alias 'js'
    assert verify_skill_in_text("JavaScript", text) is True
    # TypeScript alias 'ts'
    assert verify_skill_in_text("TypeScript", text) is True
    # Kubernetes alias 'k8s'
    assert verify_skill_in_text("Kubernetes", text) is True
    # PostgreSQL alias 'postgres'
    assert verify_skill_in_text("PostgreSQL", text) is True


def test_verify_skill_special_symbols():
    text = "Proficiency in C++, C#, and .NET core required."

    assert verify_skill_in_text("C++", text) is True
    assert verify_skill_in_text("c++", text) is True
    assert verify_skill_in_text("C#", text) is True
    assert verify_skill_in_text(".NET", text) is True
    assert verify_skill_in_text("PHP", text) is False


def test_filter_verified_skills():
    text = "Senior Python engineer with AWS, Docker, and FastAPI knowledge."
    skills = ["Python", "AWS", "Kubernetes", "FastAPI", "Rust"]

    verified = filter_verified_skills(skills, text)
    assert verified == ["Python", "AWS", "FastAPI"]
    assert "Kubernetes" not in verified
    assert "Rust" not in verified
