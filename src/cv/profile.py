"""CV profile extraction and persistence."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional
from src.config import AppConfig
from src.cv.extractor import extract_cv_text
from src.llm import get_llm_provider
from src.llm.base import BaseLLMProvider
from src.llm.openrouter_provider import warn_openrouter_privacy
from src.llm.skill_verifier import filter_verified_skills
from src.models import CVProfile

logger = logging.getLogger("jobmatcher.cv.profile")

PROFILE_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "target_titles": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Target job titles suitable for this candidate (e.g. Backend Engineer, Python Developer)",
        },
        "skills": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Technical skills, programming languages, and frameworks explicitly mentioned in the CV",
        },
        "years_experience": {
            "type": "number",
            "description": "Total estimated years of relevant professional experience",
        },
        "seniority": {
            "type": "string",
            "description": "Seniority level (e.g. Junior, Mid-Level, Senior, Staff, Lead)",
        },
        "locations": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Candidate location(s) or countries/cities listed",
        },
        "remote_preference": {
            "type": "string",
            "description": "Remote preference if indicated: remote, hybrid, onsite, or flexible",
        },
        "deal_breakers": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Things the candidate refuses, written as the thing to avoid rather than as a rule "
                "(e.g. 'unpaid overtime', 'relocation outside Europe', 'on-call rotation', "
                "not 'no unpaid overtime')."
            ),
        },
        "summary": {
            "type": "string",
            "description": "A concise 2-3 sentence professional summary",
        },
    },
    "required": ["target_titles", "skills", "summary"],
}


def build_profile_extraction_warmup_prompt() -> str:
    """Static instruction prefix for CV extraction warm-up (no CV text)."""
    return build_profile_extraction_prompt("").split("\n\n<cv_text>", 1)[0]


def build_profile_extraction_prompt(cv_text: str) -> str:
    return f"""Extract a structured candidate profile from the following CV text.

CRITICAL INSTRUCTIONS:
- Only include skills that are EXPLICITLY mentioned or demonstrated in the CV text.
- Do not invent, hallucinate, or assume unstated skills.
- Output strictly valid JSON conforming to the schema.

<cv_text>
{cv_text}
</cv_text>"""


def create_blank_profile_template(output_path: str | Path) -> CVProfile:
    """Write a blank profile.json template conforming to CVProfile schema."""
    blank = CVProfile()
    save_profile(blank, output_path)
    return blank


def extract_profile_from_cv(
    cv_file_path: str | Path,
    config: AppConfig,
    provider: Optional[BaseLLMProvider] = None,
    output_path: Optional[str | Path] = None,
) -> CVProfile:
    """
    Extract text from CV, query LLM for structured profile, verify skills against CV text,
    and save profile.json.
    """
    extract_cfg = config.llm.get_step_config("extract")

    # 1. Check OpenRouter privacy warning
    if extract_cfg.backend == "openrouter":
        warn_openrouter_privacy(step="extract")

    # 2. Extract CV text (raises error if scanned / < 200 chars)
    cv_text = extract_cv_text(cv_file_path)

    # 3. Instantiate provider if not passed
    llm = provider or get_llm_provider(config, step="extract")

    prompt = build_profile_extraction_prompt(cv_text)
    system = "You are an expert technical recruiter analyzing a CV into structured JSON."

    # 3b. Warm up local model with static instructions (no CV text)
    if getattr(llm, "supports_warmup", False) and not getattr(llm, "_warmed_up", False):
        llm.warmup_with_progress(
            build_profile_extraction_warmup_prompt(),
            system,
            PROFILE_JSON_SCHEMA,
        )

    # 4. Call LLM with schema and retry once on invalid output (never retries on timeout)
    raw_output = llm.call_json_with_retry(
        prompt=prompt,
        system=system,
        schema=PROFILE_JSON_SCHEMA,
    )

    profile = CVProfile.model_validate(raw_output)

    # 5. Drop any extracted skill that does not appear in the CV text (with alias handling)
    initial_skills_count = len(profile.skills)
    verified_skills = filter_verified_skills(profile.skills, cv_text)
    profile.skills = verified_skills
    logger.info(
        "Skill verification on CV: retained %d verified skills out of %d extracted",
        len(verified_skills),
        initial_skills_count,
    )

    # 6. Save profile.json for the user to edit
    save_dest = Path(output_path or config.paths.profile_path)
    save_profile(profile, save_dest)

    return profile


def save_profile(profile: CVProfile, path: str | Path) -> None:
    """Save profile to JSON file."""
    p = Path(path)
    if p.parent != Path("."):
        p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(profile.model_dump(), f, indent=2)
    logger.info("Saved user profile to %s", p)


def load_profile(path: str | Path) -> CVProfile:
    """Load user profile from JSON file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Profile JSON not found at: {p}")
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    return CVProfile.model_validate(data)
