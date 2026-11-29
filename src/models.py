"""Data models and schemas for Job Matcher."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class LLMSubRatings(BaseModel):
    """Sub-ratings provided by the LLM evaluation."""
    skills_match: float = Field(default=0.0, ge=0.0, le=10.0)
    seniority_match: float = Field(default=0.0, ge=0.0, le=10.0)
    location_ok: bool = True


class ScoreResult(BaseModel):
    """Scoring result with sub-ratings and verified skills."""
    score: int = Field(ge=0, le=100)
    sub_ratings: LLMSubRatings = Field(default_factory=LLMSubRatings)
    matched_skills: List[str] = Field(default_factory=list)
    missing_skills: List[str] = Field(default_factory=list)
    reason: str = ""


# Alias for legacy references
LLMScoreResult = ScoreResult


class Job(BaseModel):
    """
    Common normalized job schema.

    id: Unique string identifier (e.g. greenhouse:slug:12345, lever:uuid)
    title: Job posting title
    company: Company name or slug
    location: Human-readable location or None
    remote: Boolean indicating remote position, or None if unknown
    description: Plain-text clean job description
    url: Direct URL to the job posting
    posted_at: ISO 8601 timestamp string or None
    source: Originating ATS source (e.g., 'greenhouse', 'lever')
    date_kind: Type of date used ('published' or 'updated') or None
    department: Department name(s) or None
    date_unknown: True if posted_at was missing or could not be parsed
    embedding_score: Cosine similarity score from the embedding ranker
    llm_score: Final 0-100 score computed from LLM evaluation
    score_result: Detailed evaluation result from LLM scorer
    """
    id: str
    title: str
    company: str
    location: Optional[str] = None
    remote: Optional[bool] = None
    description: str = ""
    url: str
    posted_at: Optional[str] = None
    source: str
    date_kind: Optional[str] = None
    department: Optional[str] = None
    date_unknown: bool = False
    embedding_score: Optional[float] = None
    llm_score: Optional[int] = None
    score_result: Optional[ScoreResult] = None


class CVProfile(BaseModel):
    """Structured user profile extracted from CV or manually edited."""
    model_config = {"populate_by_name": True}

    target_titles: List[str] = Field(default_factory=list, alias="target_roles")
    skills: List[str] = Field(default_factory=list)
    years_experience: Optional[float] = None
    seniority: Optional[str] = None
    locations: List[str] = Field(default_factory=list)
    remote_preference: Optional[str] = None
    deal_breakers: List[str] = Field(default_factory=list)
    summary: str = ""

    @property
    def target_roles(self) -> List[str]:
        """Alias for target_titles for pipeline compatibility."""
        return self.target_titles

    def get_hash(self) -> str:
        """Stable SHA-256 hash of the profile for caching."""
        data_str = json.dumps(self.model_dump(), sort_keys=True)
        return hashlib.sha256(data_str.encode("utf-8")).hexdigest()[:16]


# Backward compatibility alias
UserProfile = CVProfile
