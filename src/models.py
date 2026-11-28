"""Data models and schemas for Job Matcher."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class Job(BaseModel):
    """
    Common normalized job schema.

    id: Unique string identifier (e.g. greenhouse:12345, lever:uuid)
    title: Job posting title
    company: Company name or slug
    location: Human-readable location or None
    remote: Boolean indicating remote position, or None if unknown
    description: Plain-text clean job description
    url: Direct URL to the job posting
    posted_at: ISO 8601 timestamp string or None
    source: Originating ATS source (e.g., 'greenhouse', 'lever')
    date_unknown: True if posted_at was missing or could not be parsed
    embedding_score: Cosine similarity score from the embedding ranker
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
    date_unknown: bool = False
    embedding_score: Optional[float] = None


class UserProfile(BaseModel):
    """Structured user profile parsed from CV or manually edited."""
    target_roles: List[str] = Field(default_factory=list)
    skills: List[str] = Field(default_factory=list)
    summary: str = ""
    years_of_experience: Optional[int] = None
    preferences: Dict[str, Any] = Field(default_factory=dict)


class LLMScoreResult(BaseModel):
    """LLM evaluation output schema."""
    score: int = Field(ge=0, le=100)
    matched_skills: List[str] = Field(default_factory=list)
    missing_skills: List[str] = Field(default_factory=list)
    reason: str = ""
