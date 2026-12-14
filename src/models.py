"""Data models and schemas for Job Matcher."""

from __future__ import annotations

import hashlib
import json
from typing import List, Literal, Optional, Union
from pydantic import BaseModel, Field, field_validator


RatingLevel = Literal["low", "medium", "high"]


class LLMSubRatings(BaseModel):
    """Sub-ratings provided by the LLM evaluation."""

    skills_match: Union[RatingLevel, float] = Field(default="low")
    seniority_match: Union[RatingLevel, float] = Field(default="low")
    location_ok: Union[RatingLevel, bool] = Field(default="medium")

    @field_validator("skills_match", "seniority_match", mode="before")
    @classmethod
    def _validate_match_rating(cls, v: object) -> Union[RatingLevel, float]:
        if isinstance(v, str):
            norm = v.strip().lower()
            if norm in ("low", "medium", "high"):
                return norm  # type: ignore[return-value]
            raise ValueError(f"Invalid rating level '{v}'; expected low, medium, or high")
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            val = float(v)
            if 0.0 <= val <= 10.0:
                return val
            raise ValueError(f"Numeric rating {val} out of range [0.0, 10.0]")
        raise ValueError(f"Unsupported rating type: {type(v)}")

    @field_validator("location_ok", mode="before")
    @classmethod
    def _validate_location_rating(cls, v: object) -> Union[RatingLevel, bool]:
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            norm = v.strip().lower()
            if norm in ("low", "medium", "high"):
                return norm  # type: ignore[return-value]
            if norm in ("true", "yes"):
                return True
            if norm in ("false", "no"):
                return False
            raise ValueError(f"Invalid location_ok rating '{v}'; expected low, medium, or high")
        raise ValueError(f"Unsupported location_ok type: {type(v)}")


class ScoreResult(BaseModel):
    """Scoring result with sub-ratings, verified skills, flags, and computed scores."""

    score: int = Field(default=0, ge=0, le=100)
    model_score: Optional[int] = Field(default=None, ge=0, le=100)
    final_score: Optional[int] = Field(default=None, ge=0, le=100)
    profile_skill_coverage: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    embedding_similarity_norm: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    sub_ratings: LLMSubRatings = Field(default_factory=LLMSubRatings)
    matched_skills: List[str] = Field(default_factory=list)
    missing_skills: List[str] = Field(default_factory=list)
    evidence: str = ""
    reason: str = ""
    dropped_skills_count: int = 0
    deal_breaker_found: bool = False
    deal_breaker_verified: bool = False
    unverified_deal_breaker: bool = False
    deal_breaker_quote: str = ""
    deal_breaker_failed_checks: List[str] = Field(default_factory=list)
    deal_breaker_matched_entry: Optional[str] = None
    safety_limit_hit: bool = False
    safety_limit_fields: List[str] = Field(default_factory=list)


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
    source: Originating job source (e.g., 'greenhouse', 'lever')
    date_kind: Type of date used ('published' or 'updated') or None
    department: Department name(s) or None
    date_unknown: True if posted_at was missing or could not be parsed
    embedding_score: Cosine similarity score from the embedding ranker
    llm_score: Final 0-100 score computed from evaluation and pipeline signals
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
    deal_breakers: List[str] = Field(
        default_factory=list,
        description=(
            "Things the candidate refuses, written as the thing to avoid rather than as a rule "
            "(e.g. 'unpaid overtime', 'relocation outside Europe', 'on-call rotation', "
            "not 'no unpaid overtime')."
        ),
    )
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
