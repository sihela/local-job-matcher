"""LLM backends, scoring engine, and skill verification."""

from typing import Optional
from src.config import AppConfig
from src.db import Database
from src.llm.base import BaseLLMProvider, ScoreResult
from src.llm.ollama_provider import OllamaProvider
from src.llm.openrouter_provider import OpenRouterProvider
from src.llm.scorer import score_jobs
from src.llm.skill_verifier import (
    SKILL_ALIASES,
    filter_verified_skills,
    verify_skill_in_text,
)


def get_llm_provider(config: AppConfig, db: Optional[Database] = None) -> BaseLLMProvider:
    """Instantiate configured LLM provider (Ollama or OpenRouter)."""
    backend = config.llm.backend.lower().strip()
    if backend == "openrouter":
        return OpenRouterProvider(config, db)
    return OllamaProvider(config, db)


__all__ = [
    "BaseLLMProvider",
    "ScoreResult",
    "OllamaProvider",
    "OpenRouterProvider",
    "get_llm_provider",
    "score_jobs",
    "SKILL_ALIASES",
    "verify_skill_in_text",
    "filter_verified_skills",
]
