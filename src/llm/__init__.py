"""LLM backends, scoring engine, lifecycle management, and skill verification."""

import time
from typing import Callable, Optional
import httpx
from src.config import AppConfig, LLMStepConfig
from src.db import Database
from src.llm.base import (
    BaseLLMProvider,
    LLMCallMetrics,
    LLMResponseError,
    LLMTimeoutError,
    ScoreResult,
    classify_failure_reason,
    compute_job_text_hash,
    compute_settings_hash,
    strip_think_blocks,
)
from src.llm.lifecycle import ModelLifecycleManager, check_ollama_models_available
from src.llm.ollama_provider import OllamaProvider
from src.llm.openrouter_provider import (
    OpenRouterConfirmationError,
    OpenRouterProvider,
    confirm_openrouter_usage,
    scan_profile_for_pii,
)
from src.llm.progress import LLMProgressTracker
from src.llm.scorer import score_jobs
from src.llm.skill_verifier import (
    SKILL_ALIASES,
    filter_verified_skills,
    verify_skill_in_text,
)


def get_llm_provider(
    config: AppConfig,
    db: Optional[Database] = None,
    *,
    step: Optional[str] = None,
    step_config: Optional[LLMStepConfig] = None,
    lifecycle: Optional[ModelLifecycleManager] = None,
    transport: Optional[httpx.BaseTransport] = None,
    clock: Callable[[], float] = time.monotonic,
) -> BaseLLMProvider:
    """Instantiate configured LLM provider (Ollama or OpenRouter) for a given step."""
    resolved_step = step or "score"
    cfg = step_config or config.llm.get_step_config(step)
    backend = cfg.backend.lower().strip()
    if backend == "openrouter":
        return OpenRouterProvider(
            config,
            db,
            step=resolved_step,
            step_config=cfg,
            transport=transport,
            clock=clock,
        )
    return OllamaProvider(
        config,
        db,
        step=resolved_step,
        step_config=cfg,
        lifecycle=lifecycle,
        transport=transport,
        clock=clock,
    )


__all__ = [
    "BaseLLMProvider",
    "LLMCallMetrics",
    "LLMResponseError",
    "LLMTimeoutError",
    "LLMProgressTracker",
    "ModelLifecycleManager",
    "OpenRouterConfirmationError",
    "ScoreResult",
    "OllamaProvider",
    "OpenRouterProvider",
    "check_ollama_models_available",
    "classify_failure_reason",
    "compute_job_text_hash",
    "compute_settings_hash",
    "confirm_openrouter_usage",
    "get_llm_provider",
    "scan_profile_for_pii",
    "score_jobs",
    "strip_think_blocks",
    "SKILL_ALIASES",
    "verify_skill_in_text",
    "filter_verified_skills",
]
