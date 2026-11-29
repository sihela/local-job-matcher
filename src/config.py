"""Configuration loader and schema validation for Job Matcher."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, List, Literal, Optional
from pydantic import BaseModel, Field
import yaml

logger = logging.getLogger("jobmatcher.config")


def check_ollama_context_limit(
    prompt_eval_count: int,
    num_ctx: int,
    custom_logger: Optional[logging.Logger] = None,
) -> bool:
    """
    Log a warning if prompt_eval_count is within 10% of num_ctx.

    Ollama truncates silently when context is exceeded.
    """
    log = custom_logger or logger
    threshold = int(num_ctx * 0.9)
    if prompt_eval_count >= threshold:
        log.warning(
            "Prompt evaluation count (%d tokens) is within 10%% of Ollama num_ctx (%d tokens). "
            "Consider increasing num_ctx in config.yaml to avoid truncation.",
            prompt_eval_count,
            num_ctx,
        )
        return True
    return False


class GreenhouseConfig(BaseModel):
    companies: List[str] = Field(default_factory=list)


class LeverConfig(BaseModel):
    companies: List[str] = Field(default_factory=list)


class ATSConfig(BaseModel):
    greenhouse: GreenhouseConfig = Field(default_factory=GreenhouseConfig)
    lever: LeverConfig = Field(default_factory=LeverConfig)


class FilterConfig(BaseModel):
    max_age_days: int = Field(default=14, ge=1)
    remote_only: bool = Field(default=False)
    allowed_locations: List[str] = Field(default_factory=list)
    excluded_keywords: List[str] = Field(default_factory=list)
    target_roles: List[str] = Field(default_factory=list)
    pass_unknown_remote: bool = Field(default=True)
    pass_unknown_location: bool = Field(default=True)
    exclude_in_description: bool = Field(default=False)


class OllamaConfig(BaseModel):
    host: str = Field(default="http://localhost:11434")
    model: str = Field(default="qwen2.5:3b")
    # Always set num_ctx and num_predict explicitly (defaults truncate silently)
    num_ctx: int = Field(default=4096, ge=512)
    num_predict: int = Field(default=1024, ge=64)
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)

    def verify_context_budget(self, prompt_eval_count: int) -> bool:
        return check_ollama_context_limit(prompt_eval_count, self.num_ctx)


class OpenRouterConfig(BaseModel):
    api_key: str = Field(default="")
    model: str = Field(default="qwen/qwen-2.5-7b-instruct")
    base_url: str = Field(default="https://openrouter.ai/api/v1")


class LLMConfig(BaseModel):
    backend: Literal["ollama", "openrouter"] = Field(default="ollama")
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    openrouter: OpenRouterConfig = Field(default_factory=OpenRouterConfig)


class EmbeddingsConfig(BaseModel):
    model: str = Field(default="all-MiniLM-L6-v2")
    top_n: int = Field(default=30, ge=1, le=200)
    batch_size: int = Field(default=32, ge=1)
    min_score: float = Field(default=0.0, ge=-1.0, le=1.0)


class PathsConfig(BaseModel):
    db_path: Path = Field(default=Path("jobmatcher.db"))
    cv_path: Path = Field(default=Path("cv.pdf"))
    profile_path: Path = Field(default=Path("profile.json"))
    report_path: Path = Field(default=Path("job_matches.md"))


class AppConfig(BaseModel):
    ats: ATSConfig = Field(default_factory=ATSConfig)
    filters: FilterConfig = Field(default_factory=FilterConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)


def _expand_env_vars(data: Any) -> Any:
    """Recursively expand environment variables like ${VAR} or $VAR in strings."""
    if isinstance(data, str):
        pattern = re.compile(r"\$(?:(\w+)|\{([^}]+)\})")

        def replace_match(match: re.Match) -> str:
            var_name = match.group(1) or match.group(2)
            return os.environ.get(var_name, "")

        return pattern.sub(replace_match, data)
    elif isinstance(data, dict):
        return {k: _expand_env_vars(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [_expand_env_vars(item) for item in data]
    return data


def load_config(config_path: Optional[str | Path] = None) -> AppConfig:
    """
    Load configuration from YAML file.

    Checks:
    1. Specified config_path (if given)
    2. 'config.yaml' in current directory
    3. 'config.example.yaml' or 'config.yaml.example' as fallback
    If none exist, returns default AppConfig.
    """
    target: Optional[Path] = None

    if config_path:
        target = Path(config_path)
        if not target.exists():
            raise FileNotFoundError(f"Configuration file not found: {target}")
    else:
        for candidate in [
            Path("config.yaml"),
            Path("config.example.yaml"),
            Path("config.yaml.example"),
        ]:
            if candidate.exists():
                target = candidate
                break

    if target is None:
        logger.info("No config file found; using defaults.")
        return AppConfig()

    logger.info("Loading configuration from %s", target)
    with open(target, "r", encoding="utf-8") as f:
        raw_data = yaml.safe_load(f) or {}

    expanded_data = _expand_env_vars(raw_data)
    return AppConfig.model_validate(expanded_data)
