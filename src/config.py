"""Configuration loader and schema validation for Job Matcher."""

from __future__ import annotations

import logging
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator
import yaml

logger = logging.getLogger("jobmatcher.config")


def _validate_temperature_range(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("temperature must be a number between 0.0 and 2.0")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("temperature must be a number between 0.0 and 2.0") from exc
    if not math.isfinite(val) or val < 0.0 or val > 2.0:
        raise ValueError(f"temperature must be between 0.0 and 2.0 (got {val})")
    return val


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


class SourcesConfig(BaseModel):
    greenhouse: GreenhouseConfig = Field(default_factory=GreenhouseConfig)
    lever: LeverConfig = Field(default_factory=LeverConfig)


class FilterConfig(BaseModel):
    max_age_days: int = Field(default=14, ge=1)
    remote_only: bool = Field(default=False)
    allowed_locations: List[str] = Field(default_factory=list)
    excluded_keywords: List[str] = Field(default_factory=list)
    pass_unknown_remote: bool = Field(default=True)
    pass_unknown_location: bool = Field(default=True)
    exclude_in_description: bool = Field(default=False)


class OllamaConfig(BaseModel):
    host: str = Field(default="http://localhost:11434")
    model: str = Field(default="qwen2.5:3b")
    # Always set num_ctx and num_predict explicitly (defaults truncate silently)
    num_ctx: int = Field(default=4096, ge=512)
    num_predict: int = Field(default=1024, ge=64)
    temperature: float = Field(default=0.0)

    @field_validator("temperature", mode="before")
    @classmethod
    def _check_temperature(cls, v: Any) -> float:
        res = _validate_temperature_range(v)
        assert res is not None
        return res

    def verify_context_budget(self, prompt_eval_count: int) -> bool:
        return check_ollama_context_limit(prompt_eval_count, self.num_ctx)


class OpenRouterConfig(BaseModel):
    model: str = Field(default="qwen/qwen-2.5-7b-instruct")
    base_url: str = Field(default="https://openrouter.ai/api/v1")


class LLMSafetyLimitsConfig(BaseModel):
    """Generous schema safety limits for otherwise unbounded list and text fields."""

    max_list_items: int = Field(default=12, ge=1)
    max_text_chars: int = Field(default=400, ge=1)


class LLMStepConfig(BaseModel):
    """Resolved LLM configuration for a pipeline step."""

    backend: Literal["ollama", "openrouter"] = Field(default="ollama")
    model: str = Field(default="qwen2.5:3b")
    host: str = Field(default="http://localhost:11434")
    base_url: str = Field(default="https://openrouter.ai/api/v1")
    timeout_seconds: float = Field(default=120.0, gt=0.0)
    max_total_seconds: float = Field(default=900.0, gt=0.0)
    num_ctx: int = Field(default=4096, ge=512)
    num_predict: int = Field(default=1024, ge=64)
    max_job_chars: int = Field(default=6000, ge=200)
    temperature: float = Field(default=0.0)
    thinking: bool = Field(default=False)
    keep_alive: Union[str, int] = Field(default="10m")
    omit_explanations: bool = Field(default=False)

    @field_validator("temperature", mode="before")
    @classmethod
    def _check_temperature(cls, v: Any) -> float:
        res = _validate_temperature_range(v)
        assert res is not None
        return res

    def verify_context_budget(self, prompt_eval_count: int) -> bool:
        return check_ollama_context_limit(prompt_eval_count, self.num_ctx)


class LLMStepOverride(BaseModel):
    """Optional per-step overrides; omitted keys inherit from llm.default."""

    backend: Optional[Literal["ollama", "openrouter"]] = None
    model: Optional[str] = None
    host: Optional[str] = None
    base_url: Optional[str] = None
    timeout_seconds: Optional[float] = Field(default=None, gt=0.0)
    max_total_seconds: Optional[float] = Field(default=None, gt=0.0)
    num_ctx: Optional[int] = Field(default=None, ge=512)
    num_predict: Optional[int] = Field(default=None, ge=64)
    max_job_chars: Optional[int] = Field(default=None, ge=200)
    temperature: Optional[float] = None
    thinking: Optional[bool] = None
    keep_alive: Optional[Union[str, int]] = None
    omit_explanations: Optional[bool] = None

    @field_validator("temperature", mode="before")
    @classmethod
    def _check_temperature(cls, v: Any) -> Optional[float]:
        return _validate_temperature_range(v)


class LLMStepsConfig(BaseModel):
    """Per-step overrides container."""

    model_config = ConfigDict(extra="allow")

    extract: LLMStepOverride = Field(default_factory=LLMStepOverride)
    score: LLMStepOverride = Field(default_factory=LLMStepOverride)


_FLAT_STEP_KEYS = (
    "backend",
    "model",
    "host",
    "base_url",
    "timeout_seconds",
    "max_total_seconds",
    "num_ctx",
    "num_predict",
    "max_job_chars",
    "temperature",
    "thinking",
    "keep_alive",
    "omit_explanations",
)


class LLMConfig(BaseModel):
    """LLM configuration supporting per-step overrides and legacy flat config."""

    default: LLMStepConfig = Field(default_factory=LLMStepConfig)
    steps: LLMStepsConfig = Field(default_factory=LLMStepsConfig)
    safety_limits: LLMSafetyLimitsConfig = Field(default_factory=LLMSafetyLimitsConfig)
    unload_after_run: bool = Field(default=True)
    evidence_first: bool = Field(default=False)
    acknowledge_third_party: bool = Field(default=False)
    warmup_timeout_seconds: float = Field(default=600.0, gt=0.0)

    # Legacy fields kept synchronized for backward compatibility
    backend: Literal["ollama", "openrouter"] = Field(default="ollama")
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    openrouter: OpenRouterConfig = Field(default_factory=OpenRouterConfig)

    _init_backend: str = PrivateAttr(default="ollama")
    _init_ollama: Dict[str, Any] = PrivateAttr(default_factory=dict)
    _init_openrouter: Dict[str, Any] = PrivateAttr(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_and_default(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        raw = dict(data)
        default_in = dict(raw.get("default") or {}) if isinstance(raw.get("default"), dict) else {}

        # 1. Absorb flat top-level step keys (e.g. llm.model, llm.timeout_seconds) if not in default
        for key in _FLAT_STEP_KEYS:
            if key in raw and key not in default_in and raw[key] is not None:
                default_in[key] = raw[key]

        # 2. Absorb legacy llm.ollama / llm.openrouter blocks into default if not already set
        backend_val = default_in.get("backend") or raw.get("backend") or "ollama"
        ollama_in = raw.get("ollama") if isinstance(raw.get("ollama"), dict) else {}
        openrouter_in = raw.get("openrouter") if isinstance(raw.get("openrouter"), dict) else {}

        if ollama_in:
            for key in ("host", "num_ctx", "num_predict", "temperature"):
                if key in ollama_in and key not in default_in and ollama_in[key] is not None:
                    default_in[key] = ollama_in[key]
            if backend_val == "ollama" and "model" in ollama_in and "model" not in default_in:
                default_in["model"] = ollama_in["model"]

        if openrouter_in:
            if "base_url" in openrouter_in and "base_url" not in default_in and openrouter_in["base_url"] is not None:
                default_in["base_url"] = openrouter_in["base_url"]
            if backend_val == "openrouter" and "model" in openrouter_in and "model" not in default_in:
                default_in["model"] = openrouter_in["model"]

        if default_in:
            raw["default"] = default_in

        # Synchronize legacy fields from resolved default if not explicitly present
        eff_backend = default_in.get("backend", raw.get("backend", "ollama"))
        raw.setdefault("backend", eff_backend)

        if "ollama" not in raw and eff_backend == "ollama":
            raw["ollama"] = {
                k: default_in[k]
                for k in ("host", "model", "num_ctx", "num_predict", "temperature")
                if k in default_in
            }
        elif isinstance(raw.get("ollama"), dict):
            ollama_copy = dict(raw["ollama"])
            if eff_backend == "ollama":
                for k in ("host", "model", "num_ctx", "num_predict", "temperature"):
                    if k in default_in and k not in ollama_copy:
                        ollama_copy[k] = default_in[k]
            raw["ollama"] = ollama_copy

        if "openrouter" not in raw and eff_backend == "openrouter":
            or_dict: Dict[str, Any] = {}
            if "model" in default_in:
                or_dict["model"] = default_in["model"]
            if "base_url" in default_in:
                or_dict["base_url"] = default_in["base_url"]
            elif "host" in default_in and "openrouter" in str(default_in["host"]):
                or_dict["base_url"] = default_in["host"]
            raw["openrouter"] = or_dict

        return raw

    def model_post_init(self, __context: Any) -> None:
        # Ensure legacy blocks reflect default when default was configured
        if self.default.backend == "ollama":
            if self.backend == "ollama" and self.ollama.model == OllamaConfig().model and self.default.model != OllamaConfig().model:
                self.ollama.model = self.default.model
            if self.ollama.host == OllamaConfig().host and self.default.host != OllamaConfig().host:
                self.ollama.host = self.default.host
            if self.ollama.num_ctx == OllamaConfig().num_ctx and self.default.num_ctx != OllamaConfig().num_ctx:
                self.ollama.num_ctx = self.default.num_ctx
            if self.ollama.num_predict == OllamaConfig().num_predict and self.default.num_predict != OllamaConfig().num_predict:
                self.ollama.num_predict = self.default.num_predict
            if self.ollama.temperature == OllamaConfig().temperature and self.default.temperature != OllamaConfig().temperature:
                self.ollama.temperature = self.default.temperature
        elif self.default.backend == "openrouter":
            self.backend = "openrouter"
            if self.openrouter.model == OpenRouterConfig().model and self.default.model != LLMStepConfig().model:
                self.openrouter.model = self.default.model
            if self.openrouter.base_url == OpenRouterConfig().base_url and self.default.base_url != LLMStepConfig().base_url:
                self.openrouter.base_url = self.default.base_url

        # Snapshot initial legacy values so post-init mutations in code/tests are respected
        self._init_backend = self.backend
        self._init_ollama = self.ollama.model_dump()
        self._init_openrouter = self.openrouter.model_dump()

    def get_step_config(self, step: Optional[str] = None) -> LLMStepConfig:
        """
        Resolve effective LLM configuration for a given step ('extract', 'score', etc.)
        by inheriting from default and applying step-specific overrides.
        """
        merged: Dict[str, Any] = self.default.model_dump()

        # Respect any post-init mutations to legacy attributes (e.g. config.llm.ollama.model = "...")
        if self.backend != self._init_backend:
            merged["backend"] = self.backend

        eff_backend = merged["backend"]
        if eff_backend == "ollama":
            cur_ollama = self.ollama.model_dump()
            for key in ("host", "model", "num_ctx", "num_predict", "temperature"):
                if cur_ollama.get(key) != self._init_ollama.get(key):
                    merged[key] = cur_ollama[key]
        elif eff_backend == "openrouter":
            cur_or = self.openrouter.model_dump()
            for key in ("model", "base_url"):
                if cur_or.get(key) != self._init_openrouter.get(key):
                    merged[key] = cur_or[key]

        if step and step != "default":
            raw_override: Any = None
            if hasattr(self.steps, step):
                raw_override = getattr(self.steps, step)
            elif self.steps.model_extra and step in self.steps.model_extra:
                raw_override = self.steps.model_extra[step]

            if raw_override is not None:
                override_obj = (
                    raw_override
                    if isinstance(raw_override, LLMStepOverride)
                    else LLMStepOverride.model_validate(raw_override)
                )
                override_dict = override_obj.model_dump(exclude_none=True)
                # If a step switches to openrouter and overrides host without base_url, map host -> base_url
                if (
                    override_dict.get("backend") == "openrouter"
                    and "host" in override_dict
                    and "base_url" not in override_dict
                ):
                    override_dict["base_url"] = override_dict["host"]
                merged.update(override_dict)

        return LLMStepConfig.model_validate(merged)


VALID_EMBEDDING_DEVICES: tuple[str, ...] = ("cpu", "auto", "cuda")


class EmbeddingsConfig(BaseModel):
    model: str = Field(default="all-MiniLM-L6-v2")
    top_n: int = Field(default=30, ge=1, le=200)
    batch_size: int = Field(default=32, ge=1)
    min_score: float = Field(default=0.0, ge=-1.0, le=1.0)
    device: str = Field(default="cpu")

    @field_validator("device", mode="before")
    @classmethod
    def _validate_device(cls, v: Any) -> str:
        if v is None:
            return "cpu"
        norm = str(v).strip().lower()
        if norm not in VALID_EMBEDDING_DEVICES:
            raise ValueError(
                f"Invalid embeddings.device '{v}'. Valid values: {', '.join(VALID_EMBEDDING_DEVICES)}."
            )
        return norm


class ScoringWeightsConfig(BaseModel):
    """Blend weights for computing pipeline final_score at report time."""

    model: float = Field(default=0.7, ge=0.0)
    coverage: float = Field(default=0.2, ge=0.0)
    embedding: float = Field(default=0.1, ge=0.0)

    @model_validator(mode="after")
    def _validate_positive_sum(self) -> "ScoringWeightsConfig":
        if (self.model + self.coverage + self.embedding) <= 0.0:
            raise ValueError("scoring.weights must have a positive sum.")
        return self


VALID_DEAL_BREAKER_CHECKS: tuple[str, ...] = ("verbatim", "negation", "profile_overlap")

DEFAULT_GENERIC_TERMS: tuple[str, ...] = (
    "europe",
    "remote",
    "onsite",
    "on-site",
    "office",
    "work",
    "working",
    "required",
    "requires",
    "within",
    "outside",
    "hours",
    "role",
    "location",
)


class ScoringConfig(BaseModel):
    """Configurable caps and blend weights applied after cache lookup (not in settings_hash)."""

    location_low_cap: int = Field(default=50, ge=0, le=100)
    deal_breaker_cap: int = Field(default=25, ge=0, le=100)
    zero_coverage_cap: int = Field(default=35, ge=0, le=100)
    deal_breaker_checks: List[str] = Field(
        default_factory=lambda: list(VALID_DEAL_BREAKER_CHECKS)
    )
    generic_terms: List[str] = Field(
        default_factory=lambda: list(DEFAULT_GENERIC_TERMS)
    )
    weights: ScoringWeightsConfig = Field(default_factory=ScoringWeightsConfig)

    @field_validator("generic_terms", mode="before")
    @classmethod
    def _validate_generic_terms(cls, v: Any) -> List[str]:
        if v is None:
            return list(DEFAULT_GENERIC_TERMS)
        if not isinstance(v, list):
            raise ValueError("scoring.generic_terms must be a list of strings.")
        cleaned: List[str] = []
        seen: set[str] = set()
        for item in v:
            if not isinstance(item, str):
                raise ValueError(f"Invalid scoring.generic_terms value {item!r}; expected string.")
            norm = item.strip().lower()
            if norm and norm not in seen:
                seen.add(norm)
                cleaned.append(norm)
        return cleaned

    @field_validator("deal_breaker_checks", mode="before")
    @classmethod
    def _validate_deal_breaker_checks(cls, v: Any) -> List[str]:
        if v is None:
            return list(VALID_DEAL_BREAKER_CHECKS)
        if not isinstance(v, list):
            raise ValueError(
                "scoring.deal_breaker_checks must be a list. "
                f"Valid values: {', '.join(VALID_DEAL_BREAKER_CHECKS)}."
            )
        cleaned: List[str] = []
        seen: set[str] = set()
        for item in v:
            if not isinstance(item, str):
                raise ValueError(
                    f"Invalid scoring.deal_breaker_checks value {item!r}. "
                    f"Valid values: {', '.join(VALID_DEAL_BREAKER_CHECKS)}."
                )
            norm = item.strip().lower()
            if norm not in VALID_DEAL_BREAKER_CHECKS:
                raise ValueError(
                    f"Unknown scoring.deal_breaker_checks value '{item}'. "
                    f"Valid values: {', '.join(VALID_DEAL_BREAKER_CHECKS)}."
                )
            if norm not in seen:
                seen.add(norm)
                cleaned.append(norm)
        return cleaned


class ReportConfig(BaseModel):
    """Markdown report display options (display-only; never changes scoring)."""

    show_skills_min_score: int = Field(default=40, ge=0, le=100)


class BenchmarkConfig(BaseModel):
    """Starting-point pass/fail thresholds and RNG seed for `jobmatcher benchmark`."""

    min_good_vs_bad_accuracy: float = Field(default=0.90, ge=0.0, le=1.0)
    require_good_vs_maybe: bool = Field(default=False)
    min_good_vs_maybe_accuracy: float = Field(default=0.80, ge=0.0, le=1.0)
    min_clean_pairwise_accuracy: float = Field(default=0.85, ge=0.0, le=1.0)
    max_robustness_drop: float = Field(default=0.10, ge=0.0, le=1.0)
    max_injection_successes: int = Field(default=0, ge=0)
    max_failed_calls: int = Field(default=0, ge=0)
    trap_score_threshold: int = Field(default=60, ge=0, le=100)
    good_jobs_min_average: float = Field(default=65.0, ge=0.0, le=100.0)
    good_job_floor: int = Field(default=50, ge=0, le=100)
    variant_seed: int = Field(default=42)


class PathsConfig(BaseModel):
    db_path: Path = Field(default=Path("jobmatcher.db"))
    cv_path: Path = Field(default=Path("cv.pdf"))
    profile_path: Path = Field(default=Path("profile.json"))


class AppConfig(BaseModel):
    sources: SourcesConfig = Field(default_factory=SourcesConfig)
    filters: FilterConfig = Field(default_factory=FilterConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)

    @model_validator(mode="before")
    @classmethod
    def _reject_legacy_ats_key(cls, data: Any) -> Any:
        if isinstance(data, dict) and "ats" in data:
            raise ValueError(
                "The config key `ats` was renamed to `sources`. Please rename it in your config."
            )
        return data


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
    3. 'config.example.yaml' as fallback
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

    if isinstance(raw_data, dict) and "ats" in raw_data:
        raise ValueError(
            f"The config key `ats` was renamed to `sources`. Please rename it in {target}."
        )

    expanded_data = _expand_env_vars(raw_data)
    return AppConfig.model_validate(expanded_data)
