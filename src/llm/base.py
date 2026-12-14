"""Abstract base provider and scoring logic for LLM backends."""

from __future__ import annotations

import abc
from dataclasses import dataclass
import hashlib
import json
import logging
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence
import httpx
from pydantic import ValidationError
from src.adapters.base import clean_html
from src.config import AppConfig, LLMSafetyLimitsConfig, LLMStepConfig, ScoringConfig
from src.db import Database
from src.llm.progress import LLMProgressTracker
from src.llm.prompts import scoring_v2
from src.llm.prompts.scoring_v2 import (
    SCORING_PROMPT_TEMPLATE,
    SYSTEM_INSTRUCTION,
    build_scoring_schema,
    compute_prompt_version,
    format_few_shot_examples,
)
from src.llm.skill_verifier import (
    DealBreakerVerificationResult,
    compute_profile_skill_coverage,
    filter_matched_skills,
    filter_verified_skills,
    strip_injection_spans,
    verify_deal_breaker_quote,
    verify_quote_in_text,
)
from src.models import CVProfile, Job, LLMSubRatings, ScoreResult

logger = logging.getLogger("jobmatcher.llm")

MAX_JOB_CHARS = 6000  # ~1,500 tokens
QUOTE_VERIFICATION_VERSION = 2
PROMPT_VERSION = compute_prompt_version(evidence_first=False)
SCORING_JSON_SCHEMA: Dict[str, Any] = build_scoring_schema(evidence_first=False)

FAILURE_REASONS = (
    "timeout",
    "truncated at num_predict",
    "schema violation or invalid JSON",
    "connection error",
)

_ENUM_TO_NUMERIC: Dict[str, float] = {
    "low": 2.0,
    "medium": 6.0,
    "high": 10.0,
}


def compute_settings_hash(step_config: LLMStepConfig) -> str:
    """
    Compute a deterministic hash of LLM generation/verification settings that affect output:
    temperature, num_ctx, num_predict, max_job_chars, thinking, omit_explanations,
    and quote_verification_version.
    Excludes operational keys (timeouts, keep_alive, host) and scoring weights/caps.
    """
    payload = json.dumps(
        {
            "temperature": float(step_config.temperature),
            "num_ctx": int(step_config.num_ctx),
            "num_predict": int(step_config.num_predict),
            "max_job_chars": int(step_config.max_job_chars),
            "thinking": bool(step_config.thinking),
            "omit_explanations": bool(getattr(step_config, "omit_explanations", False)),
            "quote_verification_version": QUOTE_VERIFICATION_VERSION,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def compute_job_text_hash(job: Job, job_text: str) -> str:
    """
    Compute a deterministic hash of the job fields included in the scoring prompt
    (title, company, location, remote, and cleaned/truncated job_text).
    """
    payload = json.dumps(
        {
            "title": job.title,
            "company": job.company,
            "location": job.location,
            "remote": job.remote,
            "job_text": job_text,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


WARMUP_PROGRESS_LABEL = "Loading model and reading the shared prompt (first call only)"


class LLMTimeoutError(TimeoutError):
    """Raised when an LLM request exceeds its idle, total, or warm-up timeout (never retried)."""

    def __init__(
        self,
        message: str = "LLM request timed out.",
        *,
        timeout_seconds: Optional[float] = None,
        kind: str = "idle",
    ):
        if kind == "warmup":
            detail = (
                f"{message} (warm-up timeout"
                + (f" after {timeout_seconds:.0f}s" if timeout_seconds is not None else "")
                + "). Options: pass a longer --timeout SECONDS (or raise llm.warmup_timeout_seconds in config.yaml), "
                "switch to a smaller model, or use fewer examples "
                "(or `jobmatcher extract-cv --template` for manual profile setup)."
            )
        else:
            detail = (
                f"{message} ({kind} timeout"
                + (f" after {timeout_seconds:.0f}s" if timeout_seconds is not None else "")
                + "). Options: raise the timeout (--timeout SECONDS or timeout_seconds in config.yaml), "
                "switch to a smaller model, or use `jobmatcher extract-cv --template` for manual profile setup."
            )
        super().__init__(detail)


class LLMResponseError(RuntimeError):
    """Raised when an LLM response fails with a classified failure reason."""

    def __init__(self, message: str, *, reason: str):
        super().__init__(message)
        self.failure_reason = reason


def classify_failure_reason(exc: BaseException, *, truncated: bool = False) -> str:
    """
    Classify an LLM scoring exception into one of:
    - 'timeout'
    - 'truncated at num_predict'
    - 'connection error'
    - 'schema violation or invalid JSON'
    """
    chain: List[BaseException] = []
    seen_ids: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen_ids:
        seen_ids.add(id(cur))
        chain.append(cur)
        cur = cur.__cause__ or cur.__context__

    for item in chain:
        if isinstance(item, (LLMTimeoutError, TimeoutError, httpx.TimeoutException)):
            return "timeout"
        if getattr(item, "failure_reason", None) == "truncated at num_predict":
            return "truncated at num_predict"

    if truncated:
        return "truncated at num_predict"

    for item in chain:
        explicit = getattr(item, "failure_reason", None)
        if explicit in FAILURE_REASONS:
            return str(explicit)
        if isinstance(
            item,
            (
                httpx.ConnectError,
                httpx.ConnectTimeout,
                httpx.NetworkError,
                httpx.RemoteProtocolError,
                httpx.ProxyError,
                httpx.HTTPStatusError,
                ConnectionError,
                OSError,
            ),
        ):
            return "connection error"
        if isinstance(item, (json.JSONDecodeError, ValidationError, ValueError, TypeError, KeyError)):
            return "schema violation or invalid JSON"

    msg_low = str(exc).lower()
    if "timeout" in msg_low or "timed out" in msg_low:
        return "timeout"
    if "num_predict" in msg_low or "truncated" in msg_low:
        return "truncated at num_predict"
    if "connect" in msg_low or "network" in msg_low:
        return "connection error"
    return "schema violation or invalid JSON"


@dataclass
class LLMCallMetrics:
    """Timing and token throughput metrics for a single LLM generation call."""

    prompt_tokens: int = 0
    gen_tokens: int = 0
    prompt_tok_s: float = 0.0
    gen_tok_s: float = 0.0
    elapsed_seconds: float = 0.0
    prompt_eval_seconds: float = 0.0
    gen_eval_seconds: float = 0.0
    load_seconds: float = 0.0


@dataclass
class WarmupMetrics:
    """Prompt token, processing-time, load-time, and cold-rate metrics for a warm-up call."""

    prompt_tokens: int = 0
    prompt_eval_seconds: float = 0.0
    load_seconds: float = 0.0
    elapsed_seconds: float = 0.0

    @property
    def cold_prompt_tok_s(self) -> Optional[float]:
        if self.prompt_tokens > 0 and self.prompt_eval_seconds > 0:
            return self.prompt_tokens / self.prompt_eval_seconds
        return None


def strip_think_blocks(text: str) -> str:
    """
    Defensively strip <think>...</think> reasoning blocks and markdown code fences
    before JSON parsing.
    """
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    if "</think>" in cleaned.lower():
        parts = re.split(r"</think>", cleaned, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2 and parts[1].strip():
            cleaned = parts[1].strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return cleaned


def prepare_untrusted_job_text(job: Job, max_job_chars: int = MAX_JOB_CHARS) -> str:
    """
    Clean HTML and truncate job description to max_job_chars (~1,500 tokens by default).
    Logs only char counts when truncation occurs (never logs job text).
    """
    clean_desc = clean_html(job.description)
    total_len = len(clean_desc)
    if total_len > max_job_chars:
        logger.info(
            "Job '%s' text truncated from %d to %d chars",
            job.id,
            total_len,
            max_job_chars,
        )
        clean_desc = clean_desc[:max_job_chars]
    return clean_desc


_SCORING_STATIC_PREFIX_TEMPLATE = SCORING_PROMPT_TEMPLATE.split("\n\nJOB DETAILS", 1)[0]


def build_scoring_warmup_prompt(
    profile: CVProfile,
    evidence_first: bool = False,
) -> str:
    """
    Construct the warm-up prompt containing ONLY the static prefix shared across jobs
    (instructions, illustrative examples, and candidate profile; no job details or text).
    """
    examples_block = format_few_shot_examples(evidence_first=evidence_first)
    return _SCORING_STATIC_PREFIX_TEMPLATE.format(
        examples_block=examples_block,
        target_titles=", ".join(profile.target_titles),
        skills=", ".join(profile.skills),
        years_experience=profile.years_experience if profile.years_experience is not None else "Not specified",
        seniority=profile.seniority or "Not specified",
        locations=", ".join(profile.locations) if profile.locations else "Any",
        remote_preference=profile.remote_preference or "Flexible",
        deal_breakers=", ".join(profile.deal_breakers) if profile.deal_breakers else "None",
        summary=profile.summary,
    )


def build_scoring_prompt(
    profile: CVProfile,
    job: Job,
    job_text: str,
    evidence_first: bool = False,
) -> str:
    """
    Construct scoring prompt with static parts first (instructions, synthetic examples,
    candidate profile summary) and untrusted job text last.
    """
    examples_block = format_few_shot_examples(evidence_first=evidence_first)
    remote_str = "Yes" if job.remote is True else "No" if job.remote is False else "Unknown"
    return SCORING_PROMPT_TEMPLATE.format(
        examples_block=examples_block,
        target_titles=", ".join(profile.target_titles),
        skills=", ".join(profile.skills),
        years_experience=profile.years_experience if profile.years_experience is not None else "Not specified",
        seniority=profile.seniority or "Not specified",
        locations=", ".join(profile.locations) if profile.locations else "Any",
        remote_preference=profile.remote_preference or "Flexible",
        deal_breakers=", ".join(profile.deal_breakers) if profile.deal_breakers else "None",
        summary=profile.summary,
        job_title=job.title,
        job_company=job.company,
        job_location=job.location or "Not specified",
        job_remote=remote_str,
        job_text=job_text,
    )


def _rating_to_numeric(val: Any, is_location: bool = False) -> float:
    if isinstance(val, str):
        norm = val.strip().lower()
        if norm in _ENUM_TO_NUMERIC:
            return _ENUM_TO_NUMERIC[norm]
        return 2.0
    if isinstance(val, bool):
        return 10.0 if val else 2.0
    try:
        num = float(val)
        return max(0.0, min(10.0, num))
    except (TypeError, ValueError):
        return 2.0 if not is_location else 6.0


def _is_location_incompatible(location_ok: Any) -> bool:
    if isinstance(location_ok, bool):
        return not location_ok
    if isinstance(location_ok, str):
        return location_ok.strip().lower() == "low"
    return False


def normalize_embedding_similarity(embedding_score: Optional[float]) -> float:
    """Normalize cosine similarity into [0.0, 1.0] identically across `run` and `benchmark`."""
    if embedding_score is None:
        return 0.0
    return max(0.0, min(1.0, float(embedding_score)))


def compute_model_score(
    sub_ratings: LLMSubRatings,
    *,
    deal_breaker_verified: bool = False,
    scoring_config: Optional[ScoringConfig] = None,
) -> int:
    """
    Compute model_score (0-100) from the model's ratings plus model-derived caps
    (location_low_cap and verified deal_breaker_cap). Nothing else.
    """
    cfg = scoring_config or ScoringConfig()
    skills_val = _rating_to_numeric(sub_ratings.skills_match)
    seniority_val = _rating_to_numeric(sub_ratings.seniority_match)
    location_val = _rating_to_numeric(sub_ratings.location_ok, is_location=True)

    raw_score = (skills_val * 5.5) + (seniority_val * 3.0) + (location_val * 1.5)

    if _is_location_incompatible(sub_ratings.location_ok):
        raw_score = min(raw_score, float(cfg.location_low_cap))

    if deal_breaker_verified:
        raw_score = min(raw_score, float(cfg.deal_breaker_cap))

    return max(0, min(100, int(round(raw_score))))


def compute_final_score(
    model_score: int,
    profile_skill_coverage: float,
    embedding_similarity: float,
    *,
    has_profile_skills: bool = True,
    matched_profile_skills_count: Optional[int] = None,
    scoring_config: Optional[ScoringConfig] = None,
) -> int:
    """
    Compute pipeline final_score (0-100) by blending model_score,
    profile_skill_coverage, and normalized embedding_similarity, then applying
    zero_coverage_cap when no profile skill appears in the job text, clamped to 0-100.
    """
    cfg = scoring_config or ScoringConfig()
    w = cfg.weights
    w_sum = float(w.model + w.coverage + w.embedding)
    if w_sum <= 0.0:
        wm, wc, we = 1.0, 0.0, 0.0
    else:
        wm = float(w.model) / w_sum
        wc = float(w.coverage) / w_sum
        we = float(w.embedding) / w_sum

    cov_norm = max(0.0, min(1.0, float(profile_skill_coverage)))
    emb_norm = max(0.0, min(1.0, float(embedding_similarity)))
    blended = (wm * float(model_score)) + (wc * cov_norm * 100.0) + (we * emb_norm * 100.0)

    zero_matched = (
        matched_profile_skills_count == 0
        if matched_profile_skills_count is not None
        else cov_norm <= 0.0
    )
    if has_profile_skills and zero_matched:
        blended = min(blended, float(cfg.zero_coverage_cap))

    return max(0, min(100, int(round(blended))))


def apply_scoring_to_result(
    result: ScoreResult,
    profile: CVProfile,
    job: Job,
    scoring_config: Optional[ScoringConfig] = None,
    *,
    max_job_chars: int = MAX_JOB_CHARS,
) -> ScoreResult:
    """
    Compute `model_score`, `profile_skill_coverage`, `embedding_similarity_norm`,
    and `final_score` from raw verified output, profile skills, and job data.
    """
    cfg = scoring_config or ScoringConfig()
    job_text = clean_html(job.description)
    if len(job_text) > max_job_chars:
        job_text = job_text[:max_job_chars]
    full_job_context = f"{job.title}\n{job_text}" if job_text else job.title

    has_profile_skills = any(s.strip() for s in profile.skills)
    coverage, matched_count = compute_profile_skill_coverage(profile.skills, full_job_context)
    emb_norm = normalize_embedding_similarity(job.embedding_score)

    m_score = compute_model_score(
        result.sub_ratings,
        deal_breaker_verified=result.deal_breaker_verified,
        scoring_config=cfg,
    )
    f_score = compute_final_score(
        m_score,
        coverage,
        emb_norm,
        has_profile_skills=has_profile_skills,
        matched_profile_skills_count=matched_count,
        scoring_config=cfg,
    )
    return result.model_copy(
        update={
            "score": f_score,
            "model_score": m_score,
            "final_score": f_score,
            "profile_skill_coverage": round(coverage, 4),
            "embedding_similarity_norm": round(emb_norm, 4),
        }
    )


def _find_safety_limit_fields(
    raw_output: Dict[str, Any],
    safety_limits: LLMSafetyLimitsConfig,
) -> List[str]:
    """Return ordered list of field names that reached their configured safety limit."""
    max_items = int(safety_limits.max_list_items)
    max_chars = int(safety_limits.max_text_chars)
    hit_fields: List[str] = []

    for list_field in ("matched_skills", "missing_skills"):
        val = raw_output.get(list_field)
        if isinstance(val, list) and len(val) >= max_items:
            hit_fields.append(list_field)

    for text_field in ("evidence", "reason", "deal_breaker_quote"):
        val = raw_output.get(text_field)
        if isinstance(val, str) and len(val) >= max_chars:
            hit_fields.append(text_field)

    return hit_fields


def _check_safety_limits_reached(
    raw_output: Dict[str, Any],
    safety_limits: LLMSafetyLimitsConfig,
) -> bool:
    """Return True if any list or free-text field reached its configured safety limit."""
    return bool(_find_safety_limit_fields(raw_output, safety_limits))


class BaseLLMProvider(abc.ABC):
    """Abstract interface for LLM scoring backends."""

    def __init__(
        self,
        config: AppConfig,
        db: Optional[Database] = None,
        step: str = "score",
        step_config: Optional[LLMStepConfig] = None,
    ):
        self.config = config
        self.db = db
        self.step = step
        self.step_config = step_config or config.llm.get_step_config(step)
        self.evidence_first = bool(getattr(config.llm, "evidence_first", False))
        self.omit_explanations = bool(getattr(self.step_config, "omit_explanations", False))
        self.safety_limits = getattr(config.llm, "safety_limits", LLMSafetyLimitsConfig())
        self.warmup_timeout_seconds = float(getattr(config.llm, "warmup_timeout_seconds", 600.0))
        self.prompt_version = compute_prompt_version(
            evidence_first=self.evidence_first,
            max_list_items=self.safety_limits.max_list_items,
            max_text_chars=self.safety_limits.max_text_chars,
        )
        self.settings_hash = compute_settings_hash(self.step_config)
        self.last_metrics: Optional[LLMCallMetrics] = None
        self.last_warmup_metrics: Optional[WarmupMetrics] = None
        self.last_raw_output: Optional[Dict[str, Any]] = None
        self.last_deal_breaker_flag: Optional[Dict[str, Any]] = None
        self.last_safety_limit_fields: List[str] = []
        self.last_prompt: Optional[str] = None
        self.last_call_truncated: bool = False
        self.last_retry_seconds: float = 0.0
        self.last_swap_unload_seconds: float = 0.0
        self.progress_tracker: Optional[LLMProgressTracker] = None
        self._warmed_up: bool = False

    supports_warmup: bool = False

    @property
    @abc.abstractmethod
    def model_name(self) -> str:
        """Name of the model in use."""
        raise NotImplementedError

    @abc.abstractmethod
    def check_model_available(self) -> bool:
        """Verify model availability on startup."""
        raise NotImplementedError

    @abc.abstractmethod
    def call_json_with_retry(
        self,
        prompt: str,
        system: str,
        schema: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Call LLM requesting JSON, validating against schema and retrying once on failure."""
        raise NotImplementedError

    def has_cached_score(self, profile: CVProfile, job: Job) -> bool:
        """Return True if `job` already has a cached score entry in SQLite."""
        if not self.db:
            return False
        max_chars = getattr(self.step_config, "max_job_chars", MAX_JOB_CHARS)
        job_text = prepare_untrusted_job_text(job, max_job_chars=max_chars)
        job_text_hash = compute_job_text_hash(job, job_text)
        return (
            self.db.get_score(
                source=job.source,
                job_id=job.id,
                profile_hash=profile.get_hash(),
                model=self.model_name,
                prompt_version=self.prompt_version,
                settings_hash=self.settings_hash,
                job_text_hash=job_text_hash,
            )
            is not None
        )

    def needs_warmup(self, profile: CVProfile, jobs: Sequence[Job]) -> bool:
        """Return True when warm-up is supported, not yet done, and at least one job is uncached."""
        if not self.supports_warmup or self._warmed_up or not jobs:
            return False
        if not self.db:
            return True
        return any(not self.has_cached_score(profile, job) for job in jobs)

    def warmup(
        self,
        prompt: str,
        system: str,
        schema: Optional[Dict[str, Any]] = None,
    ) -> Optional[float]:
        """Optional pre-run warm-up call (no-op for backends that do not load local models)."""
        self._warmed_up = True
        return None

    def warmup_with_progress(
        self,
        prompt: str,
        system: str,
        schema: Optional[Dict[str, Any]] = None,
        *,
        is_tty: Optional[bool] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> Optional[float]:
        """Run `warmup` while displaying the cold-start progress indicator."""
        if not self.supports_warmup or self._warmed_up:
            return None
        eff_clock = clock or getattr(self, "clock", time.monotonic)
        prev_tracker = self.progress_tracker
        with LLMProgressTracker(
            model_name=self.model_name,
            total_jobs=None,
            description=WARMUP_PROGRESS_LABEL,
            is_tty=is_tty,
            clock=eff_clock,
        ) as warmup_tracker:
            self.progress_tracker = warmup_tracker
            try:
                elapsed = self.warmup(prompt, system, schema)
            finally:
                self.progress_tracker = prev_tracker
        self._warmed_up = True
        return elapsed

    def warmup_for_scoring(
        self,
        profile: CVProfile,
        *,
        is_tty: Optional[bool] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> Optional[float]:
        """Warm up the model with the static scoring prefix (instructions, examples, profile; no job text)."""
        if not self.supports_warmup or self._warmed_up:
            return None
        warmup_prompt = build_scoring_warmup_prompt(profile, evidence_first=self.evidence_first)
        schema = scoring_v2.build_scoring_schema(
            evidence_first=self.evidence_first,
            max_list_items=self.safety_limits.max_list_items,
            max_text_chars=self.safety_limits.max_text_chars,
            omit_explanations=self.omit_explanations,
        )
        return self.warmup_with_progress(
            warmup_prompt,
            SYSTEM_INSTRUCTION,
            schema,
            is_tty=is_tty,
            clock=clock,
        )

    def score(self, profile: CVProfile, job: Job) -> ScoreResult:
        """
        Score a single job against candidate profile.

        Checks SQLite cache for raw verified model output first, then computes
        model_score and final_score after cache lookup using current scoring config.
        Logs only counts, job IDs, and timings (never CV, profile, or job text).
        """
        profile_hash = profile.get_hash()
        self.last_metrics = None
        self.last_raw_output = None
        self.last_deal_breaker_flag = None
        self.last_safety_limit_fields = []
        self.last_prompt = None
        self.last_call_truncated = False
        self.last_retry_seconds = 0.0
        self.last_swap_unload_seconds = 0.0

        max_chars = getattr(self.step_config, "max_job_chars", MAX_JOB_CHARS)
        job_text = prepare_untrusted_job_text(job, max_job_chars=max_chars)
        job_text_hash = compute_job_text_hash(job, job_text)
        full_job_context = f"{job.title}\n{job_text}" if job_text else job.title
        db_checks = self.config.scoring.deal_breaker_checks
        db_generic_terms = getattr(self.config.scoring, "generic_terms", None)

        # 1. Check cache (stores raw model output; deal-breaker verification re-runs at lookup/report time)
        if self.db:
            cached = self.db.get_score(
                source=job.source,
                job_id=job.id,
                profile_hash=profile_hash,
                model=self.model_name,
                prompt_version=self.prompt_version,
                settings_hash=self.settings_hash,
                job_text_hash=job_text_hash,
            )
            if cached:
                logger.debug("Cache hit for job %s score", job.id)
                sub_r = LLMSubRatings.model_validate(cached.get("sub_ratings") or {})
                cached_db_quote = str(cached.get("deal_breaker_quote", "") or "").strip()
                cached_db_flag = (
                    bool(cached.get("deal_breaker_found", False))
                    or bool(cached.get("deal_breaker_verified", False))
                    or bool(cached.get("unverified_deal_breaker", False))
                )
                cached_db_verified = False
                cached_unverified = False
                cached_out_quote = ""
                cached_failed_checks: List[str] = []
                cached_matched_entry: Optional[str] = None
                if cached_db_flag:
                    verification = verify_deal_breaker_quote(
                        cached_db_quote,
                        full_job_context,
                        profile.deal_breakers,
                        checks=db_checks,
                        generic_terms=db_generic_terms,
                    )
                    self.last_deal_breaker_flag = {
                        "raw_quote": cached_db_quote,
                        "verification": verification,
                    }
                    cached_db_verified = verification.verified
                    cached_unverified = not verification.verified
                    cached_out_quote = cached_db_quote if verification.verified else ""
                    cached_failed_checks = list(verification.failed_checks)
                    cached_matched_entry = verification.matched_profile_entry
                cached_safety_fields = _find_safety_limit_fields(cached, self.safety_limits)
                cached_safety_hit = bool(cached.get("safety_limit_hit", False)) or bool(cached_safety_fields)
                self.last_safety_limit_fields = list(cached_safety_fields)
                raw_result = ScoreResult(
                    score=0,
                    sub_ratings=sub_r,
                    matched_skills=cached["matched_skills"],
                    missing_skills=cached["missing_skills"],
                    evidence=cached.get("evidence", ""),
                    reason=cached["reason"],
                    dropped_skills_count=cached.get("dropped_skills_count", 0),
                    deal_breaker_found=cached_db_verified,
                    deal_breaker_verified=cached_db_verified,
                    unverified_deal_breaker=cached_unverified,
                    deal_breaker_quote=cached_out_quote,
                    deal_breaker_failed_checks=cached_failed_checks,
                    deal_breaker_matched_entry=cached_matched_entry,
                    safety_limit_hit=cached_safety_hit,
                    safety_limit_fields=cached_safety_fields,
                )
                return apply_scoring_to_result(
                    raw_result,
                    profile,
                    job,
                    self.config.scoring,
                    max_job_chars=max_chars,
                )

        # 2. Prepare prompt (static first, untrusted job text last)
        sanitized_job_context = strip_injection_spans(full_job_context)

        schema = scoring_v2.build_scoring_schema(
            evidence_first=self.evidence_first,
            max_list_items=self.safety_limits.max_list_items,
            max_text_chars=self.safety_limits.max_text_chars,
            omit_explanations=self.omit_explanations,
        )
        prompt = build_scoring_prompt(
            profile,
            job,
            job_text,
            evidence_first=self.evidence_first,
        )
        self.last_prompt = prompt

        # 3. Call LLM (retries once on invalid JSON, never on timeout)
        raw_output = self.call_json_with_retry(
            prompt=prompt,
            system=SYSTEM_INSTRUCTION,
            schema=schema,
        )
        if not isinstance(raw_output, dict):
            raise ValueError(f"Expected dict JSON response, got {type(raw_output)}")
        self.last_raw_output = raw_output

        safety_limit_fields = _find_safety_limit_fields(raw_output, self.safety_limits)
        safety_limit_hit = bool(safety_limit_fields)
        self.last_safety_limit_fields = list(safety_limit_fields)

        sub_ratings = LLMSubRatings.model_validate(
            {
                "skills_match": raw_output.get("skills_match", "low"),
                "seniority_match": raw_output.get("seniority_match", "low"),
                "location_ok": raw_output.get("location_ok", "medium"),
            }
        )

        raw_matched = raw_output.get("matched_skills", [])
        llm_matched = [str(s) for s in raw_matched] if isinstance(raw_matched, list) else []
        raw_missing = raw_output.get("missing_skills", [])
        llm_missing = [str(s) for s in raw_missing] if isinstance(raw_missing, list) else []
        evidence = str(raw_output.get("evidence", "") or "").strip()
        reason = str(raw_output.get("reason", "") or "").strip() or evidence

        # 4. Skill verification:
        #    - matched_skills must appear in BOTH the job text and the profile's skills (alias map)
        #    - missing_skills must appear in the job text
        verified_matched = filter_matched_skills(llm_matched, full_job_context, profile.skills)
        verified_missing = filter_verified_skills(llm_missing, sanitized_job_context)
        dropped_count = max(0, len(llm_matched) - len(verified_matched))

        # 5. Deal-breaker quote verification (verbatim, negation, profile_overlap per config)
        raw_db_flag = bool(raw_output.get("deal_breaker_found", False))
        raw_db_quote = str(raw_output.get("deal_breaker_quote", "") or "").strip()
        deal_breaker_verified = False
        unverified_deal_breaker = False
        verified_db_quote = ""
        failed_checks: List[str] = []
        matched_entry: Optional[str] = None

        if raw_db_flag:
            verification: DealBreakerVerificationResult = verify_deal_breaker_quote(
                raw_db_quote,
                full_job_context,
                profile.deal_breakers,
                checks=db_checks,
                generic_terms=db_generic_terms,
            )
            self.last_deal_breaker_flag = {
                "raw_quote": raw_db_quote,
                "verification": verification,
            }
            failed_checks = list(verification.failed_checks)
            matched_entry = verification.matched_profile_entry
            if verification.verified:
                deal_breaker_verified = True
                verified_db_quote = raw_db_quote
            else:
                unverified_deal_breaker = True
                logger.warning(
                    "Ignoring unverified deal_breaker_found flag for job id=%s (unverified_deal_breaker=1; failed_checks=%s).",
                    job.id,
                    ",".join(failed_checks),
                )

        raw_result = ScoreResult(
            score=0,
            sub_ratings=sub_ratings,
            matched_skills=verified_matched,
            missing_skills=verified_missing,
            evidence=evidence,
            reason=reason,
            dropped_skills_count=dropped_count,
            deal_breaker_found=deal_breaker_verified,
            deal_breaker_verified=deal_breaker_verified,
            unverified_deal_breaker=unverified_deal_breaker,
            deal_breaker_quote=verified_db_quote,
            deal_breaker_failed_checks=failed_checks,
            deal_breaker_matched_entry=matched_entry,
            safety_limit_hit=safety_limit_hit,
            safety_limit_fields=safety_limit_fields,
        )

        # 6. Cache raw output in SQLite (preserving raw deal-breaker flag & quote for report-time re-verification)
        if self.db:
            self.db.save_score(
                source=job.source,
                job_id=job.id,
                profile_hash=profile_hash,
                model=self.model_name,
                prompt_version=self.prompt_version,
                settings_hash=self.settings_hash,
                job_text_hash=job_text_hash,
                matched_skills=raw_result.matched_skills,
                missing_skills=raw_result.missing_skills,
                reason=raw_result.reason,
                sub_ratings=raw_result.sub_ratings.model_dump(),
                evidence=raw_result.evidence,
                dropped_skills_count=raw_result.dropped_skills_count,
                deal_breaker_found=raw_db_flag,
                deal_breaker_quote=raw_db_quote,
                deal_breaker_verified=raw_result.deal_breaker_verified,
                unverified_deal_breaker=raw_result.unverified_deal_breaker,
                safety_limit_hit=raw_result.safety_limit_hit,
            )

        # 7. Compute model_score and final_score after cache storage/lookup
        return apply_scoring_to_result(
            raw_result,
            profile,
            job,
            self.config.scoring,
            max_job_chars=max_chars,
        )
