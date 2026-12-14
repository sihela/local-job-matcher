"""Model comparison runner, statistics, and Markdown report generator."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import math
import os
from pathlib import Path
import statistics
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import httpx

from src.config import AppConfig
from src.db import Database
from src.labels import VALID_LABELS, load_labels_yaml, summarize_labels
from src.llm import get_llm_provider
from src.llm.base import BaseLLMProvider, classify_failure_reason, compute_settings_hash
from src.llm.lifecycle import ModelLifecycleManager, get_ollama_running_model_info
from src.llm.ollama_provider import OllamaProvider
from src.llm.progress import LLMProgressTracker
from src.models import CVProfile, Job, ScoreResult
from src.report.generator import escape_markdown

logger = logging.getLogger("jobmatcher.llm.compare")

__all__ = [
    "VALID_LABELS",
    "load_labels_yaml",
    "JobTimingEntry",
    "ModelRunStats",
    "PairwiseComparison",
    "assign_average_ranks",
    "spearman_correlation",
    "compute_top_k_ids",
    "compute_pairwise_comparisons",
    "rank_disagreements",
    "compute_label_agreement",
    "estimate_comparison_seconds",
    "extract_prompt_section_order",
    "shared_prefix_length",
    "run_model_comparison",
    "generate_compare_report",
]


def extract_prompt_section_order(prompt: str) -> List[str]:
    """Return ordered list of prompt section names detected in `prompt` (never returns text)."""
    markers = [
        ("INSTRUCTIONS:", "instructions", False),
        ("ILLUSTRATIVE EXAMPLES", "examples", False),
        ("CANDIDATE PROFILE:", "profile", False),
        ("JOB DETAILS", "job details", False),
        ("\n<job_description>", "job text", True),
    ]
    found: List[Tuple[int, str]] = []
    for marker, label, use_rfind in markers:
        pos = prompt.rfind(marker) if use_rfind else prompt.find(marker)
        if pos < 0 and label == "job text":
            pos = prompt.rfind("<job_description>")
        if pos >= 0:
            found.append((pos, label))
    found.sort(key=lambda pair: pair[0])
    return [label for _, label in found]


def shared_prefix_length(prompt_a: str, prompt_b: str) -> int:
    """Return the character length of the identical leading substring shared by two prompts."""
    return len(os.path.commonprefix([prompt_a, prompt_b]))


def assign_average_ranks(values: List[float]) -> List[float]:
    """Assign 1-based ranks using average ranks for tied values."""
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def spearman_correlation(xs: List[float], ys: List[float]) -> Optional[float]:
    """
    Compute Spearman rank correlation in pure Python, properly handling ties
    via average ranks and Pearson correlation on those ranks.
    Returns None if fewer than 2 items or either list has zero variance.
    """
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    rx = assign_average_ranks(xs)
    ry = assign_average_ranks(ys)
    mean_x = sum(rx) / len(rx)
    mean_y = sum(ry) / len(ry)
    cov = sum((a - mean_x) * (b - mean_y) for a, b in zip(rx, ry))
    var_x = sum((a - mean_x) ** 2 for a in rx)
    var_y = sum((b - mean_y) ** 2 for b in ry)
    denom = math.sqrt(var_x * var_y)
    if denom == 0.0:
        return None
    return cov / denom


@dataclass
class JobTimingEntry:
    """Per-job timing measurement recorded during model comparison/benchmark."""

    job_id: str
    cached: bool
    load_seconds: float
    prompt_eval_seconds: float
    gen_eval_seconds: float
    wall_seconds: float = 0.0
    retry_seconds: float = 0.0
    swap_unload_seconds: float = 0.0
    failed: bool = False
    failure_reason: Optional[str] = None
    prompt_tokens: int = 0
    gen_tokens: int = 0
    wall_seconds: float
    retry_seconds: float = 0.0
    swap_unload_seconds: float = 0.0
    failed: bool = False
    failure_reason: Optional[str] = None


@dataclass
class ModelRunStats:
    """Aggregated scoring metrics for one model across the comparison job set."""

    model: str
    results: Dict[str, ScoreResult] = field(default_factory=dict)
    total_time_s: float = 0.0
    warmup_seconds: Optional[float] = None
    warmup_prompt_tokens: Optional[int] = None
    warmup_prompt_eval_seconds: Optional[float] = None
    warmup_load_seconds: Optional[float] = None
    uncached_calls: int = 0
    cached_hits: int = 0
    failed_count: int = 0
    dropped_skills_count: int = 0
    verified_deal_breakers: int = 0
    unverified_deal_breakers: int = 0
    safety_limit_hits: int = 0
    safety_limit_field_counts: Dict[str, int] = field(default_factory=dict)
    prompt_tok_s_samples: List[float] = field(default_factory=list)
    gen_tok_s_samples: List[float] = field(default_factory=list)
    prompt_tokens_samples: List[int] = field(default_factory=list)
    gen_tokens_samples: List[int] = field(default_factory=list)
    prompt_eval_seconds_samples: List[float] = field(default_factory=list)
    gen_eval_seconds_samples: List[float] = field(default_factory=list)
    load_seconds_samples: List[float] = field(default_factory=list)
    # Failure & detailed timing breakdown
    failed_reasons: Dict[str, str] = field(default_factory=dict)
    job_timings: List[JobTimingEntry] = field(default_factory=list)
    retry_seconds_total: float = 0.0
    swap_unload_seconds_total: float = 0.0
    failed_call_seconds_total: float = 0.0
    # In-memory benchmark diagnostics only (never logged or written outside benchmark reports)
    raw_outputs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    deal_breaker_flags: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    unverified_deal_breaker_quotes: Dict[str, str] = field(default_factory=dict)
    prompt_sections_order: List[str] = field(default_factory=list)
    consecutive_shared_prefix_chars: List[int] = field(default_factory=list)
    common_prefix_all_chars: Optional[int] = None
    model_size_bytes: Optional[int] = None
    model_vram_bytes: Optional[int] = None

    @property
    def _uncached_timings(self) -> List[JobTimingEntry]:
        return [t for t in self.job_timings if not t.cached]

    @property
    def uncached_job_count(self) -> int:
        if self.job_timings:
            return len(self._uncached_timings)
        return self.uncached_calls + self.failed_count

    @property
    def cached_job_count(self) -> int:
        if self.job_timings:
            return sum(1 for t in self.job_timings if t.cached)
        return self.cached_hits

    @property
    def _timing_denom(self) -> int:
        if self.job_timings:
            return len(self._uncached_timings)
        active = self.uncached_calls + self.failed_count
        if active > 0:
            return active
        if self.cached_hits > 0:
            return 0
        return len(self.results) + self.failed_count

    @property
    def uncached_total_time_s(self) -> float:
        if self.job_timings:
            return sum(t.wall_seconds for t in self._uncached_timings)
        return self.total_time_s

    @property
    def avg_uncached_time_per_job_s(self) -> Optional[float]:
        """Average wall seconds across uncached jobs only (None when 0 uncached jobs ran)."""
        denom = self._timing_denom
        if denom <= 0:
            return None
        return self.uncached_total_time_s / denom

    @property
    def avg_time_per_job_s(self) -> float:
        val = self.avg_uncached_time_per_job_s
        return val if val is not None else 0.0

    @property
    def avg_prompt_tok_s(self) -> Optional[float]:
        if not self.prompt_tok_s_samples:
            return None
        return sum(self.prompt_tok_s_samples) / len(self.prompt_tok_s_samples)

    @property
    def avg_gen_tok_s(self) -> Optional[float]:
        if not self.gen_tok_s_samples:
            return None
        return sum(self.gen_tok_s_samples) / len(self.gen_tok_s_samples)

    @property
    def avg_prompt_tokens(self) -> Optional[float]:
        if not self.prompt_tokens_samples:
            return None
        return sum(self.prompt_tokens_samples) / len(self.prompt_tokens_samples)

    @property
    def avg_gen_tokens(self) -> Optional[float]:
        if not self.gen_tokens_samples:
            return None
        return sum(self.gen_tokens_samples) / len(self.gen_tokens_samples)

    @property
    def avg_prompt_eval_seconds(self) -> Optional[float]:
        if not self.prompt_eval_seconds_samples:
            return None
        return sum(self.prompt_eval_seconds_samples) / len(self.prompt_eval_seconds_samples)

    @property
    def avg_gen_eval_seconds(self) -> Optional[float]:
        if not self.gen_eval_seconds_samples:
            return None
        return sum(self.gen_eval_seconds_samples) / len(self.gen_eval_seconds_samples)

    @property
    def avg_load_seconds(self) -> Optional[float]:
        if not self.load_seconds_samples:
            return None
        return sum(self.load_seconds_samples) / len(self.load_seconds_samples)

    @property
    def avg_other_overhead_seconds(self) -> Optional[float]:
        p_s = self.avg_prompt_eval_seconds
        g_s = self.avg_gen_eval_seconds
        l_s = self.avg_load_seconds
        if p_s is None and g_s is None and l_s is None:
            return None
        rem = self.avg_time_per_job_s - ((p_s or 0.0) + (g_s or 0.0) + (l_s or 0.0))
        if -1e-9 < rem < 0.0:
            return 0.0
        return rem

    @property
    def one_time_load_swap_seconds(self) -> Optional[float]:
        """First call's model load time plus any explicit preload/unload requests."""
        non_cached = [t for t in self.job_timings if not t.cached]
        if non_cached:
            first_load = non_cached[0].load_seconds
            return first_load + self.swap_unload_seconds_total
        if self.load_seconds_samples:
            return self.load_seconds_samples[0] + self.swap_unload_seconds_total
        if self.swap_unload_seconds_total > 0:
            return self.swap_unload_seconds_total
        return None

    @property
    def warmup_cold_prompt_tok_s(self) -> Optional[float]:
        """Warm-up cold prompt processing rate (tokens/s)."""
        if (
            self.warmup_prompt_tokens is not None
            and self.warmup_prompt_eval_seconds is not None
            and self.warmup_prompt_tokens > 0
            and self.warmup_prompt_eval_seconds > 0
        ):
            return float(self.warmup_prompt_tokens) / float(self.warmup_prompt_eval_seconds)
        return None

    @property
    def steady_state_sample_count(self) -> int:
        """Number of uncached jobs averaged by `steady_state_avg_seconds`."""
        non_cached = self._uncached_timings
        if self.warmup_seconds is not None:
            return len(non_cached)
        if len(non_cached) >= 2:
            return len(non_cached) - 1
        return 0

    @property
    def steady_state_avg_seconds(self) -> Optional[float]:
        """
        Average steady-state wall seconds across uncached jobs (excluding warm-up and cached jobs).
        When no separate warm-up ran, excludes the first (cold) uncached job so >=2 uncached jobs are needed.
        """
        non_cached = self._uncached_timings
        if self.warmup_seconds is not None:
            if not non_cached:
                return None
            return sum(t.wall_seconds for t in non_cached) / len(non_cached)
        if len(non_cached) >= 2:
            later = non_cached[1:]
            return sum(t.wall_seconds for t in later) / len(later)
        return None

    def per_job_prefix_metrics(self) -> List[Dict[str, Any]]:
        """
        Per-uncached-job shared/fresh/effective-token breakdown when warm-up telemetry
        is available (`warmup_prompt_tokens` and `warmup_cold_prompt_tok_s`).
        """
        if self.warmup_prompt_tokens is None or self.warmup_prompt_tokens <= 0:
            return []
        shared = int(self.warmup_prompt_tokens)
        cold_rate = self.warmup_cold_prompt_tok_s
        rows: List[Dict[str, Any]] = []
        for jt in self.job_timings:
            if jt.cached or jt.failed or jt.prompt_tokens <= 0:
                continue
            fresh = max(0, int(jt.prompt_tokens) - shared)
            eff = (
                float(jt.prompt_eval_seconds) * cold_rate
                if cold_rate is not None and jt.prompt_eval_seconds >= 0
                else None
            )
            variant = (
                "messy"
                if jt.job_id.endswith(":messy")
                else ("buried" if jt.job_id.endswith(":buried") else "clean")
            )
            rows.append(
                {
                    "job_id": jt.job_id,
                    "variant": variant,
                    "shared_prefix_tokens": shared,
                    "total_prompt_tokens": int(jt.prompt_tokens),
                    "fresh_tokens": fresh,
                    "prompt_eval_seconds": float(jt.prompt_eval_seconds),
                    "effective_tokens_processed": eff,
                }
            )
        return rows

    def prefix_reuse_summary(self) -> Optional[Dict[str, Any]]:
        """
        Evaluate prompt prefix reuse using warm-up shared token count and cold rate.
        Reuse works when average effective tokens processed is much closer to fresh
        tokens than to total prompt tokens (`dist_to_fresh < 0.5 * dist_to_total`).
        """
        rows = self.per_job_prefix_metrics()
        if not rows or self.warmup_prompt_tokens is None:
            return None
        shared = int(self.warmup_prompt_tokens)
        cold_rate = self.warmup_cold_prompt_tok_s
        avg_fresh = sum(float(r["fresh_tokens"]) for r in rows) / len(rows)
        avg_total = sum(float(r["total_prompt_tokens"]) for r in rows) / len(rows)
        eff_vals = [
            float(r["effective_tokens_processed"])
            for r in rows
            if r["effective_tokens_processed"] is not None
        ]
        avg_eff = (sum(eff_vals) / len(eff_vals)) if eff_vals else None
        prefix_reused: Optional[bool] = None
        if avg_eff is not None and avg_total > avg_fresh:
            dist_to_fresh = abs(avg_eff - avg_fresh)
            dist_to_total = abs(avg_total - avg_eff)
            prefix_reused = dist_to_fresh < (0.5 * dist_to_total)

        clean_fresh = [float(r["fresh_tokens"]) for r in rows if r["variant"] == "clean"]
        messy_fresh = [float(r["fresh_tokens"]) for r in rows if r["variant"] == "messy"]
        return {
            "shared_prefix_tokens": shared,
            "cold_rate_tok_s": cold_rate,
            "sample_count": len(rows),
            "avg_fresh_tokens": avg_fresh,
            "avg_total_prompt_tokens": avg_total,
            "avg_effective_tokens_processed": avg_eff,
            "prefix_reused": prefix_reused,
            "clean_avg_fresh_tokens": (sum(clean_fresh) / len(clean_fresh)) if clean_fresh else None,
            "messy_avg_fresh_tokens": (sum(messy_fresh) / len(messy_fresh)) if messy_fresh else None,
        }

    def estimated_warmup_variant_times(
        self, counts: Tuple[int, ...] = (5, 10, 30)
    ) -> Optional[Dict[str, Any]]:
        """
        Estimate runtimes separately for clean-like and messy-like text (by average fresh
        tokens) and for 1000 / 1500 fresh tokens using warm-up cold rate and measured gen rate.
        """
        cold_rate = self.warmup_cold_prompt_tok_s
        reuse = self.prefix_reuse_summary()
        if cold_rate is None or cold_rate <= 0 or reuse is None:
            return None

        gen_tok = self.avg_gen_tokens
        gen_rate = self.avg_gen_tok_s
        if gen_tok is not None and gen_rate is not None and gen_rate > 0:
            gen_s = float(gen_tok) / float(gen_rate)
        elif self.avg_gen_eval_seconds is not None:
            gen_s = float(self.avg_gen_eval_seconds)
        else:
            return None

        warmup_s = float(self.warmup_seconds or 0.0)
        shared = float(reuse["shared_prefix_tokens"])
        reused = reuse["prefix_reused"]

        def _estimate_for_fresh(fresh_tok: float) -> Dict[str, Any]:
            eff_tok = fresh_tok if (reused is not False) else (shared + fresh_tok)
            per_job_s = (eff_tok / cold_rate) + gen_s
            per_job_if_reused_s = (fresh_tok / cold_rate) + gen_s
            return {
                "avg_fresh_tokens": fresh_tok,
                "per_job_s": per_job_s,
                "per_job_if_reused_s": per_job_if_reused_s,
                "counts": {n: warmup_s + (n * per_job_s) for n in counts},
            }

        variants_out: Dict[str, Dict[str, Any]] = {}
        for var_name in ("clean", "messy"):
            avg_f = reuse.get(f"{var_name}_avg_fresh_tokens")
            if avg_f is not None:
                variants_out[var_name] = _estimate_for_fresh(float(avg_f))

        return {
            "warmup_seconds": warmup_s,
            "cold_rate_tok_s": cold_rate,
            "gen_rate_tok_s": gen_rate,
            "avg_gen_seconds": gen_s,
            "prefix_reused": reused,
            "variants": variants_out,
            "fresh_1000_per_job_s": (1000.0 / cold_rate) + gen_s,
            "fresh_1500_per_job_s": (1500.0 / cold_rate) + gen_s,
            "fresh_1000_no_reuse_per_job_s": ((shared + 1000.0) / cold_rate) + gen_s,
            "fresh_1500_no_reuse_per_job_s": ((shared + 1500.0) / cold_rate) + gen_s,
        }

    @property
    def failure_reason_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for reason in self.failed_reasons.values():
            counts[reason] = counts.get(reason, 0) + 1
        return counts

    def timing_breakdown(self) -> Dict[str, Optional[float]]:
        """
        Return wall-time breakdown across uncached jobs where per-job parts sum
        exactly to `avg_time_per_job_s`:
        prompt_eval_per_job + gen_eval_per_job + load_per_job + unaccounted_per_job == avg_time_per_job_s,
        and unaccounted = preload_unload + retries + failed_call + other.
        """
        denom = self._timing_denom
        uncached_n = float(self.uncached_job_count)
        cached_n = float(self.cached_job_count)
        if denom <= 0:
            return {
                "denom": 0.0,
                "uncached_count": uncached_n,
                "cached_count": cached_n,
                "avg_time_per_job_s": 0.0,
                "uncached_avg_time_per_job_s": None,
                "prompt_eval_per_job_s": 0.0,
                "gen_eval_per_job_s": 0.0,
                "load_per_job_s": 0.0,
                "unaccounted_per_job_s": 0.0,
                "unaccounted_total_s": 0.0,
                "preload_unload_total_s": 0.0,
                "preload_unload_per_job_s": 0.0,
                "retries_total_s": 0.0,
                "retries_per_job_s": 0.0,
                "failed_call_total_s": 0.0,
                "failed_call_per_job_s": 0.0,
                "other_total_s": 0.0,
                "other_per_job_s": 0.0,
                "one_time_load_swap_s": self.one_time_load_swap_seconds,
                "steady_state_avg_s": None,
                "steady_state_sample_count": 0,
                "warmup_seconds": self.warmup_seconds,
                "warmup_prompt_tokens": self.warmup_prompt_tokens,
                "warmup_prompt_eval_seconds": self.warmup_prompt_eval_seconds,
                "warmup_load_seconds": self.warmup_load_seconds,
                "warmup_cold_prompt_tok_s": self.warmup_cold_prompt_tok_s,
            }

        total_prompt = sum(self.prompt_eval_seconds_samples)
        total_gen = sum(self.gen_eval_seconds_samples)
        total_load = sum(self.load_seconds_samples)
        api_total = total_prompt + total_gen + total_load

        eff_total = self.uncached_total_time_s
        unaccounted_total = eff_total - api_total
        if -1e-9 < unaccounted_total < 0.0:
            unaccounted_total = 0.0

        preload_unload_total = self.swap_unload_seconds_total
        retries_total = self.retry_seconds_total
        failed_call_total = self.failed_call_seconds_total
        other_total = unaccounted_total - (preload_unload_total + retries_total + failed_call_total)
        if -1e-9 < other_total < 0.0:
            other_total = 0.0

        d = float(denom)
        avg_uncached = eff_total / d
        return {
            "denom": d,
            "uncached_count": uncached_n,
            "cached_count": cached_n,
            "avg_time_per_job_s": avg_uncached,
            "uncached_avg_time_per_job_s": avg_uncached,
            "prompt_eval_per_job_s": total_prompt / d,
            "gen_eval_per_job_s": total_gen / d,
            "load_per_job_s": total_load / d,
            "unaccounted_per_job_s": unaccounted_total / d,
            "unaccounted_total_s": unaccounted_total,
            "preload_unload_total_s": preload_unload_total,
            "preload_unload_per_job_s": preload_unload_total / d,
            "retries_total_s": retries_total,
            "retries_per_job_s": retries_total / d,
            "failed_call_total_s": failed_call_total,
            "failed_call_per_job_s": failed_call_total / d,
            "other_total_s": other_total,
            "other_per_job_s": other_total / d,
            "one_time_load_swap_s": self.one_time_load_swap_seconds,
            "steady_state_avg_s": self.steady_state_avg_seconds,
            "steady_state_sample_count": self.steady_state_sample_count,
            "warmup_seconds": self.warmup_seconds,
            "warmup_prompt_tokens": self.warmup_prompt_tokens,
            "warmup_prompt_eval_seconds": self.warmup_prompt_eval_seconds,
            "warmup_load_seconds": self.warmup_load_seconds,
            "warmup_cold_prompt_tok_s": self.warmup_cold_prompt_tok_s,
        }

    @property
    def first_job_prompt_tokens(self) -> Optional[float]:
        if not self.prompt_tokens_samples:
            return None
        return float(self.prompt_tokens_samples[0])

    @property
    def later_jobs_avg_prompt_tokens(self) -> Optional[float]:
        if len(self.prompt_tokens_samples) <= 1:
            return None
        later = self.prompt_tokens_samples[1:]
        return sum(later) / len(later)

    @property
    def first_job_prompt_eval_seconds(self) -> Optional[float]:
        """Prompt-processing duration (seconds) for the first uncached successful call."""
        non_cached = [t for t in self.job_timings if not t.cached and not t.failed]
        if non_cached and any(t.prompt_eval_seconds > 0 for t in non_cached):
            return float(non_cached[0].prompt_eval_seconds)
        if self.prompt_eval_seconds_samples:
            return float(self.prompt_eval_seconds_samples[0])
        return None

    @property
    def later_jobs_avg_prompt_eval_seconds(self) -> Optional[float]:
        """Average prompt-processing duration (seconds) across uncached jobs after the first."""
        non_cached = [t for t in self.job_timings if not t.cached and not t.failed]
        if len(non_cached) >= 2 and any(t.prompt_eval_seconds > 0 for t in non_cached):
            later = [t.prompt_eval_seconds for t in non_cached[1:]]
            return sum(later) / len(later)
        if len(self.prompt_eval_seconds_samples) >= 2:
            later = self.prompt_eval_seconds_samples[1:]
            return sum(later) / len(later)
        return None

    def estimated_times_for_jobs(
        self, counts: Tuple[int, ...] = (5, 10, 30)
    ) -> Optional[Dict[int, Dict[str, float]]]:
        """
        Estimate runtime for N jobs as:
          one-time model load + one cold first job + (N - 1) warm jobs.
        Returns None when no uncached successful timing samples exist.
        """
        non_cached = [t for t in self.job_timings if not t.cached and not t.failed]
        if not non_cached:
            return None

        first = non_cached[0]
        load_s = (
            float(self.one_time_load_swap_seconds)
            if self.one_time_load_swap_seconds is not None
            else float(first.load_seconds)
        )
        if first.wall_seconds > 0:
            cold_first_job_s = max(0.0, float(first.wall_seconds) - float(first.load_seconds))
        else:
            cold_first_job_s = float(first.prompt_eval_seconds + first.gen_eval_seconds)

        if len(non_cached) >= 2:
            later = [float(t.wall_seconds) for t in non_cached[1:]]
            warm_job_s = sum(later) / len(later)
        else:
            warm_job_s = cold_first_job_s

        estimates: Dict[int, Dict[str, float]] = {}
        for n in counts:
            warm_jobs_total_s = max(0, n - 1) * warm_job_s
            estimates[n] = {
                "load_s": load_s,
                "cold_first_job_s": cold_first_job_s,
                "warm_job_s": warm_job_s,
                "warm_jobs_total_s": warm_jobs_total_s,
                "total_s": load_s + cold_first_job_s + warm_jobs_total_s,
            }
        return estimates

    def score_distribution(self) -> Optional[Tuple[int, float, int]]:
        scores = [r.score for r in self.results.values()]
        if not scores:
            return None
        return min(scores), float(statistics.median(scores)), max(scores)


@dataclass
class PairwiseComparison:
    """Pairwise agreement statistics between two models."""

    model_a: str
    model_b: str
    common_count: int
    spearman_rho: Optional[float]
    mean_abs_diff: Optional[float]
    top_k: int
    top_k_overlap: int


def compute_top_k_ids(jobs: List[Job], results: Dict[str, ScoreResult], k: int = 5) -> List[str]:
    """Return top k job IDs sorted descending by (score, embedding_score, job.id)."""
    scored_jobs = [j for j in jobs if j.id in results]
    scored_jobs.sort(
        key=lambda j: (
            results[j.id].score,
            j.embedding_score if j.embedding_score is not None else -1.0,
            j.id,
        ),
        reverse=True,
    )
    return [j.id for j in scored_jobs[:k]]


def compute_pairwise_comparisons(
    jobs: List[Job],
    model_stats: List[ModelRunStats],
    top_k: int = 5,
) -> List[PairwiseComparison]:
    """Compute pairwise Spearman correlation, MAE, and top-k overlap."""
    comparisons: List[PairwiseComparison] = []
    for i in range(len(model_stats)):
        for j in range(i + 1, len(model_stats)):
            a = model_stats[i]
            b = model_stats[j]
            common_ids = [job.id for job in jobs if job.id in a.results and job.id in b.results]
            if common_ids:
                scores_a = [float(a.results[jid].score) for jid in common_ids]
                scores_b = [float(b.results[jid].score) for jid in common_ids]
                rho = spearman_correlation(scores_a, scores_b)
                mae = sum(abs(x - y) for x, y in zip(scores_a, scores_b)) / len(common_ids)
            else:
                rho = None
                mae = None

            k_eff = min(top_k, len(jobs))
            top_a = set(compute_top_k_ids(jobs, a.results, k=k_eff))
            top_b = set(compute_top_k_ids(jobs, b.results, k=k_eff))
            overlap = len(top_a & top_b)

            comparisons.append(
                PairwiseComparison(
                    model_a=a.model,
                    model_b=b.model,
                    common_count=len(common_ids),
                    spearman_rho=rho,
                    mean_abs_diff=mae,
                    top_k=k_eff,
                    top_k_overlap=overlap,
                )
            )
    return comparisons


def rank_disagreements(
    jobs: List[Job],
    model_stats: List[ModelRunStats],
    limit: int = 5,
) -> List[Tuple[Job, int]]:
    """Return top `limit` jobs with the largest score spread across models."""
    items: List[Tuple[Job, int]] = []
    for job in jobs:
        scores = [ms.results[job.id].score for ms in model_stats if job.id in ms.results]
        if len(scores) >= 2:
            spread = max(scores) - min(scores)
            items.append((job, spread))

    items.sort(key=lambda pair: (pair[1], pair[0].id), reverse=True)
    return items[:limit]


def compute_label_agreement(
    jobs: List[Job],
    stats: ModelRunStats,
    labels: Dict[str, str],
) -> Dict[str, Any]:
    """Compute per-label average scores and how often 'good' jobs land in the top half."""
    by_label: Dict[str, List[int]] = {lbl: [] for lbl in VALID_LABELS}
    for job in jobs:
        lbl = labels.get(job.id)
        if lbl in by_label and job.id in stats.results:
            by_label[lbl].append(stats.results[job.id].score)

    avg_by_label: Dict[str, Optional[float]] = {
        lbl: (sum(vals) / len(vals) if vals else None)
        for lbl, vals in by_label.items()
    }

    scored_jobs = [j for j in jobs if j.id in stats.results]
    scored_jobs.sort(
        key=lambda j: (
            stats.results[j.id].score,
            j.embedding_score if j.embedding_score is not None else -1.0,
            j.id,
        ),
        reverse=True,
    )
    top_half_count = (len(scored_jobs) + 1) // 2 if scored_jobs else 0
    top_half_ids = {j.id for j in scored_jobs[:top_half_count]}

    good_jobs_in_batch = [j.id for j in jobs if labels.get(j.id) == "good"]
    good_in_top_half = sum(1 for jid in good_jobs_in_batch if jid in top_half_ids)

    return {
        "avg_by_label": avg_by_label,
        "good_total": len(good_jobs_in_batch),
        "good_in_top_half": good_in_top_half,
        "good_top_half_rate": (
            good_in_top_half / len(good_jobs_in_batch) if good_jobs_in_batch else None
        ),
    }


def estimate_comparison_seconds(
    models: List[str],
    num_jobs: int,
    db: Optional[Database],
) -> Tuple[Optional[float], Dict[str, Optional[float]]]:
    """
    Estimate total comparison runtime using check-speed measurements if stored in SQLite.
    Returns (total_seconds_or_none, per_model_seconds_per_job).
    """
    per_model: Dict[str, Optional[float]] = {}
    for m in models:
        rec = db.get_model_speed(m) if db else None
        per_model[m] = rec["seconds_per_job"] if rec else None

    known = [v for v in per_model.values() if v is not None]
    if not known:
        return None, per_model
    avg_known = sum(known) / len(known)
    total = sum((v if v is not None else avg_known) * num_jobs for v in per_model.values())
    return total, per_model


def run_model_comparison(
    models: List[str],
    jobs: List[Job],
    profile: CVProfile,
    config: AppConfig,
    db: Optional[Database] = None,
    *,
    timeout_override: Optional[float] = None,
    omit_explanations: Optional[bool] = None,
    lifecycle: Optional[ModelLifecycleManager] = None,
    transport: Optional[httpx.BaseTransport] = None,
    provider_factory: Optional[Callable[[str], BaseLLMProvider]] = None,
    clock: Callable[[], float] = time.monotonic,
    is_tty: Optional[bool] = None,
) -> List[ModelRunStats]:
    """
    Score every job with each model sequentially using ModelLifecycleManager.
    Results use the normal SQLite score cache so interrupted runs resume cleanly.
    """
    mgr = lifecycle or ModelLifecycleManager(transport=transport, clock=clock)
    all_stats: List[ModelRunStats] = []
    eff_config = config
    if timeout_override is not None and float(timeout_override) > float(config.llm.warmup_timeout_seconds):
        eff_config = config.model_copy(
            update={
                "llm": config.llm.model_copy(
                    update={"warmup_timeout_seconds": float(timeout_override)}
                )
            }
        )
    base_score_cfg = eff_config.llm.get_step_config("score")

    try:
        for model_name in models:
            stats = ModelRunStats(model=model_name)
            if provider_factory is not None:
                provider = provider_factory(model_name)
                if omit_explanations is not None:
                    provider.omit_explanations = bool(omit_explanations)
                    upd_cfg = provider.step_config.model_copy(
                        update={"omit_explanations": bool(omit_explanations)}
                    )
                    provider.step_config = upd_cfg
                    provider.settings_hash = compute_settings_hash(upd_cfg)
            else:
                updates: Dict[str, Any] = {"model": model_name}
                if timeout_override is not None:
                    updates["timeout_seconds"] = float(timeout_override)
                if omit_explanations is not None:
                    updates["omit_explanations"] = bool(omit_explanations)
                step_cfg = base_score_cfg.model_copy(update=updates)
                provider = get_llm_provider(
                    eff_config,
                    db,
                    step="score",
                    step_config=step_cfg,
                    lifecycle=mgr,
                    transport=transport,
                    clock=clock,
                )

            seen_prompts: List[str] = []

            if provider.needs_warmup(profile, jobs):
                warmup_s = provider.warmup_for_scoring(
                    profile,
                    is_tty=is_tty,
                    clock=clock,
                )
                stats.swap_unload_seconds_total += mgr.consume_unload_seconds()
                if warmup_s is not None:
                    stats.warmup_seconds = warmup_s
                wm = getattr(provider, "last_warmup_metrics", None)
                if wm is not None:
                    stats.warmup_prompt_tokens = int(getattr(wm, "prompt_tokens", 0) or 0)
                    stats.warmup_prompt_eval_seconds = float(getattr(wm, "prompt_eval_seconds", 0.0) or 0.0)
                    stats.warmup_load_seconds = float(getattr(wm, "load_seconds", 0.0) or 0.0)

            with LLMProgressTracker(
                model_name=model_name,
                total_jobs=len(jobs),
                description="Comparing",
                is_tty=is_tty,
                clock=clock,
            ) as tracker:
                provider.progress_tracker = tracker

                for idx, job in enumerate(jobs, 1):
                    tracker.start_job(idx)
                    call_start = clock()
                    try:
                        res = provider.score(profile, job)
                        elapsed = max(0.0, clock() - call_start)
                        stats.results[job.id] = res
                        stats.dropped_skills_count += res.dropped_skills_count
                        if getattr(res, "deal_breaker_verified", False) is True:
                            stats.verified_deal_breakers += 1
                        if getattr(res, "unverified_deal_breaker", False) is True:
                            stats.unverified_deal_breakers += 1
                        if getattr(res, "safety_limit_hit", False) is True:
                            stats.safety_limit_hits += 1
                            sf_list = list(
                                getattr(res, "safety_limit_fields", [])
                                or getattr(provider, "last_safety_limit_fields", [])
                                or []
                            )
                            for sf in sf_list:
                                stats.safety_limit_field_counts[sf] = stats.safety_limit_field_counts.get(sf, 0) + 1

                        db_flag_info = getattr(provider, "last_deal_breaker_flag", None)
                        if isinstance(db_flag_info, dict):
                            stats.deal_breaker_flags[job.id] = db_flag_info
                            if getattr(res, "unverified_deal_breaker", False) is True:
                                stats.unverified_deal_breaker_quotes[job.id] = str(
                                    db_flag_info.get("raw_quote", "") or ""
                                ).strip()

                        raw_out = getattr(provider, "last_raw_output", None)
                        if isinstance(raw_out, dict):
                            stats.raw_outputs[job.id] = raw_out
                            if getattr(res, "unverified_deal_breaker", False) is True and job.id not in stats.unverified_deal_breaker_quotes:
                                stats.unverified_deal_breaker_quotes[job.id] = str(
                                    raw_out.get("deal_breaker_quote", "") or ""
                                ).strip()

                        last_prompt = getattr(provider, "last_prompt", None)
                        if isinstance(last_prompt, str) and last_prompt:
                            seen_prompts.append(last_prompt)

                        retry_s = float(getattr(provider, "last_retry_seconds", 0.0) or 0.0)
                        swap_s = float(getattr(provider, "last_swap_unload_seconds", 0.0) or 0.0)
                        stats.retry_seconds_total += retry_s
                        stats.swap_unload_seconds_total += swap_s

                        metrics = getattr(provider, "last_metrics", None)
                        if metrics is not None:
                            stats.uncached_calls += 1
                            wall_s = max(elapsed, metrics.elapsed_seconds) if (retry_s == 0.0 and swap_s == 0.0) else elapsed
                            stats.total_time_s += wall_s
                            if metrics.prompt_tok_s > 0:
                                stats.prompt_tok_s_samples.append(metrics.prompt_tok_s)
                            if metrics.gen_tok_s > 0:
                                stats.gen_tok_s_samples.append(metrics.gen_tok_s)
                            if metrics.prompt_tokens > 0:
                                stats.prompt_tokens_samples.append(metrics.prompt_tokens)
                            if metrics.gen_tokens > 0:
                                stats.gen_tokens_samples.append(metrics.gen_tokens)
                            p_eval = float(getattr(metrics, "prompt_eval_seconds", 0.0) or 0.0)
                            g_eval = float(getattr(metrics, "gen_eval_seconds", 0.0) or 0.0)
                            l_eval = float(getattr(metrics, "load_seconds", 0.0) or 0.0)
                            if p_eval > 0:
                                stats.prompt_eval_seconds_samples.append(p_eval)
                            if g_eval > 0:
                                stats.gen_eval_seconds_samples.append(g_eval)
                            stats.load_seconds_samples.append(l_eval)
                            stats.job_timings.append(
                                JobTimingEntry(
                                    job_id=job.id,
                                    cached=False,
                                    load_seconds=l_eval,
                                    prompt_eval_seconds=p_eval,
                                    gen_eval_seconds=g_eval,
                                    wall_seconds=wall_s,
                                    retry_seconds=retry_s,
                                    swap_unload_seconds=swap_s,
                                    failed=False,
                                    prompt_tokens=int(getattr(metrics, "prompt_tokens", 0) or 0),
                                    gen_tokens=int(getattr(metrics, "gen_tokens", 0) or 0),
                                )
                            )
                        else:
                            stats.cached_hits += 1
                            stats.total_time_s += elapsed
                            stats.job_timings.append(
                                JobTimingEntry(
                                    job_id=job.id,
                                    cached=True,
                                    load_seconds=0.0,
                                    prompt_eval_seconds=0.0,
                                    gen_eval_seconds=0.0,
                                    wall_seconds=elapsed,
                                    failed=False,
                                )
                            )
                    except Exception as exc:
                        elapsed = max(0.0, clock() - call_start)
                        stats.total_time_s += elapsed
                        stats.failed_count += 1
                        swap_s = float(getattr(provider, "last_swap_unload_seconds", 0.0) or 0.0)
                        swap_s += mgr.consume_unload_seconds()
                        stats.swap_unload_seconds_total += swap_s
                        stats.failed_call_seconds_total += max(0.0, elapsed - swap_s)

                        reason = classify_failure_reason(
                            exc,
                            truncated=bool(getattr(provider, "last_call_truncated", False)),
                        )
                        stats.failed_reasons[job.id] = reason
                        stats.job_timings.append(
                            JobTimingEntry(
                                job_id=job.id,
                                cached=False,
                                load_seconds=0.0,
                                prompt_eval_seconds=0.0,
                                gen_eval_seconds=0.0,
                                wall_seconds=elapsed,
                                swap_unload_seconds=swap_s,
                                failed=True,
                                failure_reason=reason,
                            )
                        )
                        logger.error(
                            "Compare scoring failed for model=%s job=%s reason=%s (%s): %s",
                            model_name,
                            job.id,
                            reason,
                            type(exc).__name__,
                            exc,
                        )
                    finally:
                        tracker.finish_job()

            if seen_prompts:
                stats.prompt_sections_order = extract_prompt_section_order(seen_prompts[0])
                if len(seen_prompts) >= 2:
                    stats.consecutive_shared_prefix_chars = [
                        shared_prefix_length(seen_prompts[i - 1], seen_prompts[i])
                        for i in range(1, len(seen_prompts))
                    ]
                    stats.common_prefix_all_chars = len(os.path.commonprefix(seen_prompts))

            if stats.uncached_calls > 0 and isinstance(provider, OllamaProvider):
                ps_info = get_ollama_running_model_info(
                    provider.host,
                    provider.model_name,
                    transport=provider.transport,
                )
                if ps_info is not None:
                    stats.model_size_bytes, stats.model_vram_bytes = ps_info

            if stats.unverified_deal_breakers > 0:
                logger.warning(
                    "Model '%s': unverified_deal_breaker=%d (ignored unverified flags).",
                    model_name,
                    stats.unverified_deal_breakers,
                )
            all_stats.append(stats)
    finally:
        if config.llm.unload_after_run:
            mgr.unload_all()

    return all_stats


def generate_compare_report(
    jobs: List[Job],
    model_stats: List[ModelRunStats],
    profile: CVProfile,
    *,
    labels: Optional[Dict[str, str]] = None,
    output_dir: str | Path = "output",
    timestamp: Optional[datetime] = None,
) -> Path:
    """Write model comparison report to output/compare-<timestamp>.md (no descriptions)."""
    now = timestamp or datetime.now(timezone.utc)
    ts_str = now.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_file = out_dir / f"compare-{ts_str}.md"

    lines: List[str] = []
    lines.append("# Model Comparison Report")
    lines.append("")
    lines.append(f"- **Run Date**: {now.strftime('%Y-%m-%d %H:%M:%S UTC')}")
    lines.append(f"- **Jobs Evaluated**: {len(jobs)}")
    lines.append(f"- **Models Compared**: {', '.join(escape_markdown(ms.model) for ms in model_stats)}")
    lines.append(f"- **Profile Hash**: `{profile.get_hash()}`")
    lines.append("")
    lines.append(
        "> **Note:** Agreement between models does not prove correctness; "
        "labels (`--labels`) are the only ground truth."
    )
    lines.append("")

    # 1. Per-model summary
    lines.append("## Per-Model Summary")
    lines.append("")
    lines.append(
        "| Model | Total Time (s) | Avg Time/Job (s) | Cold prompt s (first job) | "
        "Warm prompt s (later jobs, avg) | Gen tok/s | Invalid/Failed | Dropped Skills | Score (Min / Median / Max) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for ms in model_stats:
        cold_ps = (
            f"{ms.first_job_prompt_eval_seconds:.3f}"
            if ms.first_job_prompt_eval_seconds is not None
            else ("cached" if ms.cached_hits > 0 and ms.uncached_calls == 0 else "N/A")
        )
        warm_ps = (
            f"{ms.later_jobs_avg_prompt_eval_seconds:.3f}"
            if ms.later_jobs_avg_prompt_eval_seconds is not None
            else "N/A"
        )
        gtok = f"{ms.avg_gen_tok_s:.1f}" if ms.avg_gen_tok_s is not None else "cached"
        dist = ms.score_distribution()
        dist_str = f"{dist[0]} / {dist[1]:.1f} / {dist[2]}" if dist is not None else "N/A"
        lines.append(
            f"| {escape_markdown(ms.model)} | {ms.total_time_s:.2f} | {ms.avg_time_per_job_s:.2f} | "
            f"{cold_ps} | {warm_ps} | {gtok} | {ms.failed_count} | {ms.dropped_skills_count} | {dist_str} |"
        )
    lines.append("")
    lines.append(
        "> **Note:** The server reports the full prompt token count even when text is reused, "
        "and prefix reuse is judged by the first-versus-later prompt-processing seconds."
    )
    lines.append("")
    est_rows = [(ms, ms.estimated_times_for_jobs((5, 10, 30))) for ms in model_stats]
    if any(est is not None for _, est in est_rows):
        for ms, est in est_rows:
            if est is None:
                continue
            parts = [
                f"**{n} jobs**: `{est[n]['total_s']:.1f}s` "
                f"(load `{est[n]['load_s']:.1f}s` + cold first job `{est[n]['cold_first_job_s']:.1f}s` "
                f"+ {n - 1} warm jobs `{est[n]['warm_jobs_total_s']:.1f}s`)"
                for n in (5, 10, 30)
            ]
            lines.append(
                f"- **Estimated time for N jobs ({escape_markdown(ms.model)})**: " + " | ".join(parts)
            )
        lines.append("")

    # 2. Pairwise comparisons
    comparisons = compute_pairwise_comparisons(jobs, model_stats, top_k=5)
    if comparisons:
        lines.append("## Pairwise Agreement")
        lines.append("")
        lines.append("| Model A | Model B | Common Jobs | Spearman rho | Mean Abs Diff | Top-5 Overlap |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for cmp in comparisons:
            rho_str = f"{cmp.spearman_rho:.3f}" if cmp.spearman_rho is not None else "N/A"
            mae_str = f"{cmp.mean_abs_diff:.2f}" if cmp.mean_abs_diff is not None else "N/A"
            lines.append(
                f"| {escape_markdown(cmp.model_a)} | {escape_markdown(cmp.model_b)} | "
                f"{cmp.common_count} | {rho_str} | {mae_str} | {cmp.top_k_overlap}/{cmp.top_k} |"
            )
        lines.append("")

    # 3. Labels agreement (if provided)
    if labels:
        used_labels = {j.id: labels[j.id] for j in jobs if j.id in labels}
        lbl_summary = summarize_labels(used_labels)
        counts = lbl_summary["counts"]

        lines.append("## Agreement with Human Labels")
        lines.append("")
        lines.append(
            f"- **Labels used**: {lbl_summary['total']} "
            f"(good: {counts['good']}, maybe: {counts['maybe']}, bad: {counts['bad']})"
        )
        lines.append("")
        lines.append("> Labels are the only ground truth.")
        lines.append("")

        if lbl_summary["total"] < 5 or lbl_summary["distinct"] < 2:
            lines.append("not enough labels for a meaningful comparison")
            lines.append("")
        else:
            lines.append("| Model | Avg `good` | Avg `maybe` | Avg `bad` | `good` in Top Half |")
            lines.append("|---|---:|---:|---:|---:|")
            for ms in model_stats:
                agr = compute_label_agreement(jobs, ms, used_labels)
                avg_lbl = agr["avg_by_label"]
                g_str = f"{avg_lbl['good']:.1f}" if avg_lbl["good"] is not None else "N/A"
                m_str = f"{avg_lbl['maybe']:.1f}" if avg_lbl["maybe"] is not None else "N/A"
                b_str = f"{avg_lbl['bad']:.1f}" if avg_lbl["bad"] is not None else "N/A"
                rate = agr["good_top_half_rate"]
                rate_str = (
                    f"{agr['good_in_top_half']}/{agr['good_total']} ({rate * 100:.0f}%)"
                    if rate is not None
                    else "N/A"
                )
                lines.append(
                    f"| {escape_markdown(ms.model)} | {g_str} | {m_str} | {b_str} | {rate_str} |"
                )
            lines.append("")

    # 4. Top 5 largest disagreements (title, company, link, job ID, each model's score and reason; NO descriptions)
    disagreements = rank_disagreements(jobs, model_stats, limit=5)
    lines.append("## Top 5 Disagreements")
    lines.append("")
    if not disagreements:
        lines.append("*No multi-model score disagreements to display.*")
        lines.append("")
    else:
        for idx, (job, spread) in enumerate(disagreements, 1):
            esc_title = escape_markdown(job.title)
            esc_company = escape_markdown(job.company)
            safe_id = job.id.replace("`", "")
            lines.append(f"### {idx}. {esc_title} - {esc_company} (spread: {spread})")
            lines.append(f"- **Link**: [{esc_title}]({job.url}) (ID: `{safe_id}`)")
            for ms in model_stats:
                res = ms.results.get(job.id)
                if res is not None:
                    lines.append(
                        f"- **{escape_markdown(ms.model)}**: {res.score}/100 — "
                        f"{escape_markdown(res.reason)}"
                    )
                else:
                    lines.append(f"- **{escape_markdown(ms.model)}**: Failed / Unscored")
            lines.append("")

    report_file.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Comparison report written to %s", report_file)
    return report_file
