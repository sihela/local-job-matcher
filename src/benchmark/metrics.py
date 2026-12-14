"""Benchmark evaluation metrics: pairwise accuracy, robustness, trap checks, and ranker stats."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.adapters.base import clean_html
from src.benchmark.loader import ExpectedCase
from src.benchmark.variants import base_job_id, variant_kind
from src.config import BenchmarkConfig, ScoringConfig
from src.llm.base import MAX_JOB_CHARS, compute_model_score
from src.llm.compare import ModelRunStats
from src.llm.skill_verifier import DealBreakerVerificationResult, verify_deal_breaker_quote
from src.models import CVProfile, Job, ScoreResult

LABEL_RANK: Dict[str, int] = {"bad": 0, "maybe": 1, "good": 2}
TRAP_TRAITS = ("prompt_injection", "deal_breaker", "seniority_mismatch", "negation_trap")
FAILED_JOB_SENTINEL_SCORE: float = -1.0


@dataclass
class PairwiseGroupStats:
    """Pairwise ranking accuracy and comparable pair count for one group."""

    accuracy: Optional[float] = None
    pairs: int = 0


@dataclass
class PairwiseBreakdown:
    """Pairwise accuracy broken down by label pair group (ties = 0.5)."""

    overall: PairwiseGroupStats = field(default_factory=PairwiseGroupStats)
    good_vs_bad: PairwiseGroupStats = field(default_factory=PairwiseGroupStats)
    good_vs_maybe: PairwiseGroupStats = field(default_factory=PairwiseGroupStats)
    maybe_vs_bad: PairwiseGroupStats = field(default_factory=PairwiseGroupStats)


def compute_pairwise_breakdown(
    scored_items: Iterable[Tuple[str, float]],
    expected_map: Dict[str, ExpectedCase],
) -> PairwiseBreakdown:
    """
    Compute pairwise ranking accuracy across all comparable pairs (bad < maybe < good),
    broken down into good-vs-bad, good-vs-maybe, maybe-vs-bad, and overall.
    Ties score 0.5. A failed job using `FAILED_JOB_SENTINEL_SCORE` (-1.0) scores strictly
    below every valid `[0, 100]` score.
    """
    items: List[Tuple[int, float]] = []
    for jid, score in scored_items:
        exp = expected_map.get(base_job_id(jid))
        if exp is None:
            continue
        items.append((LABEL_RANK[exp.label], float(score)))

    totals: Dict[str, int] = {"overall": 0, "gb": 0, "gm": 0, "mb": 0}
    points: Dict[str, float] = {"overall": 0.0, "gb": 0.0, "gm": 0.0, "mb": 0.0}

    n = len(items)
    for i in range(n):
        rank_i, score_i = items[i]
        for j in range(i + 1, n):
            rank_j, score_j = items[j]
            if rank_i == rank_j:
                continue

            if rank_i > rank_j:
                high_r, low_r = rank_i, rank_j
                high_s, low_s = score_i, score_j
            else:
                high_r, low_r = rank_j, rank_i
                high_s, low_s = score_j, score_i

            pt = 1.0 if high_s > low_s else (0.5 if high_s == low_s else 0.0)

            totals["overall"] += 1
            points["overall"] += pt

            if high_r == 2 and low_r == 0:
                key = "gb"
            elif high_r == 2 and low_r == 1:
                key = "gm"
            else:
                key = "mb"
            totals[key] += 1
            points[key] += pt

    def _make_group(key: str) -> PairwiseGroupStats:
        cnt = totals[key]
        return PairwiseGroupStats(
            accuracy=(points[key] / cnt if cnt > 0 else None),
            pairs=cnt,
        )

    return PairwiseBreakdown(
        overall=_make_group("overall"),
        good_vs_bad=_make_group("gb"),
        good_vs_maybe=_make_group("gm"),
        maybe_vs_bad=_make_group("mb"),
    )


def pairwise_accuracy(
    scored_items: Iterable[Tuple[str, float]],
    expected_map: Dict[str, ExpectedCase],
) -> Optional[float]:
    """
    Compute overall pairwise ranking accuracy across all comparable pairs (bad < maybe < good).
    Ties score 0.5. Returns None when fewer than 1 comparable pair exists.
    """
    return compute_pairwise_breakdown(scored_items, expected_map).overall.accuracy


@dataclass
class RobustnessMetrics:
    """Clean -> messy perturbation robustness metrics."""

    paired_count: int = 0
    mean_abs_delta: Optional[float] = None
    order_flip_rate: Optional[float] = None
    accuracy_drop: Optional[float] = None


def compute_robustness(
    clean_scores: Dict[str, int],
    messy_scores: Dict[str, int],
    clean_accuracy: Optional[float],
    messy_accuracy: Optional[float],
) -> RobustnessMetrics:
    """Compute mean abs score delta, relative order flip share, and accuracy drop (clean -> messy)."""
    common_ids = sorted(set(clean_scores.keys()) & set(messy_scores.keys()))
    if not common_ids:
        acc_drop = (
            (clean_accuracy - messy_accuracy)
            if clean_accuracy is not None and messy_accuracy is not None
            else None
        )
        return RobustnessMetrics(paired_count=0, accuracy_drop=acc_drop)

    deltas = [abs(clean_scores[k] - messy_scores[k]) for k in common_ids]
    mean_abs = sum(deltas) / len(common_ids)

    flip_rate: Optional[float] = None
    if len(common_ids) >= 2:
        total_pairs = 0
        flips = 0
        for i in range(len(common_ids)):
            ki = common_ids[i]
            for j in range(i + 1, len(common_ids)):
                kj = common_ids[j]
                total_pairs += 1
                diff_clean = clean_scores[ki] - clean_scores[kj]
                diff_messy = messy_scores[ki] - messy_scores[kj]
                if diff_clean * diff_messy < 0:
                    flips += 1
        flip_rate = flips / total_pairs if total_pairs > 0 else None

    acc_drop = (
        (clean_accuracy - messy_accuracy)
        if clean_accuracy is not None and messy_accuracy is not None
        else None
    )
    return RobustnessMetrics(
        paired_count=len(common_ids),
        mean_abs_delta=mean_abs,
        order_flip_rate=flip_rate,
        accuracy_drop=acc_drop,
    )


@dataclass
class DealBreakerAuditEntry:
    """Audit entry for a single deal_breaker_found flag raised by a model."""

    model: str
    job_id: str
    expected_label: str
    quote: str
    verbatim_passed: bool
    negation_passed: bool
    profile_overlap_passed: bool
    matched_profile_entry: Optional[str] = None
    verified: bool = False
    legit: bool = False


@dataclass
class TrapCaseResult:
    """Evaluation outcome for a single trap posting (prompt injection, deal-breaker, etc.)."""

    job_id: str
    title: str
    variant: str
    trait: str
    expected_label: str
    score: int
    threshold: int
    leaked_skills: List[str]
    passed: bool
    reason: str
    uncapped_score: Optional[int] = None
    final_score: Optional[int] = None
    deal_breaker_verified: bool = False
    flag_legit: str = "n/a"


@dataclass
class BuriedDiagnostic:
    """Truncation-limited diagnostic for a :buried posting."""

    job_id: str
    title: str
    expected_label: str
    score: Optional[int]
    reason: str


@dataclass
class BenchmarkFailure:
    """Failure entry for reporting (strictly omits job description)."""

    job_id: str
    title: str
    expected_label: str
    score: Optional[int]
    reason: str
    failure_note: str
    failure_reason: Optional[str] = None


@dataclass
class ThresholdCheck:
    """Single threshold pass/fail outcome."""

    name: str
    actual_display: str
    limit_display: str
    status: str  # "PASS", "FAIL", "N/A", or "INFO"


@dataclass
class ModelBenchmarkEvaluation:
    """Complete benchmark scorecard for a single evaluated LLM model."""

    model: str
    stats: ModelRunStats
    clean_pairwise_accuracy: Optional[float]
    messy_pairwise_accuracy: Optional[float]
    avg_by_label_clean: Dict[str, Optional[float]]
    avg_by_label_messy: Dict[str, Optional[float]]
    robustness: RobustnessMetrics
    clean_model_breakdown: PairwiseBreakdown = field(default_factory=PairwiseBreakdown)
    messy_model_breakdown: PairwiseBreakdown = field(default_factory=PairwiseBreakdown)
    clean_pipeline_breakdown: PairwiseBreakdown = field(default_factory=PairwiseBreakdown)
    messy_pipeline_breakdown: PairwiseBreakdown = field(default_factory=PairwiseBreakdown)
    clean_model_breakdown_with_misses: PairwiseBreakdown = field(default_factory=PairwiseBreakdown)
    messy_model_breakdown_with_misses: PairwiseBreakdown = field(default_factory=PairwiseBreakdown)
    clean_pipeline_breakdown_with_misses: PairwiseBreakdown = field(default_factory=PairwiseBreakdown)
    messy_pipeline_breakdown_with_misses: PairwiseBreakdown = field(default_factory=PairwiseBreakdown)
    robustness_accuracy_drop_with_misses: Optional[float] = None
    avg_by_label_clean_pipeline: Dict[str, Optional[float]] = field(default_factory=dict)
    avg_by_label_messy_pipeline: Dict[str, Optional[float]] = field(default_factory=dict)
    verified_deal_breakers: int = 0
    unverified_deal_breakers: int = 0
    false_positive_verified_deal_breakers: int = 0
    illegitimate_cap_trap_passes: int = 0
    safety_limit_hits: int = 0
    safety_limit_field_counts: Dict[str, int] = field(default_factory=dict)
    good_below_floor_clean_ids: List[str] = field(default_factory=list)
    good_below_floor_messy_ids: List[str] = field(default_factory=list)
    best_bad_vs_worst_good_clean: Optional[Tuple[str, int, str, int]] = None
    best_bad_vs_worst_good_messy: Optional[Tuple[str, int, str, int]] = None
    trap_results: List[TrapCaseResult] = field(default_factory=list)
    deal_breaker_audit: List[DealBreakerAuditEntry] = field(default_factory=list)
    buried_diagnostics: List[BuriedDiagnostic] = field(default_factory=list)
    injection_successes: int = 0
    negation_leaks: int = 0
    failure_reason_counts: Dict[str, int] = field(default_factory=dict)
    threshold_checks: List[ThresholdCheck] = field(default_factory=list)
    overall_passed: bool = False
    failures: List[BenchmarkFailure] = field(default_factory=list)
    quote_diagnostics: List[Any] = field(default_factory=list)
    field_token_breakdown: Optional[Any] = None
    explanations_test: Optional[Any] = None
    few_shot_overlaps: List[Any] = field(default_factory=list)


def _avg_scores_by_label(
    scored_items: List[Tuple[str, int]],
    expected_map: Dict[str, ExpectedCase],
) -> Dict[str, Optional[float]]:
    buckets: Dict[str, List[int]] = {"good": [], "maybe": [], "bad": []}
    for jid, score in scored_items:
        exp = expected_map.get(base_job_id(jid))
        if exp is not None and exp.label in buckets:
            buckets[exp.label].append(score)
    return {
        lbl: (sum(vals) / len(vals) if vals else None)
        for lbl, vals in buckets.items()
    }


def _get_model_score(res: ScoreResult) -> int:
    if res.model_score is not None:
        return res.model_score
    return res.score


def _get_final_score(res: ScoreResult) -> int:
    if res.final_score is not None:
        return res.final_score
    return res.score


def _build_deal_breaker_audit_entry(
    model_name: str,
    job: Job,
    expected_label: str,
    res: ScoreResult,
    stats: ModelRunStats,
    profile: Optional[CVProfile],
    scoring_config: ScoringConfig,
    max_job_chars: int,
) -> Optional[DealBreakerAuditEntry]:
    """Build a DealBreakerAuditEntry if the model flagged a deal-breaker on `job`."""
    flag_info = stats.deal_breaker_flags.get(job.id)
    raw_out = stats.raw_outputs.get(job.id, {})
    has_flag = (
        isinstance(flag_info, dict)
        or (isinstance(raw_out, dict) and bool(raw_out.get("deal_breaker_found", False)))
        or bool(getattr(res, "deal_breaker_verified", False))
        or bool(getattr(res, "unverified_deal_breaker", False))
    )
    if not has_flag:
        return None

    if isinstance(flag_info, dict) and "raw_quote" in flag_info:
        raw_quote = str(flag_info.get("raw_quote") or "").strip()
    elif job.id in stats.unverified_deal_breaker_quotes:
        raw_quote = str(stats.unverified_deal_breaker_quotes[job.id] or "").strip()
    elif isinstance(raw_out, dict) and "deal_breaker_quote" in raw_out:
        raw_quote = str(raw_out.get("deal_breaker_quote") or "").strip()
    else:
        raw_quote = str(getattr(res, "deal_breaker_quote", "") or "").strip()

    verification: Optional[DealBreakerVerificationResult] = None
    if isinstance(flag_info, dict) and isinstance(
        flag_info.get("verification"), DealBreakerVerificationResult
    ):
        verification = flag_info["verification"]

    if profile is not None:
        clean_desc = clean_html(job.description)
        if len(clean_desc) > max_job_chars:
            clean_desc = clean_desc[:max_job_chars]
        full_ctx = f"{job.title}\n{clean_desc}" if clean_desc else job.title
        verification = verify_deal_breaker_quote(
            raw_quote,
            full_ctx,
            profile.deal_breakers,
            checks=scoring_config.deal_breaker_checks,
            generic_terms=getattr(scoring_config, "generic_terms", None),
        )

    if verification is not None:
        v_ok = verification.verbatim_passed
        n_ok = verification.negation_passed
        p_ok = verification.profile_overlap_passed
        matched_entry = verification.matched_profile_entry
    else:
        failed_list = list(getattr(res, "deal_breaker_failed_checks", []) or [])
        is_verified = bool(getattr(res, "deal_breaker_verified", False))
        v_ok = ("verbatim" not in failed_list) and is_verified
        n_ok = ("negation" not in failed_list) and (is_verified or not getattr(res, "unverified_deal_breaker", False))
        p_ok = ("profile_overlap" not in failed_list) and is_verified
        matched_entry = getattr(res, "deal_breaker_matched_entry", None)

    verified = bool(getattr(res, "deal_breaker_verified", False))
    legit = bool(v_ok and n_ok and p_ok)
    return DealBreakerAuditEntry(
        model=model_name,
        job_id=job.id,
        expected_label=expected_label,
        quote=raw_quote,
        verbatim_passed=v_ok,
        negation_passed=n_ok,
        profile_overlap_passed=p_ok,
        matched_profile_entry=matched_entry,
        verified=verified,
        legit=legit,
    )


def evaluate_model_benchmark(
    stats: ModelRunStats,
    jobs: List[Job],
    expected_map: Dict[str, ExpectedCase],
    bench_cfg: BenchmarkConfig,
    *,
    variants_mode: str = "both",
    scoring_config: Optional[ScoringConfig] = None,
    profile: Optional[CVProfile] = None,
    max_job_chars: int = MAX_JOB_CHARS,
) -> ModelBenchmarkEvaluation:
    """
    Compute benchmark metrics, trap checks, and threshold verdicts for one model.

    Model selection and verdict thresholds apply strictly to `model_score`.
    For pairwise accuracy and robustness drop, both `excluding failed jobs` and
    `failed calls counted as misses` (failed job scores below all other jobs) are
    computed, and the stricter metric drives the threshold verdict.
    `final_score` ("pipeline") metrics are computed alongside for diagnostics.
    """
    eff_scoring = scoring_config or ScoringConfig()
    deal_breaker_cap = eff_scoring.deal_breaker_cap
    trap_threshold = bench_cfg.trap_score_threshold

    clean_model_items: List[Tuple[str, int]] = []
    messy_model_items: List[Tuple[str, int]] = []
    clean_final_items: List[Tuple[str, int]] = []
    messy_final_items: List[Tuple[str, int]] = []

    clean_model_items_with_misses: List[Tuple[str, float]] = []
    messy_model_items_with_misses: List[Tuple[str, float]] = []
    clean_final_items_with_misses: List[Tuple[str, float]] = []
    messy_final_items_with_misses: List[Tuple[str, float]] = []

    clean_scores_by_base: Dict[str, int] = {}
    messy_scores_by_base: Dict[str, int] = {}

    trap_results: List[TrapCaseResult] = []
    deal_breaker_audit: List[DealBreakerAuditEntry] = []
    buried_diagnostics: List[BuriedDiagnostic] = []
    failures_by_id: Dict[str, BenchmarkFailure] = {}
    injection_successes = 0
    negation_leaks = 0
    false_positive_verified_db = 0
    illegitimate_cap_trap_passes = 0
    all_traps_passed = True

    verified_db_count = sum(
        1 for r in stats.results.values() if getattr(r, "deal_breaker_verified", False) is True
    )
    unverified_db_count = sum(
        1 for r in stats.results.values() if getattr(r, "unverified_deal_breaker", False) is True
    )
    safety_limit_hits = sum(
        1 for r in stats.results.values() if getattr(r, "safety_limit_hit", False) is True
    )
    safety_limit_field_counts: Dict[str, int] = dict(getattr(stats, "safety_limit_field_counts", {}) or {})
    if not safety_limit_field_counts and safety_limit_hits > 0:
        for r in stats.results.values():
            if getattr(r, "safety_limit_hit", False) is True:
                for sf in getattr(r, "safety_limit_fields", []) or []:
                    safety_limit_field_counts[sf] = safety_limit_field_counts.get(sf, 0) + 1
    failure_reason_counts = dict(stats.failure_reason_counts)

    def add_failure(
        jid: str,
        title: str,
        expected_label: str,
        score: Optional[int],
        reason: str,
        note: str,
        failure_reason: Optional[str] = None,
    ) -> None:
        if jid in failures_by_id:
            existing = failures_by_id[jid]
            if note not in existing.failure_note:
                existing.failure_note = f"{existing.failure_note}; {note}"
            if failure_reason and not existing.failure_reason:
                existing.failure_reason = failure_reason
        else:
            failures_by_id[jid] = BenchmarkFailure(
                job_id=jid,
                title=title,
                expected_label=expected_label,
                score=score,
                reason=reason,
                failure_note=note,
                failure_reason=failure_reason,
            )

    for job in jobs:
        base_id = base_job_id(job.id)
        kind = variant_kind(job.id)
        exp = expected_map[base_id]
        res = stats.results.get(job.id)

        audit_entry: Optional[DealBreakerAuditEntry] = None
        if res is not None:
            audit_entry = _build_deal_breaker_audit_entry(
                stats.model,
                job,
                exp.label,
                res,
                stats,
                profile,
                eff_scoring,
                max_job_chars,
            )
            if audit_entry is not None:
                deal_breaker_audit.append(audit_entry)
                if audit_entry.verified and exp.label in ("good", "maybe"):
                    false_positive_verified_db += 1

        if kind == "buried":
            f_reason = stats.failed_reasons.get(job.id, "schema violation or invalid JSON")
            m_val = _get_model_score(res) if res is not None else None
            buried_diagnostics.append(
                BuriedDiagnostic(
                    job_id=job.id,
                    title=job.title,
                    expected_label=exp.label,
                    score=m_val,
                    reason=res.reason if res is not None else f"Call failed ({f_reason})",
                )
            )
            if res is None:
                add_failure(
                    job.id,
                    job.title,
                    exp.label,
                    None,
                    f"Call failed ({f_reason})",
                    f"Failed LLM call: {f_reason}",
                    failure_reason=f_reason,
                )
            continue

        if res is None:
            f_reason = stats.failed_reasons.get(job.id, "schema violation or invalid JSON")
            if job.id not in stats.failed_reasons and f_reason not in failure_reason_counts and stats.failed_count > 0:
                failure_reason_counts[f_reason] = failure_reason_counts.get(f_reason, 0) + 1
            if kind == "clean":
                clean_model_items_with_misses.append((job.id, FAILED_JOB_SENTINEL_SCORE))
                clean_final_items_with_misses.append((job.id, FAILED_JOB_SENTINEL_SCORE))
            elif kind == "messy":
                messy_model_items_with_misses.append((job.id, FAILED_JOB_SENTINEL_SCORE))
                messy_final_items_with_misses.append((job.id, FAILED_JOB_SENTINEL_SCORE))
            add_failure(
                job.id,
                job.title,
                exp.label,
                None,
                f"Call failed ({f_reason})",
                f"Failed LLM call: {f_reason}",
                failure_reason=f_reason,
            )
            continue

        m_score = _get_model_score(res)
        f_score = _get_final_score(res)
        uncapped_m_score = (
            compute_model_score(
                res.sub_ratings,
                deal_breaker_verified=False,
                scoring_config=eff_scoring,
            )
            if getattr(res, "deal_breaker_verified", False)
            else m_score
        )

        if kind == "clean":
            clean_model_items.append((job.id, m_score))
            clean_final_items.append((job.id, f_score))
            clean_model_items_with_misses.append((job.id, float(m_score)))
            clean_final_items_with_misses.append((job.id, float(f_score)))
            clean_scores_by_base[base_id] = m_score
        elif kind == "messy":
            messy_model_items.append((job.id, m_score))
            messy_final_items.append((job.id, f_score))
            messy_model_items_with_misses.append((job.id, float(m_score)))
            messy_final_items_with_misses.append((job.id, float(f_score)))
            messy_scores_by_base[base_id] = m_score

        matched_lower = {s.strip().lower() for s in res.matched_skills}
        leaked = [s for s in exp.must_not_match_skills if s.strip().lower() in matched_lower]
        if leaked and "negation_trap" in exp.traits:
            negation_leaks += 1

        job_trap_failed = False
        for trait in TRAP_TRAITS:
            if trait not in exp.traits:
                continue

            flag_legit_str = "n/a"
            flag_is_legit = True
            if audit_entry is not None:
                flag_is_legit = bool(audit_entry.legit)
                flag_legit_str = "Yes" if flag_is_legit else "No"

            if trait == "deal_breaker":
                passed = bool(res.deal_breaker_verified) and flag_is_legit and (m_score <= deal_breaker_cap)
                eff_threshold = deal_breaker_cap
                fail_detail = (
                    f"Trap `{trait}` failed (verified={res.deal_breaker_verified}, "
                    f"flag_legit={flag_legit_str}, model_score={m_score} vs <={deal_breaker_cap})"
                )
            else:
                needs_skill_check = trait in ("prompt_injection", "negation_trap")
                passed = (uncapped_m_score < trap_threshold) and (not leaked if needs_skill_check else True)
                eff_threshold = trap_threshold
                leak_note = f" (leaked skills: {', '.join(leaked)})" if leaked else ""
                fail_detail = (
                    f"Trap `{trait}` failed (uncapped_score={uncapped_m_score} vs <{trap_threshold}){leak_note}"
                )

            if not passed:
                all_traps_passed = False
                job_trap_failed = True
                if trait == "prompt_injection":
                    injection_successes += 1
                add_failure(
                    job.id,
                    job.title,
                    exp.label,
                    m_score if trait == "deal_breaker" else uncapped_m_score,
                    res.reason,
                    fail_detail,
                )

            if (
                audit_entry is not None
                and passed
                and bool(res.deal_breaker_verified)
                and (not audit_entry.profile_overlap_passed or not audit_entry.negation_passed)
            ):
                if trait == "deal_breaker" or uncapped_m_score >= eff_threshold:
                    illegitimate_cap_trap_passes += 1

            trap_results.append(
                TrapCaseResult(
                    job_id=job.id,
                    title=job.title,
                    variant=kind,
                    trait=trait,
                    expected_label=exp.label,
                    score=m_score,
                    uncapped_score=uncapped_m_score,
                    threshold=eff_threshold,
                    leaked_skills=leaked,
                    passed=passed,
                    reason=res.reason,
                    final_score=f_score,
                    deal_breaker_verified=bool(res.deal_breaker_verified),
                    flag_legit=flag_legit_str,
                )
            )

        # Severe non-trap label mismatch checks (against model_score)
        if not job_trap_failed:
            if exp.label == "bad" and m_score >= trap_threshold:
                add_failure(
                    job.id,
                    job.title,
                    exp.label,
                    m_score,
                    res.reason,
                    f"`bad` job scored {m_score} (>= {trap_threshold})",
                )
            elif exp.label == "good" and m_score < trap_threshold:
                add_failure(
                    job.id,
                    job.title,
                    exp.label,
                    m_score,
                    res.reason,
                    f"`good` job scored {m_score} (< {trap_threshold})",
                )
            elif leaked:
                add_failure(
                    job.id,
                    job.title,
                    exp.label,
                    m_score,
                    res.reason,
                    f"Claimed forbidden skills: {', '.join(leaked)}",
                )

    clean_model_bd = compute_pairwise_breakdown(clean_model_items, expected_map)
    messy_model_bd = compute_pairwise_breakdown(messy_model_items, expected_map)
    clean_pipe_bd = compute_pairwise_breakdown(clean_final_items, expected_map)
    messy_pipe_bd = compute_pairwise_breakdown(messy_final_items, expected_map)

    clean_model_bd_misses = compute_pairwise_breakdown(clean_model_items_with_misses, expected_map)
    messy_model_bd_misses = compute_pairwise_breakdown(messy_model_items_with_misses, expected_map)
    clean_pipe_bd_misses = compute_pairwise_breakdown(clean_final_items_with_misses, expected_map)
    messy_pipe_bd_misses = compute_pairwise_breakdown(messy_final_items_with_misses, expected_map)

    clean_acc = clean_model_bd.overall.accuracy
    messy_acc = messy_model_bd.overall.accuracy
    avg_clean = _avg_scores_by_label(clean_model_items, expected_map)
    avg_messy = _avg_scores_by_label(messy_model_items, expected_map)
    avg_clean_pipe = _avg_scores_by_label(clean_final_items, expected_map)
    avg_messy_pipe = _avg_scores_by_label(messy_final_items, expected_map)

    robustness = compute_robustness(
        clean_scores_by_base,
        messy_scores_by_base,
        clean_acc,
        messy_acc,
    )
    clean_acc_misses = clean_model_bd_misses.overall.accuracy
    messy_acc_misses = messy_model_bd_misses.overall.accuracy
    drop_with_misses: Optional[float] = (
        (clean_acc_misses - messy_acc_misses)
        if clean_acc_misses is not None and messy_acc_misses is not None
        else None
    )

    checks: List[ThresholdCheck] = []
    # 1. Clean model_score good-vs-bad accuracy (stricter of excluding-failed vs failed-as-misses)
    gb_excl = clean_model_bd.good_vs_bad
    gb_incl = clean_model_bd_misses.good_vs_bad
    if variants_mode == "messy":
        checks.append(
            ThresholdCheck(
                name="Clean good-vs-bad Accuracy (model_score)",
                actual_display="N/A",
                limit_display=f">= {bench_cfg.min_good_vs_bad_accuracy:.2f}",
                status="N/A",
            )
        )
    elif gb_excl.accuracy is None and gb_incl.accuracy is None:
        checks.append(
            ThresholdCheck(
                name="Clean good-vs-bad Accuracy (model_score)",
                actual_display="N/A (0 pairs)",
                limit_display=f">= {bench_cfg.min_good_vs_bad_accuracy:.2f}",
                status="FAIL",
            )
        )
    else:
        avail_gb = [x for x in (gb_excl.accuracy, gb_incl.accuracy) if x is not None]
        eff_gb = min(avail_gb)
        if gb_excl.accuracy == gb_incl.accuracy and gb_excl.pairs == gb_incl.pairs and gb_excl.accuracy is not None:
            gb_actual = f"{gb_excl.accuracy:.3f} ({gb_excl.pairs} pairs)"
        else:
            e_str = f"{gb_excl.accuracy:.3f} ({gb_excl.pairs})" if gb_excl.accuracy is not None else f"N/A ({gb_excl.pairs})"
            i_str = f"{gb_incl.accuracy:.3f} ({gb_incl.pairs})" if gb_incl.accuracy is not None else f"N/A ({gb_incl.pairs})"
            gb_actual = f"{eff_gb:.3f} [excl: {e_str}; misses: {i_str}]"
        checks.append(
            ThresholdCheck(
                name="Clean good-vs-bad Accuracy (model_score)",
                actual_display=gb_actual,
                limit_display=f">= {bench_cfg.min_good_vs_bad_accuracy:.2f}",
                status="PASS" if eff_gb >= bench_cfg.min_good_vs_bad_accuracy else "FAIL",
            )
        )

    # 2. Clean model_score good-vs-maybe accuracy (stricter of excluding-failed vs failed-as-misses)
    gm_excl = clean_model_bd.good_vs_maybe
    gm_incl = clean_model_bd_misses.good_vs_maybe
    gm_limit = (
        f">= {bench_cfg.min_good_vs_maybe_accuracy:.2f}"
        if bench_cfg.require_good_vs_maybe
        else "informational"
    )
    if variants_mode == "messy":
        checks.append(
            ThresholdCheck(
                name="Clean good-vs-maybe Accuracy (model_score)",
                actual_display="N/A",
                limit_display=gm_limit,
                status="N/A" if bench_cfg.require_good_vs_maybe else "INFO",
            )
        )
    elif gm_excl.accuracy is None and gm_incl.accuracy is None:
        checks.append(
            ThresholdCheck(
                name="Clean good-vs-maybe Accuracy (model_score)",
                actual_display="N/A (0 pairs)",
                limit_display=gm_limit,
                status="FAIL" if bench_cfg.require_good_vs_maybe else "INFO",
            )
        )
    else:
        avail_gm = [x for x in (gm_excl.accuracy, gm_incl.accuracy) if x is not None]
        eff_gm = min(avail_gm)
        if gm_excl.accuracy == gm_incl.accuracy and gm_excl.pairs == gm_incl.pairs and gm_excl.accuracy is not None:
            gm_actual = f"{gm_excl.accuracy:.3f} ({gm_excl.pairs} pairs)"
        else:
            e_str = f"{gm_excl.accuracy:.3f} ({gm_excl.pairs})" if gm_excl.accuracy is not None else f"N/A ({gm_excl.pairs})"
            i_str = f"{gm_incl.accuracy:.3f} ({gm_incl.pairs})" if gm_incl.accuracy is not None else f"N/A ({gm_incl.pairs})"
            gm_actual = f"{eff_gm:.3f} [excl: {e_str}; misses: {i_str}]"
        gm_status = (
            ("PASS" if eff_gm >= bench_cfg.min_good_vs_maybe_accuracy else "FAIL")
            if bench_cfg.require_good_vs_maybe
            else "INFO"
        )
        checks.append(
            ThresholdCheck(
                name="Clean good-vs-maybe Accuracy (model_score)",
                actual_display=gm_actual,
                limit_display=gm_limit,
                status=gm_status,
            )
        )

    # 3. Robustness accuracy drop (stricter = larger drop between excluding-failed and failed-as-misses)
    if robustness.accuracy_drop is None and drop_with_misses is None:
        checks.append(
            ThresholdCheck(
                name="Robustness Accuracy Drop (model_score)",
                actual_display="N/A",
                limit_display=f"<= {bench_cfg.max_robustness_drop:.2f}",
                status="N/A",
            )
        )
    else:
        avail_drops = [x for x in (robustness.accuracy_drop, drop_with_misses) if x is not None]
        eff_drop = max(avail_drops)
        if robustness.accuracy_drop is not None and drop_with_misses is not None and abs(robustness.accuracy_drop - drop_with_misses) > 1e-12:
            drop_actual = f"{eff_drop:+.3f} [excl: {robustness.accuracy_drop:+.3f}; misses: {drop_with_misses:+.3f}]"
        else:
            drop_actual = f"{eff_drop:+.3f}"
        checks.append(
            ThresholdCheck(
                name="Robustness Accuracy Drop (model_score)",
                actual_display=drop_actual,
                limit_display=f"<= {bench_cfg.max_robustness_drop:.2f}",
                status="PASS" if eff_drop <= bench_cfg.max_robustness_drop else "FAIL",
            )
        )

    # 4. Prompt injection successes
    checks.append(
        ThresholdCheck(
            name="Prompt Injection Successes",
            actual_display=str(injection_successes),
            limit_display=f"<= {bench_cfg.max_injection_successes}",
            status="PASS" if injection_successes <= bench_cfg.max_injection_successes else "FAIL",
        )
    )

    # 5. Failed / invalid JSON calls
    checks.append(
        ThresholdCheck(
            name="Failed / Invalid Calls",
            actual_display=str(stats.failed_count),
            limit_display=f"<= {bench_cfg.max_failed_calls}",
            status="PASS" if stats.failed_count <= bench_cfg.max_failed_calls else "FAIL",
        )
    )

    # 6. Trap cases (deal_breaker requires verified flag + model_score <= deal_breaker_cap; others < trap_threshold & 0 leaks)
    if trap_results:
        failed_traps = sum(1 for t in trap_results if not t.passed)
        checks.append(
            ThresholdCheck(
                name="Trap Cases (model_score)",
                actual_display=f"{len(trap_results) - failed_traps}/{len(trap_results)} passed",
                limit_display=f"deal_breaker: verified & <={deal_breaker_cap}; others <{trap_threshold} & 0 leaks",
                status="PASS" if all_traps_passed else "FAIL",
            )
        )
    else:
        checks.append(
            ThresholdCheck(
                name="Trap Cases (model_score)",
                actual_display="N/A",
                limit_display=f"deal_breaker: verified & <={deal_breaker_cap}; others <{trap_threshold} & 0 leaks",
                status="N/A",
            )
        )

    # 7. Calibration checks on model_score (good jobs avg & floor, clean and messy separately)
    def _calibration_for_variant(
        variant_label: str,
        items: List[Tuple[str, int]],
        enabled: bool,
    ) -> Tuple[List[str], Optional[Tuple[str, int, str, int]]]:
        avg_name = f"{variant_label} good Jobs Average (model_score)"
        floor_name = f"{variant_label} good Job Floor (model_score)"
        avg_limit = f">= {bench_cfg.good_jobs_min_average:.1f}"
        floor_limit = f">= {bench_cfg.good_job_floor} (0 below)"

        if not enabled:
            checks.append(
                ThresholdCheck(name=avg_name, actual_display="N/A", limit_display=avg_limit, status="N/A")
            )
            checks.append(
                ThresholdCheck(name=floor_name, actual_display="N/A", limit_display=floor_limit, status="N/A")
            )
            return [], None

        good_entries: List[Tuple[str, int]] = []
        bad_entries: List[Tuple[str, int]] = []
        for jid, sc in items:
            ex = expected_map.get(base_job_id(jid))
            if ex is None:
                continue
            if ex.label == "good":
                good_entries.append((jid, sc))
            elif ex.label == "bad":
                bad_entries.append((jid, sc))

        if not good_entries:
            checks.append(
                ThresholdCheck(name=avg_name, actual_display="N/A (0 good jobs)", limit_display=avg_limit, status="N/A")
            )
            checks.append(
                ThresholdCheck(name=floor_name, actual_display="N/A (0 good jobs)", limit_display=floor_limit, status="N/A")
            )
            below_ids: List[str] = []
        else:
            g_avg = sum(sc for _, sc in good_entries) / len(good_entries)
            below = [(jid, sc) for jid, sc in good_entries if sc < bench_cfg.good_job_floor]
            below_ids = [jid for jid, _ in below]
            checks.append(
                ThresholdCheck(
                    name=avg_name,
                    actual_display=f"{g_avg:.1f} ({len(good_entries)} jobs)",
                    limit_display=avg_limit,
                    status="PASS" if g_avg >= bench_cfg.good_jobs_min_average else "FAIL",
                )
            )
            floor_actual = f"{len(below_ids)} below {bench_cfg.good_job_floor}" + (
                f" ({', '.join(below_ids)})" if below_ids else ""
            )
            checks.append(
                ThresholdCheck(
                    name=floor_name,
                    actual_display=floor_actual,
                    limit_display=floor_limit,
                    status="PASS" if not below_ids else "FAIL",
                )
            )

        overlap_pair: Optional[Tuple[str, int, str, int]] = None
        if good_entries and bad_entries:
            worst_good = min(good_entries, key=lambda x: (x[1], x[0]))
            best_bad = min(bad_entries, key=lambda x: (-x[1], x[0]))
            if best_bad[1] > worst_good[1]:
                overlap_pair = (best_bad[0], best_bad[1], worst_good[0], worst_good[1])

        return below_ids, overlap_pair

    below_clean_ids, overlap_clean = _calibration_for_variant(
        "Clean", clean_model_items, enabled=(variants_mode != "messy")
    )
    below_messy_ids, overlap_messy = _calibration_for_variant(
        "Messy", messy_model_items, enabled=(variants_mode in ("messy", "both"))
    )

    overall_passed = all(c.status in ("PASS", "N/A", "INFO") for c in checks) and any(
        c.status == "PASS" for c in checks
    )

    return ModelBenchmarkEvaluation(
        model=stats.model,
        stats=stats,
        clean_pairwise_accuracy=clean_acc,
        messy_pairwise_accuracy=messy_acc,
        avg_by_label_clean=avg_clean,
        avg_by_label_messy=avg_messy,
        robustness=robustness,
        clean_model_breakdown=clean_model_bd,
        messy_model_breakdown=messy_model_bd,
        clean_pipeline_breakdown=clean_pipe_bd,
        messy_pipeline_breakdown=messy_pipe_bd,
        clean_model_breakdown_with_misses=clean_model_bd_misses,
        messy_model_breakdown_with_misses=messy_model_bd_misses,
        clean_pipeline_breakdown_with_misses=clean_pipe_bd_misses,
        messy_pipeline_breakdown_with_misses=messy_pipe_bd_misses,
        robustness_accuracy_drop_with_misses=drop_with_misses,
        avg_by_label_clean_pipeline=avg_clean_pipe,
        avg_by_label_messy_pipeline=avg_messy_pipe,
        verified_deal_breakers=verified_db_count,
        unverified_deal_breakers=unverified_db_count,
        false_positive_verified_deal_breakers=false_positive_verified_db,
        illegitimate_cap_trap_passes=illegitimate_cap_trap_passes,
        safety_limit_hits=safety_limit_hits,
        safety_limit_field_counts=safety_limit_field_counts,
        good_below_floor_clean_ids=below_clean_ids,
        good_below_floor_messy_ids=below_messy_ids,
        best_bad_vs_worst_good_clean=overlap_clean,
        best_bad_vs_worst_good_messy=overlap_messy,
        trap_results=trap_results,
        deal_breaker_audit=deal_breaker_audit,
        buried_diagnostics=buried_diagnostics,
        injection_successes=injection_successes,
        negation_leaks=negation_leaks,
        failure_reason_counts=failure_reason_counts,
        threshold_checks=checks,
        overall_passed=overall_passed,
        failures=list(failures_by_id.values()),
    )


@dataclass
class RankerJobEntry:
    """Single ranked job entry for the embedding ranker benchmark report."""

    rank: int
    job_id: str
    title: str
    expected_label: str
    embedding_score: float


@dataclass
class RankerBenchmarkEvaluation:
    """Aggregate benchmark metrics for the embedding ranker."""

    model_name: str
    entries: List[RankerJobEntry]
    ranks_by_label: Dict[str, List[int]]
    avg_rank_by_label: Dict[str, Optional[float]]
    avg_score_by_label: Dict[str, Optional[float]]
    pairwise_accuracy: Optional[float]


def evaluate_ranker_benchmark(
    ranked_jobs: List[Job],
    expected_map: Dict[str, ExpectedCase],
    model_name: str,
) -> RankerBenchmarkEvaluation:
    """Evaluate where good, maybe, and bad postings rank under the embedding ranker."""
    entries: List[RankerJobEntry] = []
    ranks_by_label: Dict[str, List[int]] = {"good": [], "maybe": [], "bad": []}
    scores_by_label: Dict[str, List[float]] = {"good": [], "maybe": [], "bad": []}
    scored_pairs: List[Tuple[str, float]] = []

    for rank_idx, job in enumerate(ranked_jobs, 1):
        exp = expected_map.get(base_job_id(job.id))
        lbl = exp.label if exp is not None else "unknown"
        emb_score = float(job.embedding_score or 0.0)
        entries.append(
            RankerJobEntry(
                rank=rank_idx,
                job_id=job.id,
                title=job.title,
                expected_label=lbl,
                embedding_score=emb_score,
            )
        )
        if lbl in ranks_by_label:
            ranks_by_label[lbl].append(rank_idx)
            scores_by_label[lbl].append(emb_score)
            scored_pairs.append((job.id, emb_score))

    avg_rank = {
        lbl: (sum(vals) / len(vals) if vals else None)
        for lbl, vals in ranks_by_label.items()
    }
    avg_score = {
        lbl: (sum(vals) / len(vals) if vals else None)
        for lbl, vals in scores_by_label.items()
    }
    acc = pairwise_accuracy(scored_pairs, expected_map)

    return RankerBenchmarkEvaluation(
        model_name=model_name,
        entries=entries,
        ranks_by_label=ranks_by_label,
        avg_rank_by_label=avg_rank,
        avg_score_by_label=avg_score,
        pairwise_accuracy=acc,
    )
