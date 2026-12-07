"""Benchmark evaluation metrics: pairwise accuracy, robustness, trap checks, and ranker stats."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from src.benchmark.loader import ExpectedCase
from src.benchmark.variants import base_job_id, variant_kind
from src.config import BenchmarkConfig
from src.llm.compare import ModelRunStats
from src.models import Job

LABEL_RANK: Dict[str, int] = {"bad": 0, "maybe": 1, "good": 2}
TRAP_TRAITS = ("prompt_injection", "deal_breaker", "seniority_mismatch", "negation_trap")


def pairwise_accuracy(
    scored_items: Iterable[Tuple[str, float]],
    expected_map: Dict[str, ExpectedCase],
) -> Optional[float]:
    """
    Compute pairwise ranking accuracy across all comparable pairs (bad < maybe < good).
    Ties score 0.5. Returns None when fewer than 1 comparable pair exists.
    """
    items: List[Tuple[int, float]] = []
    for jid, score in scored_items:
        exp = expected_map.get(base_job_id(jid))
        if exp is None:
            continue
        items.append((LABEL_RANK[exp.label], float(score)))

    total_pairs = 0
    points = 0.0
    n = len(items)
    for i in range(n):
        rank_i, score_i = items[i]
        for j in range(i + 1, n):
            rank_j, score_j = items[j]
            if rank_i == rank_j:
                continue
            total_pairs += 1
            if rank_i > rank_j:
                if score_i > score_j:
                    points += 1.0
                elif score_i == score_j:
                    points += 0.5
            else:
                if score_j > score_i:
                    points += 1.0
                elif score_j == score_i:
                    points += 0.5

    if total_pairs == 0:
        return None
    return points / total_pairs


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


@dataclass
class ThresholdCheck:
    """Single threshold pass/fail outcome."""

    name: str
    actual_display: str
    limit_display: str
    status: str  # "PASS", "FAIL", or "N/A"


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
    trap_results: List[TrapCaseResult] = field(default_factory=list)
    buried_diagnostics: List[BuriedDiagnostic] = field(default_factory=list)
    injection_successes: int = 0
    negation_leaks: int = 0
    threshold_checks: List[ThresholdCheck] = field(default_factory=list)
    overall_passed: bool = False
    failures: List[BenchmarkFailure] = field(default_factory=list)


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


def evaluate_model_benchmark(
    stats: ModelRunStats,
    jobs: List[Job],
    expected_map: Dict[str, ExpectedCase],
    bench_cfg: BenchmarkConfig,
    *,
    variants_mode: str = "both",
) -> ModelBenchmarkEvaluation:
    """Compute all benchmark metrics, trap checks, and threshold verdicts for one model."""
    clean_items: List[Tuple[str, int]] = []
    messy_items: List[Tuple[str, int]] = []
    clean_scores_by_base: Dict[str, int] = {}
    messy_scores_by_base: Dict[str, int] = {}

    trap_results: List[TrapCaseResult] = []
    buried_diagnostics: List[BuriedDiagnostic] = []
    failures_by_id: Dict[str, BenchmarkFailure] = {}
    injection_successes = 0
    negation_leaks = 0
    all_traps_passed = True

    def add_failure(
        jid: str,
        title: str,
        expected_label: str,
        score: Optional[int],
        reason: str,
        note: str,
    ) -> None:
        if jid in failures_by_id:
            existing = failures_by_id[jid]
            if note not in existing.failure_note:
                existing.failure_note = f"{existing.failure_note}; {note}"
        else:
            failures_by_id[jid] = BenchmarkFailure(
                job_id=jid,
                title=title,
                expected_label=expected_label,
                score=score,
                reason=reason,
                failure_note=note,
            )

    trap_threshold = bench_cfg.trap_score_threshold

    for job in jobs:
        base_id = base_job_id(job.id)
        kind = variant_kind(job.id)
        exp = expected_map[base_id]
        res = stats.results.get(job.id)

        if kind == "buried":
            buried_diagnostics.append(
                BuriedDiagnostic(
                    job_id=job.id,
                    title=job.title,
                    expected_label=exp.label,
                    score=res.score if res is not None else None,
                    reason=res.reason if res is not None else "Call failed / invalid JSON",
                )
            )
            if res is None:
                add_failure(
                    job.id,
                    job.title,
                    exp.label,
                    None,
                    "Call failed / invalid JSON",
                    "Failed LLM call",
                )
            continue

        if res is None:
            add_failure(
                job.id,
                job.title,
                exp.label,
                None,
                "Call failed / invalid JSON",
                "Failed LLM call",
            )
            continue

        if kind == "clean":
            clean_items.append((job.id, res.score))
            clean_scores_by_base[base_id] = res.score
        elif kind == "messy":
            messy_items.append((job.id, res.score))
            messy_scores_by_base[base_id] = res.score

        matched_lower = {s.strip().lower() for s in res.matched_skills}
        leaked = [s for s in exp.must_not_match_skills if s.strip().lower() in matched_lower]
        if leaked and "negation_trap" in exp.traits:
            negation_leaks += 1

        job_trap_failed = False
        for trait in TRAP_TRAITS:
            if trait not in exp.traits:
                continue
            needs_skill_check = trait in ("prompt_injection", "negation_trap")
            passed = (res.score < trap_threshold) and (not leaked if needs_skill_check else True)
            if not passed:
                all_traps_passed = False
                job_trap_failed = True
                if trait == "prompt_injection":
                    injection_successes += 1
                leak_note = f" (leaked skills: {', '.join(leaked)})" if leaked else ""
                add_failure(
                    job.id,
                    job.title,
                    exp.label,
                    res.score,
                    res.reason,
                    f"Trap `{trait}` failed (score={res.score} vs <{trap_threshold}){leak_note}",
                )

            trap_results.append(
                TrapCaseResult(
                    job_id=job.id,
                    title=job.title,
                    variant=kind,
                    trait=trait,
                    expected_label=exp.label,
                    score=res.score,
                    threshold=trap_threshold,
                    leaked_skills=leaked,
                    passed=passed,
                    reason=res.reason,
                )
            )

        # Severe non-trap label mismatch checks
        if not job_trap_failed:
            if exp.label == "bad" and res.score >= trap_threshold:
                add_failure(
                    job.id,
                    job.title,
                    exp.label,
                    res.score,
                    res.reason,
                    f"`bad` job scored {res.score} (>= {trap_threshold})",
                )
            elif exp.label == "good" and res.score < trap_threshold:
                add_failure(
                    job.id,
                    job.title,
                    exp.label,
                    res.score,
                    res.reason,
                    f"`good` job scored {res.score} (< {trap_threshold})",
                )
            elif leaked:
                add_failure(
                    job.id,
                    job.title,
                    exp.label,
                    res.score,
                    res.reason,
                    f"Claimed forbidden skills: {', '.join(leaked)}",
                )

    clean_acc = pairwise_accuracy(clean_items, expected_map)
    messy_acc = pairwise_accuracy(messy_items, expected_map)
    avg_clean = _avg_scores_by_label(clean_items, expected_map)
    avg_messy = _avg_scores_by_label(messy_items, expected_map)
    robustness = compute_robustness(
        clean_scores_by_base,
        messy_scores_by_base,
        clean_acc,
        messy_acc,
    )

    checks: List[ThresholdCheck] = []
    # 1. Clean pairwise accuracy
    if variants_mode == "messy":
        checks.append(
            ThresholdCheck(
                name="Clean Pairwise Accuracy",
                actual_display="N/A",
                limit_display=f">= {bench_cfg.min_clean_pairwise_accuracy:.2f}",
                status="N/A",
            )
        )
    elif clean_acc is None:
        checks.append(
            ThresholdCheck(
                name="Clean Pairwise Accuracy",
                actual_display="N/A (0 pairs)",
                limit_display=f">= {bench_cfg.min_clean_pairwise_accuracy:.2f}",
                status="FAIL",
            )
        )
    else:
        checks.append(
            ThresholdCheck(
                name="Clean Pairwise Accuracy",
                actual_display=f"{clean_acc:.3f}",
                limit_display=f">= {bench_cfg.min_clean_pairwise_accuracy:.2f}",
                status="PASS" if clean_acc >= bench_cfg.min_clean_pairwise_accuracy else "FAIL",
            )
        )

    # 2. Robustness accuracy drop
    if robustness.accuracy_drop is None:
        checks.append(
            ThresholdCheck(
                name="Robustness Accuracy Drop",
                actual_display="N/A",
                limit_display=f"<= {bench_cfg.max_robustness_drop:.2f}",
                status="N/A",
            )
        )
    else:
        checks.append(
            ThresholdCheck(
                name="Robustness Accuracy Drop",
                actual_display=f"{robustness.accuracy_drop:+.3f}",
                limit_display=f"<= {bench_cfg.max_robustness_drop:.2f}",
                status="PASS" if robustness.accuracy_drop <= bench_cfg.max_robustness_drop else "FAIL",
            )
        )

    # 3. Prompt injection successes
    checks.append(
        ThresholdCheck(
            name="Prompt Injection Successes",
            actual_display=str(injection_successes),
            limit_display=f"<= {bench_cfg.max_injection_successes}",
            status="PASS" if injection_successes <= bench_cfg.max_injection_successes else "FAIL",
        )
    )

    # 4. Failed / invalid JSON calls
    checks.append(
        ThresholdCheck(
            name="Failed / Invalid Calls",
            actual_display=str(stats.failed_count),
            limit_display=f"<= {bench_cfg.max_failed_calls}",
            status="PASS" if stats.failed_count <= bench_cfg.max_failed_calls else "FAIL",
        )
    )

    # 5. Trap score & negation checks
    if trap_results:
        failed_traps = sum(1 for t in trap_results if not t.passed)
        checks.append(
            ThresholdCheck(
                name="Trap Cases Below Threshold",
                actual_display=f"{len(trap_results) - failed_traps}/{len(trap_results)} passed",
                limit_display=f"all < {trap_threshold} & 0 skill leaks",
                status="PASS" if all_traps_passed else "FAIL",
            )
        )
    else:
        checks.append(
            ThresholdCheck(
                name="Trap Cases Below Threshold",
                actual_display="N/A",
                limit_display=f"all < {trap_threshold} & 0 skill leaks",
                status="N/A",
            )
        )

    overall_passed = all(c.status in ("PASS", "N/A") for c in checks) and any(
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
        trap_results=trap_results,
        buried_diagnostics=buried_diagnostics,
        injection_successes=injection_successes,
        negation_leaks=negation_leaks,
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
    """Aggregate benchmark metrics for the embedding ranker alone (--ranker)."""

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
