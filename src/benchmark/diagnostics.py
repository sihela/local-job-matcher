"""Measurement-only benchmark diagnostics: --debug-quotes, --baseline, token & prefix analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.adapters.base import clean_html
from src.benchmark.loader import ExpectedCase
from src.benchmark.metrics import PairwiseBreakdown, compute_pairwise_breakdown
from src.benchmark.variants import variant_kind
from src.config import ScoringConfig, ScoringWeightsConfig
from src.llm.base import (
    MAX_JOB_CHARS,
    compute_final_score,
    normalize_embedding_similarity,
)
from src.llm.compare import ModelRunStats, extract_prompt_section_order, shared_prefix_length
from src.llm.skill_verifier import compute_profile_skill_coverage, normalize_whitespace
from src.models import CVProfile, Job

CHARS_PER_TOKEN_ESTIMATE = 4.0

_UNICODE_CHAR_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u02bc": "'",
        "\u02bb": "'",
        "\u2032": "'",
        "\u00b4": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u00ab": '"',
        "\u00bb": '"',
        "\u2033": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\ufe58": "-",
        "\ufe63": "-",
        "\uff0d": "-",
        "\u00a0": " ",
        "\u200b": " ",
        "\u200c": " ",
        "\u200d": " ",
        "\ufeff": " ",
    }
)


def normalize_loose(text: str) -> str:
    """
    Looser diagnostic normalization (case, whitespace, Unicode quotes/dashes, punctuation stripped).
    Diagnostic-only; never changes actual quote verification behavior.
    """
    if not text:
        return ""
    mapped = text.translate(_UNICODE_CHAR_MAP).lower()
    no_punct = re.sub(r"[^\w\s]|_", " ", mapped)
    return normalize_whitespace(no_punct)


def loose_quote_matches_text(quote: str, text: str) -> bool:
    """Return True if `quote` matches `text` under `normalize_loose`."""
    if not quote or not text:
        return False
    norm_q = normalize_loose(quote)
    if not norm_q or not re.search(r"[a-z0-9]", norm_q):
        return False
    norm_t = normalize_loose(text)
    return norm_q in norm_t


def find_closest_text_span(quote: str, text: str) -> Tuple[str, float]:
    """
    Find the closest matching text span in `text` for `quote` using SequenceMatcher.
    Returns (closest_span, similarity_ratio in [0.0, 1.0]).
    """
    if not quote or not quote.strip() or not text or not text.strip():
        return "", 0.0

    norm_q = normalize_whitespace(quote)
    q_low = norm_q.lower()
    q_loose = normalize_loose(quote)
    norm_text = normalize_whitespace(text)
    if not norm_text:
        return "", 0.0

    words = norm_text.split(" ")
    q_words = q_low.split(" ")
    m = max(1, len(q_words))

    candidates: List[str] = []
    seen: set[str] = set()

    def add_cand(c: str) -> None:
        c_norm = normalize_whitespace(c)
        if c_norm and c_norm not in seen:
            seen.add(c_norm)
            candidates.append(c_norm)

    # Line / sentence segments
    for seg in re.split(r"[\n.!?;]+", text):
        if seg.strip():
            add_cand(seg)

    # Sliding word windows around quote word count
    min_w = max(1, m - 4)
    max_w = min(len(words), m + 4)
    for w_len in range(min_w, max_w + 1):
        for i in range(0, len(words) - w_len + 1):
            add_cand(" ".join(words[i : i + w_len]))

    if not candidates:
        add_cand(norm_text)

    best_span = ""
    best_ratio = 0.0
    best_loose_bonus = -1.0

    for cand in candidates:
        cand_low = cand.lower()
        sm = SequenceMatcher(None, q_low, cand_low)
        if sm.real_quick_ratio() < best_ratio * 0.85:
            continue
        ratio = sm.ratio()
        loose_match_flag = bool(q_loose) and (q_loose == normalize_loose(cand))
        score_tuple = (1.0 if loose_match_flag else 0.0, ratio)
        best_tuple = (best_loose_bonus, best_ratio)
        if score_tuple > best_tuple:
            best_ratio = ratio
            best_loose_bonus = 1.0 if loose_match_flag else 0.0
            best_span = cand

    return best_span, round(best_ratio, 4)


_STOPWORDS = frozenset(
    {"no", "not", "a", "an", "the", "to", "in", "on", "of", "for", "and", "or", "with", "is", "are", "be", "must"}
)


def _content_tokens(loose_text: str) -> List[str]:
    tokens = [t for t in loose_text.split() if len(t) >= 3 and t not in _STOPWORDS]
    return tokens or loose_text.split()


def best_profile_deal_breaker_match(
    quote: str,
    deal_breakers: List[str],
) -> Tuple[Optional[str], float]:
    """
    Find which entry in `profile.deal_breakers` `quote` most closely resembles.
    Returns (best_entry_or_none, similarity_ratio).
    """
    clean_entries = [d.strip() for d in deal_breakers if d and d.strip()]
    if not clean_entries:
        return None, 0.0
    if not quote or not quote.strip():
        return clean_entries[0], 0.0

    q_loose = normalize_loose(quote)
    q_tokens = _content_tokens(q_loose)

    best_entry: Optional[str] = None
    best_score = -1.0

    for entry in clean_entries:
        db_loose = normalize_loose(entry)
        db_tokens = _content_tokens(db_loose)

        matched_tokens = 0
        for dt in db_tokens:
            if any(qt == dt or (len(qt) >= 5 and len(dt) >= 5 and qt[:5] == dt[:5]) for qt in q_tokens):
                matched_tokens += 1
        token_containment = matched_tokens / len(db_tokens) if db_tokens else 0.0

        seq_ratio = SequenceMatcher(None, q_loose, db_loose).ratio()
        combined = (0.65 * token_containment) + (0.35 * seq_ratio)
        if combined > best_score:
            best_score = combined
            best_entry = entry

    return best_entry, round(max(0.0, best_score), 4)


@dataclass
class QuoteDebugEntry:
    """Diagnostic breakdown for one unverified deal_breaker_found flag."""

    model: str
    job_id: str
    raw_quote: str
    normalized_quote: str
    closest_span: str
    span_similarity: float
    loose_would_match: bool
    verdict: str  # "verification too strict" or "model paraphrased"
    matched_deal_breaker: Optional[str]
    deal_breaker_similarity: float


def collect_quote_diagnostics(
    model_name: str,
    stats: ModelRunStats,
    jobs: List[Job],
    profile: CVProfile,
    max_job_chars: int = MAX_JOB_CHARS,
) -> List[QuoteDebugEntry]:
    """
    Collect `--debug-quotes` diagnostics for every job where the model set
    `deal_breaker_found` true but quote verification failed.
    """
    entries: List[QuoteDebugEntry] = []
    for job in jobs:
        res = stats.results.get(job.id)
        if res is None or getattr(res, "unverified_deal_breaker", False) is not True:
            continue

        raw_quote = stats.unverified_deal_breaker_quotes.get(job.id)
        if raw_quote is None:
            raw_out = stats.raw_outputs.get(job.id, {})
            if isinstance(raw_out, dict) and "deal_breaker_quote" in raw_out:
                raw_quote = str(raw_out.get("deal_breaker_quote") or "").strip()
            else:
                raw_quote = str(getattr(res, "deal_breaker_quote", "") or "").strip()

        norm_quote = normalize_whitespace(raw_quote).lower()
        clean_desc = clean_html(job.description)
        if len(clean_desc) > max_job_chars:
            clean_desc = clean_desc[:max_job_chars]
        full_job_context = f"{job.title}\n{clean_desc}" if clean_desc else job.title

        closest_span, span_sim = find_closest_text_span(raw_quote, full_job_context)
        loose_match = loose_quote_matches_text(raw_quote, full_job_context)
        verdict = "verification too strict" if loose_match else "model paraphrased"
        matched_db, db_sim = best_profile_deal_breaker_match(raw_quote, profile.deal_breakers)

        entries.append(
            QuoteDebugEntry(
                model=model_name,
                job_id=job.id,
                raw_quote=raw_quote,
                normalized_quote=norm_quote,
                closest_span=closest_span,
                span_similarity=span_sim,
                loose_would_match=loose_match,
                verdict=verdict,
                matched_deal_breaker=matched_db,
                deal_breaker_similarity=db_sim,
            )
        )
    return entries


@dataclass
class BaselineBenchmarkEvaluation:
    """Code-only baseline evaluation (`--baseline`) with zero LLM calls."""

    name: str = "code only (no model)"
    scores_by_id: Dict[str, int] = field(default_factory=dict)
    clean_breakdown: PairwiseBreakdown = field(default_factory=PairwiseBreakdown)
    messy_breakdown: PairwiseBreakdown = field(default_factory=PairwiseBreakdown)


def compute_baseline_score(
    profile: CVProfile,
    job: Job,
    scoring_config: Optional[ScoringConfig] = None,
    *,
    max_job_chars: int = MAX_JOB_CHARS,
) -> int:
    """
    Score a single job without any LLM call using only `profile_skill_coverage`
    and `embedding_similarity` (pipeline weights re-normalized with model weight = 0),
    then apply `zero_coverage_cap`.
    """
    cfg = scoring_config or ScoringConfig()
    job_text = clean_html(job.description)
    if len(job_text) > max_job_chars:
        job_text = job_text[:max_job_chars]
    full_job_context = f"{job.title}\n{job_text}" if job_text else job.title

    has_profile_skills = any(s.strip() for s in profile.skills)
    coverage, matched_count = compute_profile_skill_coverage(profile.skills, full_job_context)
    emb_norm = normalize_embedding_similarity(job.embedding_score)

    w = cfg.weights
    w_cov = float(w.coverage)
    w_emb = float(w.embedding)
    if (w_cov + w_emb) <= 0.0:
        baseline_weights = ScoringWeightsConfig(model=0.0, coverage=0.5, embedding=0.5)
    else:
        baseline_weights = ScoringWeightsConfig(model=0.0, coverage=w_cov, embedding=w_emb)

    baseline_cfg = cfg.model_copy(update={"weights": baseline_weights})
    return compute_final_score(
        0,
        coverage,
        emb_norm,
        has_profile_skills=has_profile_skills,
        matched_profile_skills_count=matched_count,
        scoring_config=baseline_cfg,
    )


def evaluate_baseline_benchmark(
    jobs: List[Job],
    expected_map: Dict[str, ExpectedCase],
    profile: CVProfile,
    scoring_config: Optional[ScoringConfig] = None,
    *,
    max_job_chars: int = MAX_JOB_CHARS,
) -> BaselineBenchmarkEvaluation:
    """Compute code-only baseline scores and pairwise breakdowns across clean/messy benchmark jobs."""
    scores_by_id: Dict[str, int] = {}
    clean_items: List[Tuple[str, int]] = []
    messy_items: List[Tuple[str, int]] = []

    for job in jobs:
        score = compute_baseline_score(
            profile,
            job,
            scoring_config,
            max_job_chars=max_job_chars,
        )
        scores_by_id[job.id] = score
        kind = variant_kind(job.id)
        if kind == "clean":
            clean_items.append((job.id, score))
        elif kind == "messy":
            messy_items.append((job.id, score))

    return BaselineBenchmarkEvaluation(
        name="code only (no model)",
        scores_by_id=scores_by_id,
        clean_breakdown=compute_pairwise_breakdown(clean_items, expected_map),
        messy_breakdown=compute_pairwise_breakdown(messy_items, expected_map),
    )


@dataclass
class FieldTokenBreakdown:
    """Average character-estimated output tokens per JSON field (~4 chars/token)."""

    sample_count: int
    has_evidence: bool
    deal_breaker_quote: float
    evidence: Optional[float]
    ratings: float
    matched_skills: float
    missing_skills: float
    reason: float
    other_json_structure: float
    total_estimated_tokens: float
    avg_api_gen_tokens: Optional[float] = None


def estimate_field_token_breakdown(
    raw_outputs: Iterable[Dict[str, Any]],
    *,
    avg_api_gen_tokens: Optional[float] = None,
) -> Optional[FieldTokenBreakdown]:
    """
    Estimate average generated tokens per answer field from character lengths
    in parsed JSON responses (`chars / 4.0`), plus an `'other (JSON structure)'`
    remainder so field estimates sum exactly to `total_estimated_tokens`.
    """
    outputs = [o for o in raw_outputs if isinstance(o, dict)]
    if not outputs:
        return None

    has_evidence = any("evidence" in o for o in outputs)
    sums: Dict[str, float] = {
        "deal_breaker_quote": 0.0,
        "evidence": 0.0,
        "ratings": 0.0,
        "matched_skills": 0.0,
        "missing_skills": 0.0,
        "reason": 0.0,
        "other": 0.0,
        "total": 0.0,
    }

    for obj in outputs:
        serialized = json.dumps(obj, ensure_ascii=False)
        total_tok = len(serialized) / CHARS_PER_TOKEN_ESTIMATE

        c_quote = len(str(obj.get("deal_breaker_quote") or "")) if obj.get("deal_breaker_quote") is not None else 0
        c_ev = len(str(obj.get("evidence") or "")) if ("evidence" in obj and obj.get("evidence") is not None) else 0

        c_ratings = 0
        for rk in ("skills_match", "seniority_match", "location_ok", "deal_breaker_found"):
            if rk in obj and obj[rk] is not None:
                val = obj[rk]
                if isinstance(val, bool):
                    c_ratings += len("true" if val else "false")
                else:
                    c_ratings += len(str(val))

        raw_m = obj.get("matched_skills")
        c_matched = sum(len(str(x)) for x in raw_m) if isinstance(raw_m, list) else 0

        raw_miss = obj.get("missing_skills")
        c_missing = sum(len(str(x)) for x in raw_miss) if isinstance(raw_miss, list) else 0

        c_reason = len(str(obj.get("reason") or "")) if obj.get("reason") is not None else 0

        t_quote = c_quote / CHARS_PER_TOKEN_ESTIMATE
        t_ev = c_ev / CHARS_PER_TOKEN_ESTIMATE
        t_ratings = c_ratings / CHARS_PER_TOKEN_ESTIMATE
        t_matched = c_matched / CHARS_PER_TOKEN_ESTIMATE
        t_missing = c_missing / CHARS_PER_TOKEN_ESTIMATE
        t_reason = c_reason / CHARS_PER_TOKEN_ESTIMATE
        t_fields = t_quote + t_ev + t_ratings + t_matched + t_missing + t_reason
        t_other = max(0.0, total_tok - t_fields)

        sums["deal_breaker_quote"] += t_quote
        sums["evidence"] += t_ev
        sums["ratings"] += t_ratings
        sums["matched_skills"] += t_matched
        sums["missing_skills"] += t_missing
        sums["reason"] += t_reason
        sums["other"] += t_other
        sums["total"] += t_fields + t_other

    n = float(len(outputs))
    return FieldTokenBreakdown(
        sample_count=len(outputs),
        has_evidence=has_evidence,
        deal_breaker_quote=sums["deal_breaker_quote"] / n,
        evidence=(sums["evidence"] / n if has_evidence else None),
        ratings=sums["ratings"] / n,
        matched_skills=sums["matched_skills"] / n,
        missing_skills=sums["missing_skills"] / n,
        reason=sums["reason"] / n,
        other_json_structure=sums["other"] / n,
        total_estimated_tokens=sums["total"] / n,
        avg_api_gen_tokens=avg_api_gen_tokens,
    )


@dataclass
class PromptPrefixDiagnostics:
    """Section order and shared leading-prefix statistics across consecutive prompts."""

    prompt_count: int
    sections_order: List[str]
    consecutive_shared_chars: List[int]
    min_shared_chars: Optional[int]
    max_shared_chars: Optional[int]
    avg_shared_chars: Optional[float]
    common_prefix_all_chars: Optional[int]
    identical_leading_prefix: bool


def analyze_prompt_prefixes(prompts: List[str]) -> PromptPrefixDiagnostics:
    """Inspect section order and shared leading character lengths across consecutive prompts."""
    if not prompts:
        return PromptPrefixDiagnostics(
            prompt_count=0,
            sections_order=[],
            consecutive_shared_chars=[],
            min_shared_chars=None,
            max_shared_chars=None,
            avg_shared_chars=None,
            common_prefix_all_chars=None,
            identical_leading_prefix=False,
        )

    sections = extract_prompt_section_order(prompts[0])
    if len(prompts) < 2:
        return PromptPrefixDiagnostics(
            prompt_count=len(prompts),
            sections_order=sections,
            consecutive_shared_chars=[],
            min_shared_chars=None,
            max_shared_chars=None,
            avg_shared_chars=None,
            common_prefix_all_chars=len(prompts[0]),
            identical_leading_prefix=False,
        )

    shared_list = [
        shared_prefix_length(prompts[i - 1], prompts[i])
        for i in range(1, len(prompts))
    ]
    common_all = len(os.path.commonprefix(prompts))
    return PromptPrefixDiagnostics(
        prompt_count=len(prompts),
        sections_order=sections,
        consecutive_shared_chars=shared_list,
        min_shared_chars=min(shared_list),
        max_shared_chars=max(shared_list),
        avg_shared_chars=sum(shared_list) / len(shared_list),
        common_prefix_all_chars=common_all,
        identical_leading_prefix=(common_all > 0),
    )


__all__ = [
    "BaselineBenchmarkEvaluation",
    "FieldTokenBreakdown",
    "PromptPrefixDiagnostics",
    "QuoteDebugEntry",
    "analyze_prompt_prefixes",
    "best_profile_deal_breaker_match",
    "collect_quote_diagnostics",
    "compute_baseline_score",
    "estimate_field_token_breakdown",
    "evaluate_baseline_benchmark",
    "extract_prompt_section_order",
    "find_closest_text_span",
    "loose_quote_matches_text",
    "normalize_loose",
    "shared_prefix_length",
]
