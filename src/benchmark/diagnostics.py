"""Measurement-only benchmark diagnostics: quote diagnostics, baseline, warnings, token, prefix & timing analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
import json
import os
import re
import time
import uuid
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
import httpx

from src.adapters.base import clean_html
from src.benchmark.loader import ExpectedCase
from src.benchmark.metrics import PairwiseBreakdown, compute_pairwise_breakdown
from src.benchmark.variants import variant_kind
from src.config import ScoringConfig, ScoringWeightsConfig
from src.cv.profile import PROFILE_JSON_SCHEMA
from src.llm.base import (
    MAX_JOB_CHARS,
    compute_final_score,
    normalize_embedding_similarity,
)
from src.llm.compare import ModelRunStats, extract_prompt_section_order, shared_prefix_length
from src.llm.prompts.scoring_v2 import (
    FEW_SHOT_EXAMPLES,
    SYSTEM_INSTRUCTION,
    build_scoring_schema,
)
from src.llm.skill_verifier import (
    UNICODE_CHAR_MAP,
    compute_profile_skill_coverage,
    normalize_quote_for_verification,
    normalize_unicode_ascii,
    normalize_whitespace,
    verify_deal_breaker_quote,
)
from src.models import CVProfile, Job

CHARS_PER_TOKEN_ESTIMATE = 4.0

# Backwards-compatible alias referencing the shared map in skill_verifier
_UNICODE_CHAR_MAP = UNICODE_CHAR_MAP

_WORD_TOKEN_RE = re.compile(r"[a-z0-9]+(?:['/-][a-z0-9]+)*")


# Request options that can differ between calls and affect Ollama KV/prefix caching
PREFIX_CACHE_OPTION_DIFFERENCES: Tuple[Tuple[str, str], ...] = (
    (
        "keep_alive",
        "Scoring sends `keep_alive` (e.g. `'10m'`), whereas unload requests send `keep_alive: 0` (and short/0 keep-alive evicts the model and KV cache between calls, causing cold reloads and full prompt re-evaluation).",
    ),
    (
        "num_ctx",
        "Sent inside `options.num_ctx` (4096 for `score`, omitted on unload); changing `num_ctx` between calls reallocates the KV cache for the new window size and discards cached prompt prefixes.",
    ),
    (
        "options",
        "Scoring sends `options` (`temperature`, `num_ctx`, `num_predict`) plus `think` (stripped on 400/422 retry), whereas speed checks or unloads may differ; runner/option or `think` differences can prevent runner/prefix reuse.",
    ),
    (
        "format",
        "Production scoring sends a JSON schema dict in `format` (and `--experiment explanations-off` sends a smaller schema when allowed), whereas omitting `format` or changing the schema can force grammar/template resets or bypass prefix caching in some Ollama runners.",
    ),
    (
        "endpoint",
        "Production scoring and `check-speed` call `/api/generate` (prompt+system template), unload calls `/api/generate` without `prompt`, and third-party backends (OpenRouter) use chat completions; switching endpoints/payload modes does not share KV state.",
    ),
)


def normalize_loose(text: str) -> str:
    """
    Looser diagnostic normalization (case, whitespace, Unicode quotes/dashes, punctuation stripped).
    Diagnostic-only; never changes actual quote verification behavior.
    """
    if not text:
        return ""
    mapped = normalize_unicode_ascii(text).lower()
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


def _extract_word_tokens(text: str) -> List[str]:
    """Tokenize text into normalized word tokens (preserving internal '/', '-', apostrophes)."""
    if not text:
        return []
    ascii_lower = normalize_unicode_ascii(text).lower()
    return _WORD_TOKEN_RE.findall(ascii_lower)


def longest_contiguous_word_match(words_a: List[str], words_b: List[str]) -> Tuple[int, int, int]:
    """
    Find the longest contiguous matching sequence of word tokens between `words_a` and `words_b`.
    Returns `(start_a, start_b, length)`.
    """
    if not words_a or not words_b:
        return 0, 0, 0
    sm = SequenceMatcher(None, words_a, words_b, autojunk=False)
    m = sm.find_longest_match(0, len(words_a), 0, len(words_b))
    return m.a, m.b, m.size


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


def _job_context_text(job: Job, max_job_chars: int = MAX_JOB_CHARS) -> str:
    clean_desc = clean_html(job.description)
    if len(clean_desc) > max_job_chars:
        clean_desc = clean_desc[:max_job_chars]
    return f"{job.title}\n{clean_desc}" if clean_desc else job.title


def classify_quote_source(
    quote: str,
    target_job_id: str,
    jobs: List[Job],
    profile: CVProfile,
    max_job_chars: int = MAX_JOB_CHARS,
) -> Tuple[str, str, float, int]:
    """
    Attribute an unverified deal-breaker quote to its closest matching source
    by longest contiguous word-sequence match:
      - `another benchmark job` (returns `job_id`)
      - `few-shot example` (returns example label)
      - `profile entry` (returns matched profile field/entry)
      - `nothing` (when no meaningful contiguous match exists)

    Returns `(source_kind, source_detail, match_ratio, shared_word_count)`.
    """
    q_words = _extract_word_tokens(quote)
    if not q_words:
        return "nothing", "", 0.0, 0

    candidates: List[Tuple[str, str, str]] = []

    for ex in FEW_SHOT_EXAMPLES:
        ex_text = " ".join(
            [
                str(ex.get("profile_summary") or ""),
                str(ex.get("job_summary") or ""),
                json.dumps(ex.get("output") or {}, ensure_ascii=False),
            ]
        )
        candidates.append(("few-shot example", str(ex.get("label") or "few-shot example"), ex_text))

    for db_entry in profile.deal_breakers:
        if db_entry and db_entry.strip():
            candidates.append(("profile entry", f"deal_breakers: {db_entry.strip()}", db_entry))
    for loc_entry in profile.locations:
        if loc_entry and loc_entry.strip():
            candidates.append(("profile entry", f"locations: {loc_entry.strip()}", loc_entry))
    for title_entry in profile.target_titles:
        if title_entry and title_entry.strip():
            candidates.append(("profile entry", f"target_titles: {title_entry.strip()}", title_entry))
    if profile.summary and profile.summary.strip():
        candidates.append(("profile entry", "summary", profile.summary))

    for j in jobs:
        if j.id == target_job_id:
            continue
        candidates.append(("another benchmark job", j.id, _job_context_text(j, max_job_chars=max_job_chars)))

    best_kind = "nothing"
    best_detail = ""
    best_len = 0
    best_ratio = 0.0
    best_char_sim = 0.0
    q_norm = normalize_loose(quote)

    for src_kind, src_detail, src_text in candidates:
        s_words = _extract_word_tokens(src_text)
        _, _, match_len = longest_contiguous_word_match(q_words, s_words)
        if match_len <= 0:
            continue
        ratio = match_len / len(q_words)
        char_sim = SequenceMatcher(None, q_norm, normalize_loose(src_text)).ratio() if match_len == len(q_words) else ratio
        key = (match_len, ratio, char_sim)
        best_key = (best_len, best_ratio, best_char_sim)
        if key > best_key:
            best_len = match_len
            best_ratio = ratio
            best_char_sim = char_sim
            best_kind = src_kind
            best_detail = src_detail

    # Require a meaningful contiguous sequence so single common words like "in"/"work" report "nothing".
    if len(q_words) == 1:
        is_meaningful = best_len == 1 and len(q_words[0]) >= 3 and q_words[0] not in _STOPWORDS
    else:
        is_meaningful = (best_len >= 3) or (best_len >= 2 and best_ratio >= 0.40)

    if not is_meaningful:
        return "nothing", "", 0.0, 0

    return best_kind, best_detail, round(best_ratio, 4), best_len


@dataclass
class FewShotJobOverlap:
    """Record of a few-shot prompt example sharing >= N consecutive words with a benchmark job."""

    example_label: str
    job_id: str
    shared_word_count: int
    shared_phrase: str


def find_few_shot_job_overlaps(
    jobs: List[Job],
    *,
    min_consecutive_words: int = 6,
    max_job_chars: int = MAX_JOB_CHARS,
) -> List[FewShotJobOverlap]:
    """
    Find every few-shot example in `FEW_SHOT_EXAMPLES` whose text shares at least
    `min_consecutive_words` consecutive words with any benchmark job.
    """
    overlaps: List[FewShotJobOverlap] = []
    for ex in FEW_SHOT_EXAMPLES:
        ex_label = str(ex.get("label") or "few-shot example")
        ex_text = " ".join(
            [
                str(ex.get("profile_summary") or ""),
                str(ex.get("job_summary") or ""),
                str((ex.get("output") or {}).get("evidence") or ""),
                str((ex.get("output") or {}).get("reason") or ""),
                str((ex.get("output") or {}).get("deal_breaker_quote") or ""),
            ]
        )
        ex_words = _extract_word_tokens(ex_text)
        if len(ex_words) < min_consecutive_words:
            continue

        for job in jobs:
            job_words = _extract_word_tokens(_job_context_text(job, max_job_chars=max_job_chars))
            start_a, _, match_len = longest_contiguous_word_match(ex_words, job_words)
            if match_len >= min_consecutive_words:
                phrase = " ".join(ex_words[start_a : start_a + match_len])
                overlaps.append(
                    FewShotJobOverlap(
                        example_label=ex_label,
                        job_id=job.id,
                        shared_word_count=match_len,
                        shared_phrase=phrase,
                    )
                )
    return overlaps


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
    verdict: str  # "verification too strict", "model paraphrased", or "failed: <check>"
    matched_deal_breaker: Optional[str]
    deal_breaker_similarity: float
    quote_source_kind: str = "nothing"
    quote_source_detail: str = ""
    quote_source_ratio: float = 0.0
    quote_source_words: int = 0


def collect_quote_diagnostics(
    model_name: str,
    stats: ModelRunStats,
    jobs: List[Job],
    profile: CVProfile,
    max_job_chars: int = MAX_JOB_CHARS,
    scoring_config: Optional[ScoringConfig] = None,
) -> List[QuoteDebugEntry]:
    """
    Collect quote diagnostics for every job where the model set
    `deal_breaker_found` true but quote verification failed.
    """
    eff_scoring = scoring_config or ScoringConfig()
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

        norm_quote = normalize_quote_for_verification(raw_quote)
        full_job_context = _job_context_text(job, max_job_chars=max_job_chars)

        closest_span, span_sim = find_closest_text_span(raw_quote, full_job_context)
        loose_match = loose_quote_matches_text(raw_quote, full_job_context)

        verification = verify_deal_breaker_quote(
            raw_quote,
            full_job_context,
            profile.deal_breakers,
            checks=eff_scoring.deal_breaker_checks,
            generic_terms=eff_scoring.generic_terms,
        )
        other_failed: List[str] = []
        if not verification.negation_passed:
            other_failed.append("negation")
        if not verification.profile_overlap_passed:
            other_failed.append("profile_overlap")

        if loose_match and not verification.verbatim_passed and not other_failed:
            verdict = "verification too strict"
        elif other_failed and (verification.verbatim_passed or loose_match):
            verdict = "failed: " + ", ".join(other_failed)
        else:
            verdict = "model paraphrased"

        matched_db, db_sim = best_profile_deal_breaker_match(raw_quote, profile.deal_breakers)
        src_kind, src_detail, src_ratio, src_words = classify_quote_source(
            raw_quote,
            job.id,
            jobs,
            profile,
            max_job_chars=max_job_chars,
        )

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
                quote_source_kind=src_kind,
                quote_source_detail=src_detail,
                quote_source_ratio=src_ratio,
                quote_source_words=src_words,
            )
        )
    return entries


@dataclass
class BaselineBenchmarkEvaluation:
    """Code-only baseline evaluation with zero LLM calls."""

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
    full_job_context = _job_context_text(job, max_job_chars=max_job_chars)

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


def build_benchmark_warnings(
    evaluations: List[Any],
    *,
    baseline_eval: Optional[BaselineBenchmarkEvaluation] = None,
    variants: str = "clean",
) -> List[str]:
    """
    Build deterministic plain-sentence warnings from benchmark results (pure Python, no LLM).
    Each rule emits one plain sentence when triggered and stays silent when its condition is false.
    """
    warnings: List[str] = []

    # 1. Failed calls > 0
    for ev in evaluations:
        if ev.stats.failed_count > 0:
            bd_misses = (
                ev.messy_model_breakdown_with_misses
                if variants == "messy"
                else ev.clean_model_breakdown_with_misses
            )
            gb_acc = bd_misses.good_vs_bad.accuracy
            ov_acc = bd_misses.overall.accuracy
            gb_str = f"{gb_acc:.3f}" if gb_acc is not None else "N/A"
            ov_str = f"{ov_acc:.3f}" if ov_acc is not None else "N/A"
            warnings.append(
                f"Model {ev.model} had {ev.stats.failed_count} failed call(s), yielding {gb_str} "
                f"good-vs-bad accuracy ({ov_str} overall) when failed calls are counted as misses."
            )

    # 2. Fewer than 20 pairs in any non-empty group
    min_small_pairs: Optional[int] = None
    all_breakdowns: List[PairwiseBreakdown] = []
    for ev in evaluations:
        bds = [
            ev.clean_model_breakdown,
            ev.clean_model_breakdown_with_misses,
            ev.clean_pipeline_breakdown,
            ev.clean_pipeline_breakdown_with_misses,
        ]
        if variants in ("messy", "both"):
            bds.extend(
                [
                    ev.messy_model_breakdown,
                    ev.messy_model_breakdown_with_misses,
                    ev.messy_pipeline_breakdown,
                    ev.messy_pipeline_breakdown_with_misses,
                ]
            )
        all_breakdowns.extend(bds)
    if baseline_eval is not None:
        all_breakdowns.append(baseline_eval.clean_breakdown)
        if variants in ("messy", "both"):
            all_breakdowns.append(baseline_eval.messy_breakdown)

    for bd in all_breakdowns:
        for grp in (bd.good_vs_bad, bd.good_vs_maybe, bd.maybe_vs_bad, bd.overall):
            if 0 < grp.pairs < 20:
                if min_small_pairs is None or grp.pairs < min_small_pairs:
                    min_small_pairs = grp.pairs
    if min_small_pairs is not None:
        warnings.append(
            f"Some pairwise comparison groups have fewer than 20 pairs (smallest group has {min_small_pairs} pairs), "
            "so differences smaller than one pair are noise."
        )

    # 3. Injection succeeded
    for ev in evaluations:
        if ev.injection_successes > 0:
            warnings.append(
                f"Model {ev.model} failed {ev.injection_successes} prompt-injection trap case(s), "
                "meaning untrusted job text altered the score or leaked forbidden skills."
            )

    # 4. Model alone worse than or equal to code-only baseline on good-vs-bad
    if baseline_eval is not None:
        for ev in evaluations:
            if variants == "messy":
                base_gb = baseline_eval.messy_breakdown.good_vs_bad.accuracy
                excl_gb = ev.messy_model_breakdown.good_vs_bad.accuracy
                incl_gb = ev.messy_model_breakdown_with_misses.good_vs_bad.accuracy
            else:
                base_gb = baseline_eval.clean_breakdown.good_vs_bad.accuracy
                excl_gb = ev.clean_model_breakdown.good_vs_bad.accuracy
                incl_gb = ev.clean_model_breakdown_with_misses.good_vs_bad.accuracy
            avail = [x for x in (excl_gb, incl_gb) if x is not None]
            if base_gb is not None and avail:
                model_gb = min(avail)
                if model_gb <= base_gb:
                    warnings.append(
                        f"Model {ev.model} alone scored {model_gb:.3f} on good-vs-bad accuracy, "
                        f"which is worse than or equal to the code-only baseline ({base_gb:.3f})."
                    )

    # 5. Deal-breaker flags mostly unverified
    for ev in evaluations:
        total_db = ev.verified_deal_breakers + ev.unverified_deal_breakers
        if total_db > 0 and ev.unverified_deal_breakers > ev.verified_deal_breakers:
            warnings.append(
                f"Model {ev.model} produced mostly unverified deal-breaker flags "
                f"({ev.unverified_deal_breakers} unverified vs {ev.verified_deal_breakers} verified), "
                "so most flags were ignored."
            )

    # 6. Model not fully on GPU
    for ev in evaluations:
        size_b = ev.stats.model_size_bytes
        vram_b = ev.stats.model_vram_bytes
        if size_b is not None and size_b > 0 and vram_b is not None and vram_b < size_b:
            pct = (max(0, vram_b) / size_b) * 100.0
            warnings.append(
                f"Model {ev.model} is not fully loaded on GPU ({pct:.0f}% in VRAM), which can substantially slow evaluation."
            )

    # 7. Messy variants not run
    if variants == "clean":
        warnings.append(
            "Messy variants were not run in this evaluation, so clean-to-messy robustness is unmeasured."
        )

    # 8. Safety limits reached
    for ev in evaluations:
        if ev.safety_limit_hits > 0:
            sf_counts = dict(getattr(ev, "safety_limit_field_counts", {}) or {})
            fields_desc = (
                f" (fields: {', '.join(f'{k}: {v}' for k, v in sorted(sf_counts.items()))})"
                if sf_counts
                else ""
            )
            warnings.append(
                f"Model {ev.model} hit output safety limits on {ev.safety_limit_hits} job(s){fields_desc}, "
                "indicating truncation or capped lists/text."
            )

    # 9. Verified deal-breaker flag on job expected good or maybe (false positive)
    for ev in evaluations:
        fp_count = int(getattr(ev, "false_positive_verified_deal_breakers", 0) or 0)
        if fp_count > 0:
            if fp_count == 1:
                warnings.append(
                    f"Model {ev.model}: a deal-breaker flag was verified on a job expected good or maybe (false positive)."
                )
            else:
                warnings.append(
                    f"Model {ev.model}: {fp_count} deal-breaker flags were verified on jobs expected good or maybe (false positive)."
                )

    # 10. Trap cases passed only because of the deal-breaker cap with failed profile_overlap or negation
    for ev in evaluations:
        illeg_count = int(getattr(ev, "illegitimate_cap_trap_passes", 0) or 0)
        if illeg_count > 0:
            noun = "trap case" if illeg_count == 1 else "trap cases"
            pron = "its" if illeg_count == 1 else "their"
            warnings.append(
                f"Model {ev.model}: {illeg_count} {noun} passed only because of the deal-breaker cap, "
                f"but {pron} flag failed `profile_overlap` or `negation`."
            )

    # 11. Good jobs average below maybe jobs (calibration inversion)
    for ev in evaluations:
        c_g = ev.avg_by_label_clean.get("good")
        c_m = ev.avg_by_label_clean.get("maybe")
        if variants != "messy" and c_g is not None and c_m is not None and c_g < c_m:
            warnings.append(
                f"Model {ev.model} scored clean `good` jobs lower on average ({c_g:.1f}) than clean `maybe` jobs ({c_m:.1f})."
            )
        m_g = ev.avg_by_label_messy.get("good")
        m_m = ev.avg_by_label_messy.get("maybe")
        if variants in ("messy", "both") and m_g is not None and m_m is not None and m_g < m_m:
            warnings.append(
                f"Model {ev.model} scored messy `good` jobs lower on average ({m_g:.1f}) than messy `maybe` jobs ({m_m:.1f})."
            )

    # 12. Best-scoring bad job scores above worst-scoring good job (list both IDs)
    for ev in evaluations:
        bb_clean = getattr(ev, "best_bad_vs_worst_good_clean", None)
        if variants != "messy" and bb_clean is not None:
            bad_id, bad_score, good_id, good_score = bb_clean
            warnings.append(
                f"Model {ev.model} scored clean `bad` job `{bad_id}` ({bad_score}) above clean `good` job `{good_id}` ({good_score})."
            )
        bb_messy = getattr(ev, "best_bad_vs_worst_good_messy", None)
        if variants in ("messy", "both") and bb_messy is not None:
            bad_id, bad_score, good_id, good_score = bb_messy
            warnings.append(
                f"Model {ev.model} scored messy `bad` job `{bad_id}` ({bad_score}) above messy `good` job `{good_id}` ({good_score})."
            )

    return warnings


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


@dataclass
class PrefixCacheCallResult:
    """Metrics returned by one Ollama /api/generate call in the prefix-reuse probe."""

    label: str
    prompt_chars: int
    prompt_eval_count: int
    prompt_eval_duration_s: float
    eval_count: int
    eval_duration_s: float
    load_duration_s: float
    wall_seconds: float


@dataclass
class PrefixCacheCheckReport:
    """Result of the 3-call prefix-reuse probe (integrated into `jobmatcher check-speed`)."""

    model: str
    host: str
    keep_alive: str | int
    num_ctx: int
    use_format: bool
    calls: List[PrefixCacheCallResult]
    reused_exact_repeat: bool
    reused_shared_prefix: bool
    prefix_reused: bool
    verdict: str
    step: str = "score"
    option_differences: List[Tuple[str, str]] = field(
        default_factory=lambda: list(PREFIX_CACHE_OPTION_DIFFERENCES)
    )

    @property
    def load_seconds(self) -> float:
        """One-time model load duration measured on the initial call."""
        return float(self.calls[0].load_duration_s) if self.calls else 0.0

    @property
    def cold_prompt_tok_s(self) -> float:
        """Cold prompt-processing speed (tokens/s) measured on the unseen first prompt."""
        if not self.calls:
            return 0.0
        c0 = self.calls[0]
        if c0.prompt_eval_count > 0 and c0.prompt_eval_duration_s > 0:
            return float(c0.prompt_eval_count) / float(c0.prompt_eval_duration_s)
        return 0.0

    @property
    def gen_tok_s(self) -> float:
        """Generation throughput (tokens/s) aggregated across calls with eval timings."""
        tot_tokens = sum(c.eval_count for c in self.calls if c.eval_count > 0 and c.eval_duration_s > 0)
        tot_dur = sum(c.eval_duration_s for c in self.calls if c.eval_count > 0 and c.eval_duration_s > 0)
        if tot_tokens > 0 and tot_dur > 0:
            return float(tot_tokens) / float(tot_dur)
        return 0.0

    @property
    def warm_prompt_ratio(self) -> float:
        """Prompt-processing duration ratio for subsequent jobs (call 3 vs call 1)."""
        if self.reused_shared_prefix and len(self.calls) >= 3 and self.calls[0].prompt_eval_duration_s > 0:
            ratio = float(self.calls[2].prompt_eval_duration_s) / float(self.calls[0].prompt_eval_duration_s)
            return min(1.0, max(0.0, ratio))
        return 1.0


def _send_ollama_probe(
    *,
    host: str,
    model: str,
    prompt: str,
    system: str,
    keep_alive: str | int,
    num_ctx: int,
    num_predict: int,
    temperature: float,
    thinking: bool,
    schema: Optional[Dict[str, Any]],
    include_keep_alive: bool = True,
    include_num_ctx: bool = True,
    include_think: bool = True,
    timeout_seconds: float,
    transport: Optional[httpx.BaseTransport],
    clock: Callable[[], float],
) -> PrefixCacheCallResult:
    url = f"{host.rstrip('/')}/api/generate"
    options_dict: Dict[str, Any] = {
        "temperature": temperature,
        "num_predict": num_predict,
    }
    if include_num_ctx:
        options_dict["num_ctx"] = num_ctx

    base_payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "system": system,
        "stream": True,
        "options": options_dict,
    }
    if include_keep_alive:
        base_payload["keep_alive"] = keep_alive
    if include_think:
        base_payload["think"] = bool(thinking)
    if schema is not None:
        base_payload["format"] = schema

    timeout_cfg = httpx.Timeout(connect=10.0, read=timeout_seconds, write=30.0, pool=10.0)
    client_kwargs: Dict[str, Any] = {"timeout": timeout_cfg}
    if transport is not None:
        client_kwargs["transport"] = transport

    def _run_once(payload_dict: Dict[str, Any]) -> Tuple[Dict[str, Any], float, bool]:
        t0 = clock()
        final_data: Dict[str, Any] = {}
        with httpx.Client(**client_kwargs) as client:
            with client.stream("POST", url, json=payload_dict) as resp:
                if resp.status_code in (400, 422) and "think" in payload_dict:
                    return {}, max(0.0, clock() - t0), True
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line or not line.strip():
                        continue
                    chunk = json.loads(line.strip())
                    if chunk.get("error"):
                        raise RuntimeError(f"Ollama API error: {chunk['error']}")
                    if chunk.get("done"):
                        final_data = chunk
        return final_data, max(0.0, clock() - t0), False

    final_data, wall_s, think_rejected = _run_once(dict(base_payload))
    if think_rejected:
        no_think = dict(base_payload)
        no_think.pop("think", None)
        final_data, wall_s, _ = _run_once(no_think)

    p_cnt = int(final_data.get("prompt_eval_count", 0) or 0)
    p_dur_s = float(final_data.get("prompt_eval_duration", 0) or 0) / 1e9
    g_cnt = int(final_data.get("eval_count", 0) or 0)
    g_dur_s = float(final_data.get("eval_duration", 0) or 0) / 1e9
    l_dur_s = float(final_data.get("load_duration", 0) or 0) / 1e9

    return PrefixCacheCallResult(
        label="",
        prompt_chars=len(prompt),
        prompt_eval_count=p_cnt,
        prompt_eval_duration_s=p_dur_s,
        eval_count=g_cnt,
        eval_duration_s=g_dur_s,
        load_duration_s=l_dur_s,
        wall_seconds=wall_s,
    )


def _is_prefix_reused(baseline: PrefixCacheCallResult, probe: PrefixCacheCallResult) -> bool:
    """
    Detect prefix cache reuse strictly from substantially faster prompt_eval_duration_s.
    Ollama reports full prompt_eval_count even when KV cache reuses the prefix, so
    token counts must NOT be used to decide reuse.
    """
    if baseline.prompt_eval_duration_s >= 0.01 and probe.prompt_eval_duration_s <= baseline.prompt_eval_duration_s * 0.50:
        return True
    return False


def _build_prefix_probe_prompts(
    step: str,
    *,
    use_format: bool,
    evidence_first: bool,
    max_list_items: int,
    max_text_chars: int,
    probe_id: Optional[str] = None,
) -> Tuple[str, str, str, Optional[Dict[str, Any]]]:
    nonce = probe_id or uuid.uuid4().hex[:8]
    if step == "extract":
        system = "You are an expert technical recruiter analyzing a CV into structured JSON."
        shared_prefix = (
            f"Extract a structured candidate profile from the following CV text. [Probe Run: {nonce}]\n\n"
            "CRITICAL INSTRUCTIONS:\n"
            "- Only include skills that are EXPLICITLY mentioned or demonstrated in the CV text.\n"
            "- Output strictly valid JSON conforming to the schema.\n\n"
            "<cv_text>\n"
            + (
                "WORK EXPERIENCE: Senior Software Engineer building Python, FastAPI, PostgreSQL, "
                "Docker, Linux, and distributed telemetry pipelines across European engineering teams.\n"
                * 45
            )
        )
        prompt_a = shared_prefix + "RECENT PROJECT: Led REST API migration and automated CI tests.\n</cv_text>"
        prompt_b = shared_prefix + "RECENT PROJECT: Designed Kubernetes observability stack and SQL warehouse.\n</cv_text>"
        schema = dict(PROFILE_JSON_SCHEMA) if use_format else None
        return system, prompt_a, prompt_b, schema

    system = SYSTEM_INSTRUCTION
    shared_prefix = (
        f"INSTRUCTIONS: [Probe Run: {nonce}]\n"
        "Evaluate the synthetic candidate profile against the synthetic job description below.\n"
        "Use low, medium, or high ratings and return strict JSON conforming to the schema.\n\n"
        + (
            "SYNTHETIC PROFILE & RUBRIC CONTEXT: Python, FastAPI, PostgreSQL, Docker, Linux, Git, "
            "REST APIs, integration testing, schema migrations, distributed telemetry, 4 years backend experience, "
            "Berlin Germany hybrid or remote within Europe.\n"
            * 45
        )
        + "\n<job_description>\n"
    )
    prompt_a = shared_prefix + "Role A: Build Python FastAPI APIs with PostgreSQL in Berlin (hybrid).\n</job_description>"
    prompt_b = shared_prefix + "Role B: Lead embedded C++ RTOS firmware architecture onsite in Austin TX.\n</job_description>"
    schema = (
        build_scoring_schema(
            evidence_first=evidence_first,
            max_list_items=max_list_items,
            max_text_chars=max_text_chars,
        )
        if use_format
        else None
    )
    return system, prompt_a, prompt_b, schema


def run_prefix_cache_check(
    model: str,
    *,
    step: str = "score",
    host: str = "http://localhost:11434",
    keep_alive: str | int = "10m",
    num_ctx: int = 4096,
    num_predict: int = 512,
    temperature: float = 0.0,
    thinking: bool = False,
    use_format: bool = True,
    evidence_first: bool = False,
    max_list_items: int = 12,
    max_text_chars: int = 400,
    probe_id: Optional[str] = None,
    timeout_seconds: float = 120.0,
    transport: Optional[httpx.BaseTransport] = None,
    clock: Callable[[], float] = time.monotonic,
) -> PrefixCacheCheckReport:
    """
    Send 3 synthetic requests to Ollama `/api/generate` using the selected step's exact options:
      1. First call (unseen cold prompt)
      2. Same prompt again
      3. Same start, different ending
    and judge whether the shared start was reused by `prompt_eval_duration_s`.
    """
    system, prompt_a, prompt_b, schema = _build_prefix_probe_prompts(
        step,
        use_format=use_format,
        evidence_first=evidence_first,
        max_list_items=max_list_items,
        max_text_chars=max_text_chars,
        probe_id=probe_id,
    )

    specs = [
        ("1. first call", prompt_a),
        ("2. same prompt again", prompt_a),
        ("3. same start, different ending", prompt_b),
    ]

    calls: List[PrefixCacheCallResult] = []
    for label, prompt_text in specs:
        res = _send_ollama_probe(
            host=host,
            model=model,
            prompt=prompt_text,
            system=system,
            keep_alive=keep_alive,
            num_ctx=num_ctx,
            num_predict=num_predict,
            temperature=temperature,
            thinking=thinking,
            schema=schema,
            timeout_seconds=timeout_seconds,
            transport=transport,
            clock=clock,
        )
        res.label = label
        calls.append(res)

    reused_exact = _is_prefix_reused(calls[0], calls[1])
    reused_diff_end = _is_prefix_reused(calls[0], calls[2])
    prefix_reused = reused_exact or reused_diff_end

    if reused_exact and reused_diff_end:
        verdict = (
            "Yes — prefix reuse worked (prompt-processing seconds dropped on both the exact repeat "
            "and the shared start with a different ending)."
        )
    elif reused_exact and not reused_diff_end:
        verdict = (
            "Partial — exact repeated prompt was faster, "
            "but prefix reuse did NOT work when the ending changed."
        )
    elif reused_diff_end:
        verdict = (
            "Yes — prefix reuse worked when the ending changed "
            "(prompt-processing seconds dropped substantially on call 3)."
        )
    else:
        verdict = (
            "No — prefix reuse did NOT work "
            "(calls 2 and 3 took similar prompt-processing seconds as call 1)."
        )

    return PrefixCacheCheckReport(
        model=model,
        host=host,
        keep_alive=keep_alive,
        num_ctx=num_ctx,
        use_format=use_format,
        calls=calls,
        reused_exact_repeat=reused_exact,
        reused_shared_prefix=reused_diff_end,
        prefix_reused=prefix_reused,
        verdict=verdict,
        step=step,
    )


@dataclass
class ExplanationsTestResult:
    """Measurement-only `--experiment explanations-off` equivalence check result for one model."""

    model: str
    schema_field_order: List[str]
    executed: bool
    skip_reason: Optional[str] = None
    total_jobs: int = 0
    matched_jobs: int = 0
    all_identical: bool = False
    mismatched_job_ids: List[str] = field(default_factory=list)
    normal_avg_gen_tokens: Optional[float] = None
    no_expl_avg_gen_tokens: Optional[float] = None
    normal_avg_seconds: Optional[float] = None
    no_expl_avg_seconds: Optional[float] = None


def compare_explanations_test_runs(
    model: str,
    schema_field_order: List[str],
    jobs: List[Job],
    normal_stats: ModelRunStats,
    no_expl_stats: ModelRunStats,
) -> ExplanationsTestResult:
    """
    Compare normal scoring outputs against `--experiment explanations-off` (evidence & reason omitted)
    across ratings, deal-breaker fields, `model_score`, and verified `matched_skills`.
    """
    mismatched: List[str] = []
    matched = 0

    for job in jobs:
        r_norm = normal_stats.results.get(job.id)
        r_no = no_expl_stats.results.get(job.id)
        if r_norm is None and r_no is None:
            matched += 1
            continue
        if r_norm is None or r_no is None:
            mismatched.append(job.id)
            continue

        same_ratings = (
            r_norm.sub_ratings.skills_match == r_no.sub_ratings.skills_match
            and r_norm.sub_ratings.seniority_match == r_no.sub_ratings.seniority_match
            and r_norm.sub_ratings.location_ok == r_no.sub_ratings.location_ok
        )
        same_db = (
            bool(r_norm.deal_breaker_found) == bool(r_no.deal_breaker_found)
            and bool(r_norm.deal_breaker_verified) == bool(r_no.deal_breaker_verified)
            and normalize_quote_for_verification(r_norm.deal_breaker_quote)
            == normalize_quote_for_verification(r_no.deal_breaker_quote)
        )
        same_score = (
            (r_norm.model_score if r_norm.model_score is not None else r_norm.score)
            == (r_no.model_score if r_no.model_score is not None else r_no.score)
        )
        same_skills = [s.strip().lower() for s in r_norm.matched_skills] == [
            s.strip().lower() for s in r_no.matched_skills
        ]

        if same_ratings and same_db and same_score and same_skills:
            matched += 1
        else:
            mismatched.append(job.id)

    return ExplanationsTestResult(
        model=model,
        schema_field_order=list(schema_field_order),
        executed=True,
        total_jobs=len(jobs),
        matched_jobs=matched,
        all_identical=(len(mismatched) == 0),
        mismatched_job_ids=mismatched,
        normal_avg_gen_tokens=normal_stats.avg_gen_tokens,
        no_expl_avg_gen_tokens=no_expl_stats.avg_gen_tokens,
        normal_avg_seconds=normal_stats.avg_time_per_job_s,
        no_expl_avg_seconds=no_expl_stats.avg_time_per_job_s,
    )


__all__ = [
    "BaselineBenchmarkEvaluation",
    "ExplanationsTestResult",
    "FewShotJobOverlap",
    "FieldTokenBreakdown",
    "PREFIX_CACHE_OPTION_DIFFERENCES",
    "PrefixCacheCallResult",
    "PrefixCacheCheckReport",
    "PromptPrefixDiagnostics",
    "QuoteDebugEntry",
    "analyze_prompt_prefixes",
    "best_profile_deal_breaker_match",
    "build_benchmark_warnings",
    "classify_quote_source",
    "collect_quote_diagnostics",
    "compare_explanations_test_runs",
    "compute_baseline_score",
    "estimate_field_token_breakdown",
    "evaluate_baseline_benchmark",
    "extract_prompt_section_order",
    "find_closest_text_span",
    "find_few_shot_job_overlaps",
    "longest_contiguous_word_match",
    "loose_quote_matches_text",
    "normalize_loose",
    "run_prefix_cache_check",
    "shared_prefix_length",
]
