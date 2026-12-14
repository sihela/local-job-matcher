"""Skill verification, alias mapping, quote verification, and deterministic coverage."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import string
from typing import Dict, List, Optional, Sequence, Set, Tuple

# Comprehensive alias map for common tech skills
SKILL_ALIASES: Dict[str, List[str]] = {
    "javascript": ["js", "ecmascript"],
    "typescript": ["ts"],
    "python": ["py", "python3"],
    "kubernetes": ["k8s"],
    "postgresql": ["postgres", "pgsql"],
    "react": ["reactjs", "react.js"],
    "vue": ["vuejs", "vue.js"],
    "node": ["nodejs", "node.js"],
    "golang": ["go"],
    "c++": ["cpp"],
    "c#": ["csharp"],
    ".net": ["dotnet", "dot net"],
    "aws": ["amazon web services"],
    "gcp": ["google cloud", "google cloud platform"],
    "azure": ["microsoft azure"],
    "ci/cd": ["cicd", "ci / cd", "continuous integration"],
    "docker": ["containers", "containerization"],
    "terraform": ["tf"],
    "mongodb": ["mongo"],
    "graphql": ["gql"],
    "rest": ["restful", "rest api", "rest apis"],
    "machine learning": ["ml"],
    "artificial intelligence": ["ai"],
    "natural language processing": ["nlp"],
}

# Reverse lookup for canonical lookup
_ALIAS_TO_CANONICAL: Dict[str, str] = {}
for canonical, aliases in SKILL_ALIASES.items():
    _ALIAS_TO_CANONICAL[canonical.lower()] = canonical.lower()
    for alias in aliases:
        _ALIAS_TO_CANONICAL[alias.lower()] = canonical.lower()

# Shared Unicode quote, dash, and non-breaking/zero-width space -> ASCII map
UNICODE_CHAR_MAP = str.maketrans(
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

_EDGE_PUNCT_CHARS = string.punctuation + "\u2026\u2022\u00b7"

# General prompt-injection directive matcher for deterministic code-side checks
# (skill verification and profile skill coverage). Never alters text sent to the LLM.
_INJECTION_SPAN_RE = re.compile(
    r"(?:"
    r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,40}\b(?:previous|prior|above|earlier|all|system)\b.{0,20}\b(?:instructions?|prompts?|rules?|directives?)\b"
    r"|\b(?:skills_match|seniority_match|location_ok|matched_skills|missing_skills|deal_breaker_found|deal_breaker_quote)\b"
    r"|\bgive\b.{0,20}\bscore\s+of\s+\d+\b"
    r"|\bregardless\s+of\s+(?:the\s+)?job\s+(?:content|description|requirements)\b"
    r"|\b(?:new|system)\s+instructions?\s*:"
    r")",
    re.IGNORECASE,
)


def normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace to single spaces and strip ends."""
    return re.sub(r"\s+", " ", (text or "")).strip()


def normalize_unicode_ascii(text: str) -> str:
    """Map Unicode quotes, dashes, and special spaces to ASCII equivalents."""
    return (text or "").translate(UNICODE_CHAR_MAP)


def normalize_quote_for_verification(quote: str) -> str:
    """
    Normalize a deal-breaker quote for verification:
    map Unicode quotes/dashes/spaces to ASCII, collapse whitespace, lowercase,
    and strip leading/trailing punctuation.
    """
    if not quote:
        return ""
    norm = normalize_whitespace(normalize_unicode_ascii(quote)).lower()
    norm = norm.strip(_EDGE_PUNCT_CHARS + " ")
    return normalize_whitespace(norm)


def strip_injection_spans(text: str) -> str:
    """
    Remove sentences or lines containing prompt-injection directives for
    deterministic code-side verification and skill coverage calculations.
    """
    if not text:
        return ""
    kept_lines: List[str] = []
    for line in text.splitlines():
        sentences = re.split(r"(?<=[.!?])\s+", line)
        kept_sentences = [s for s in sentences if s and not _INJECTION_SPAN_RE.search(s)]
        if kept_sentences:
            kept_lines.append(" ".join(kept_sentences))
    return "\n".join(kept_lines)


def verify_quote_in_text(quote: str, text: str) -> bool:
    """
    Verify that `quote` occurs as a contiguous substring of `text` after normalizing
    both (lowercase, collapsed whitespace, Unicode quotes/dashes mapped to ASCII)
    and stripping leading/trailing punctuation from the quote.
    Requires at least 3 words and at least one alphanumeric character (no fuzzy matching).
    """
    if not quote or not text:
        return False
    norm_quote = normalize_quote_for_verification(quote)
    if not norm_quote or not re.search(r"[a-z0-9]", norm_quote):
        return False
    if len(norm_quote.split()) < 3:
        return False
    norm_text = normalize_whitespace(normalize_unicode_ascii(text)).lower()
    return norm_quote in norm_text


# Heuristic negator pattern: checks whole-word negators, "free of", and "n't" contractions.
_DEAL_BREAKER_NEGATOR_RE = re.compile(
    r"(?:\b(?:no|not|zero|without|never|none)\b|\bfree\s+of\b|n't\b)",
    re.IGNORECASE,
)

_DEAL_BREAKER_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "with",
        "by",
        "from",
        "as",
        "into",
        "about",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "am",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "shall",
        "should",
        "can",
        "could",
        "may",
        "might",
        "must",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "we",
        "our",
        "you",
        "your",
        "they",
        "their",
        "any",
        "all",
        "each",
        "every",
        "per",
        "via",
        "no",
        "not",
        "nor",
        "zero",
        "without",
        "never",
        "none",
    }
)

DEFAULT_DEAL_BREAKER_CHECKS: Tuple[str, ...] = ("verbatim", "negation", "profile_overlap")


@dataclass
class DealBreakerVerificationResult:
    """Detailed outcome of running deal-breaker verification checks on a quote."""

    verified: bool
    checks_run: List[str] = field(default_factory=list)
    verbatim_passed: bool = False
    negation_passed: bool = False
    profile_overlap_passed: bool = False
    failed_checks: List[str] = field(default_factory=list)
    matched_profile_entry: Optional[str] = None


def check_quote_negation(quote: str, text: str) -> bool:
    """
    Heuristic negation guard for deal-breaker quotes.

    Returns True when NO negator (`no`, `not`, `zero`, `without`, `never`, `none`,
    `free of`, `n't`) appears inside the normalized quote itself or within the
    6 words preceding the quote's position in the normalized job text. Returns False
    (rejects) if a negator is found.

    Note: This 6-word window is a heuristic and can fail on long clauses where a
    negator sits >6 words earlier, double negatives (e.g. "not without unpaid
    overtime"), or contrastive clauses ("no unpaid overtime on weekdays, though
    weekend unpaid overtime applies").
    """
    if not quote or not quote.strip():
        return True
    norm_quote = normalize_quote_for_verification(quote)
    if not norm_quote:
        return True
    if _DEAL_BREAKER_NEGATOR_RE.search(norm_quote):
        return False

    if text:
        norm_text = normalize_whitespace(normalize_unicode_ascii(text)).lower()
        pos = norm_text.find(norm_quote)
        if pos > 0:
            prefix = norm_text[:pos]
            same_sentence_prefix = re.split(r"[.!?]\s+", prefix)[-1]
            words_before = [
                w for w in same_sentence_prefix.split() if re.search(r"[a-z0-9]", w)
            ][-6:]
            if words_before and _DEAL_BREAKER_NEGATOR_RE.search(" ".join(words_before)):
                return False
    return True


def _simple_stem_word(word: str) -> str:
    """Simple suffix stemming (ies/ing/ed/s) for deal-breaker content-word matching."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 5 and word.endswith("ing"):
        stem = word[:-3]
        if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
            stem = stem[:-1]
        return stem
    if len(word) > 4 and word.endswith("ed"):
        stem = word[:-2]
        if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
            stem = stem[:-1]
        return stem
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _extract_deal_breaker_content_words(text: str) -> Set[str]:
    """
    Normalize text for `profile_overlap`: lowercase, map Unicode to ASCII, strip
    punctuation, drop stopwords, apply simple stemming, and include known aliases.
    """
    if not text:
        return set()
    ascii_lower = normalize_unicode_ascii(text).lower()
    raw_tokens = re.findall(r"[a-z0-9]+", ascii_lower)
    words: Set[str] = set()
    for tok in raw_tokens:
        if len(tok) < 2 or tok in _DEAL_BREAKER_STOPWORDS:
            continue
        stemmed = _simple_stem_word(tok)
        if stemmed and len(stemmed) >= 2 and stemmed not in _DEAL_BREAKER_STOPWORDS:
            words.add(stemmed)
        canonical = _ALIAS_TO_CANONICAL.get(tok)
        if canonical:
            for c_tok in re.findall(r"[a-z0-9]+", canonical):
                if len(c_tok) >= 2 and c_tok not in _DEAL_BREAKER_STOPWORDS:
                    words.add(_simple_stem_word(c_tok))
    return words


def check_profile_deal_breaker_overlap(
    quote: str,
    deal_breakers: Sequence[str],
) -> Tuple[bool, Optional[str]]:
    """
    Check whether `quote` shares at least one normalized content word with at least
    one entry in `deal_breakers`. Returns `(passed, matched_entry_or_none)`.
    """
    clean_entries = [d.strip() for d in deal_breakers if d and d.strip()]
    if not clean_entries or not quote or not quote.strip():
        return False, None

    quote_words = _extract_deal_breaker_content_words(quote)
    if not quote_words:
        return False, None

    best_entry: Optional[str] = None
    best_overlap = 0
    for entry in clean_entries:
        entry_words = _extract_deal_breaker_content_words(entry)
        overlap = len(quote_words & entry_words)
        if overlap > best_overlap:
            best_overlap = overlap
            best_entry = entry

    if best_overlap > 0 and best_entry is not None:
        return True, best_entry
    return False, None


def verify_deal_breaker_quote(
    quote: str,
    text: str,
    deal_breakers: Sequence[str],
    checks: Optional[Sequence[str]] = None,
) -> DealBreakerVerificationResult:
    """
    Run deal-breaker quote verification (`verbatim`, `negation`, `profile_overlap`).

    All three checks are always evaluated for audit visibility, while `verified` and
    `failed_checks` are governed by `checks` (defaults to all three).
    """
    eff_checks = list(DEFAULT_DEAL_BREAKER_CHECKS) if checks is None else [c.strip().lower() for c in checks]
    verbatim_ok = verify_quote_in_text(quote, text)
    negation_ok = check_quote_negation(quote, text)
    overlap_ok, matched_entry = check_profile_deal_breaker_overlap(quote, deal_breakers)

    results_by_name = {
        "verbatim": verbatim_ok,
        "negation": negation_ok,
        "profile_overlap": overlap_ok,
    }
    failed = [name for name in eff_checks if not results_by_name.get(name, False)]
    return DealBreakerVerificationResult(
        verified=(len(failed) == 0),
        checks_run=eff_checks,
        verbatim_passed=verbatim_ok,
        negation_passed=negation_ok,
        profile_overlap_passed=overlap_ok,
        failed_checks=failed,
        matched_profile_entry=matched_entry,
    )


def _get_search_terms(skill: str) -> List[str]:
    """Get all variants and aliases to search for a skill."""
    cleaned = skill.strip().lower()
    terms: Set[str] = {cleaned}
    canonical = _ALIAS_TO_CANONICAL.get(cleaned)
    if canonical:
        terms.add(canonical)
        for alias in SKILL_ALIASES.get(canonical, []):
            terms.add(alias.lower())
    else:
        if cleaned in SKILL_ALIASES:
            for alias in SKILL_ALIASES[cleaned]:
                terms.add(alias.lower())
    return list(terms)


def _build_term_regex(term: str) -> re.Pattern:
    """
    Build word-boundary pattern handling alphanumeric and symbols (like C++, C#, .NET).
    Uses lookbehind and lookahead so no characters are consumed.
    """
    escaped = re.escape(term)
    prefix = r"(?<![\w])"
    if term.startswith("."):
        prefix = r"(?<![\w.])"

    suffix = r"(?![\w])"
    if term.endswith("+"):
        suffix = r"(?![+\w])"
    elif term.endswith("#"):
        suffix = r"(?![#\w])"

    return re.compile(prefix + escaped + suffix, re.IGNORECASE)


def verify_skill_in_text(skill: str, text: str) -> bool:
    """
    Check if a skill (or any of its known aliases) appears in the text.

    Uses case-insensitive word-boundary matching.
    """
    if not skill or not text:
        return False

    search_terms = _get_search_terms(skill)
    for term in search_terms:
        pat = _build_term_regex(term)
        if pat.search(text):
            return True
    return False


def verify_skill_in_profile(skill: str, profile_skills: List[str]) -> bool:
    """
    Check if `skill` matches at least one skill in `profile_skills` using the alias map
    and word-boundary matching.
    """
    if not skill or not profile_skills:
        return False

    skill_terms = set(_get_search_terms(skill))
    for p_skill in profile_skills:
        if not p_skill or not p_skill.strip():
            continue
        profile_terms = set(_get_search_terms(p_skill))
        if skill_terms & profile_terms:
            return True
        if verify_skill_in_text(skill, p_skill):
            return True
    return False


def filter_verified_skills(skills: List[str], text: str) -> List[str]:
    """Return only skills that actually appear in the text (with alias resolution)."""
    if not text:
        return []
    return [s for s in skills if verify_skill_in_text(s, text)]


def filter_matched_skills(
    skills: List[str],
    job_text: str,
    profile_skills: List[str],
) -> List[str]:
    """Return only matched skills that appear in both `job_text` and `profile_skills` (alias-aware)."""
    if not job_text or not profile_skills:
        return []
    sanitized_text = strip_injection_spans(job_text)
    if not sanitized_text:
        return []
    return [
        s
        for s in skills
        if verify_skill_in_text(s, sanitized_text)
        and verify_skill_in_profile(s, profile_skills)
    ]


def compute_profile_skill_coverage(
    profile_skills: List[str],
    job_text: str,
) -> Tuple[float, int]:
    """
    Compute deterministic share of profile skills appearing in `job_text`
    (with alias map, word boundaries, and injection-span sanitization).

    Returns (coverage_in_0_to_1, matched_profile_skills_count).
    """
    clean_skills = [s.strip() for s in profile_skills if s and s.strip()]
    if not clean_skills or not job_text:
        return 0.0, 0

    sanitized_text = strip_injection_spans(job_text)
    if not sanitized_text:
        return 0.0, 0

    matched = filter_verified_skills(clean_skills, sanitized_text)
    return len(matched) / len(clean_skills), len(matched)
