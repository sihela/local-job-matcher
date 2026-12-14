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

DEFAULT_GENERIC_DEAL_BREAKER_TERMS: Tuple[str, ...] = (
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

_CLAUSE_PUNCT_BOUNDARIES: frozenset[str] = frozenset({",", ";", ":", ".", "!", "?"})
_CLAUSE_CONJUNCTIONS: frozenset[str] = frozenset({"and", "but", "while", "however", "although"})
_SINGLE_NEGATORS: frozenset[str] = frozenset({"no", "not", "zero", "without", "never", "none"})
_POST_NEGATION_PREDICATES: frozenset[str] = frozenset({"required", "needed", "expected", "necessary"})
_NEGATION_TOKEN_RE = re.compile(r"[a-z0-9]+n't\b|[a-z0-9]+|[.,;:!?]")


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
    matched_anchor_words: List[str] = field(default_factory=list)


def _tokenize_for_negation(text: str) -> List[str]:
    """Tokenize lowercase ASCII text into word/contraction tokens and clause punctuation."""
    if not text:
        return []
    ascii_lower = normalize_unicode_ascii(text).lower()
    return _NEGATION_TOKEN_RE.findall(ascii_lower)


def _token_content_stems(tok: str) -> Set[str]:
    """Return stemmed content words (+ known skill alias stems) for a single token."""
    if not tok or len(tok) < 2 or tok in _DEAL_BREAKER_STOPWORDS or tok in _CLAUSE_PUNCT_BOUNDARIES:
        return set()
    stems: Set[str] = set()
    stemmed = _simple_stem_word(tok)
    if stemmed and len(stemmed) >= 2 and stemmed not in _DEAL_BREAKER_STOPWORDS:
        stems.add(stemmed)
    canonical = _ALIAS_TO_CANONICAL.get(tok)
    if canonical:
        for c_tok in re.findall(r"[a-z0-9]+", canonical):
            if len(c_tok) >= 2 and c_tok not in _DEAL_BREAKER_STOPWORDS:
                stems.add(_simple_stem_word(c_tok))
    return stems


def _contains_negator(words: Sequence[str]) -> bool:
    """Return True if a word sequence contains any single-word negator, n't form, 'free of', or 'no longer'."""
    prev: Optional[str] = None
    for w in words:
        if w in _SINGLE_NEGATORS or w.endswith("n't"):
            return True
        if prev == "free" and w == "of":
            return True
        if prev == "no" and w == "longer":
            return True
        prev = w
    return False


def _is_negated_after_anchor(tokens: Sequence[str], anchor_idx: int) -> bool:
    """
    Return True when an anchor occurrence is followed within the same clause by a negator
    within 3 words after the anchor AND that negator is followed by
    `required`/`needed`/`expected`/`necessary`.

    Example: `"on-call is not required"`, `"on-call duties are not needed"`,
    `"on-call is no longer expected"`.
    Counterexample: `"work unpaid overtime during quarterly release freezes ... without additional pay"`
    returns False because `"without"` is neither within 3 words nor followed by a target predicate.
    """
    same_clause_after: List[str] = []
    for tok in tokens[anchor_idx + 1 :]:
        if tok in _CLAUSE_PUNCT_BOUNDARIES or tok in _CLAUSE_CONJUNCTIONS:
            break
        same_clause_after.append(tok)

    if len(same_clause_after) < 2:
        return False

    limit = min(3, len(same_clause_after))
    for i in range(limit):
        tok = same_clause_after[i]
        next_tok = same_clause_after[i + 1] if i + 1 < len(same_clause_after) else ""
        neg_end: Optional[int] = None
        if tok == "free" and next_tok == "of":
            neg_end = i + 2
        elif tok == "no" and next_tok == "longer":
            neg_end = i + 2
        elif tok in _SINGLE_NEGATORS or tok.endswith("n't"):
            neg_end = i + 1

        if neg_end is not None and neg_end < len(same_clause_after):
            # Look within 3 words after the negator in the same clause for required/needed/expected/necessary.
            tail = same_clause_after[neg_end : neg_end + 3]
            if any(t in _POST_NEGATION_PREDICATES for t in tail):
                return True
    return False


def _pre_quote_same_clause_words(quote: str, text: str) -> List[str]:
    """Return up to 6 word tokens from `text` immediately preceding `quote` within the same clause."""
    if not text or not quote:
        return []
    norm_quote = normalize_quote_for_verification(quote)
    if not norm_quote:
        return []
    norm_text = normalize_whitespace(normalize_unicode_ascii(text)).lower()
    pos = norm_text.find(norm_quote)
    if pos <= 0:
        return []
    prefix_tokens = _tokenize_for_negation(norm_text[:pos])
    same_clause: List[str] = []
    for tok in reversed(prefix_tokens):
        if tok in _CLAUSE_PUNCT_BOUNDARIES or tok in _CLAUSE_CONJUNCTIONS:
            break
        same_clause.append(tok)
        if len(same_clause) >= 6:
            break
    same_clause.reverse()
    return same_clause


def check_quote_negation(
    quote: str,
    text: str,
    anchor_words: Optional[Sequence[str]] = None,
) -> bool:
    """
    Anchor-scoped, same-clause negation guard for deal-breaker quotes.

    Algorithm:
    1. Determine anchor terms (stemmed content words matched from `profile_overlap`, or
       all content words in the quote when `anchor_words` is not provided/empty).
    2. Find each occurrence of an anchor term in the tokenized quote.
    3. For each occurrence, inspect up to 4 words immediately BEFORE it within the same
       clause (stopping at `,`, `;`, `:`, `.`, `!`, `?`, or `and`, `but`, `while`,
       `however`, `although`). If the occurrence sits in the quote's opening clause
       with fewer than 4 words before it inside the quote (e.g. quote starts cleanly
       with the deal-breaker noun phrase), also inspect up to 6 same-clause words of
       `text` immediately preceding the quote.
    4. Also treat `<anchor> ... <negator within 3 words> ... required/needed/expected/necessary`
       (within the same clause) as negated. Negators after an anchor without one of those
       predicates are ignored.
    5. Reject (`False`) ONLY if EVERY anchor occurrence in the quote is negated.

    Heuristic limits: can still miss negation if a negator sits >4 words before an anchor,
    across complex nested clauses or parentheticals, or on passive/idiomatic phrasing not
    listed in `{required, needed, expected, necessary}`.
    """
    if not quote or not quote.strip():
        return True
    tokens = _tokenize_for_negation(quote)
    if not tokens:
        return True

    if anchor_words:
        anchors: Set[str] = set()
        for w in anchor_words:
            stemmed = _simple_stem_word(str(w).strip().lower())
            if stemmed:
                anchors.add(stemmed)
    else:
        anchors = _extract_deal_breaker_content_words(quote)

    if not anchors:
        return True

    pre_quote_words = _pre_quote_same_clause_words(quote, text)

    anchor_positions: List[int] = []
    for idx, tok in enumerate(tokens):
        next_tok = tokens[idx + 1] if idx + 1 < len(tokens) else ""
        prev_tok = tokens[idx - 1] if idx > 0 else ""
        if (
            tok in _SINGLE_NEGATORS
            or tok.endswith("n't")
            or (tok == "free" and next_tok == "of")
            or (tok == "no" and next_tok == "longer")
            or (tok == "longer" and prev_tok == "no")
        ):
            continue
        if _token_content_stems(tok) & anchors:
            anchor_positions.append(idx)
    if not anchor_positions:
        return True

    all_negated = True
    for idx in anchor_positions:
        before_in_clause: List[str] = []
        hit_boundary_in_quote = False
        for k in range(idx - 1, -1, -1):
            t = tokens[k]
            if t in _CLAUSE_PUNCT_BOUNDARIES or t in _CLAUSE_CONJUNCTIONS:
                hit_boundary_in_quote = True
                break
            before_in_clause.append(t)
            if len(before_in_clause) >= 4:
                break
        before_in_clause.reverse()

        window_before = list(before_in_clause)
        if not hit_boundary_in_quote and len(before_in_clause) < 4 and pre_quote_words:
            window_before = (pre_quote_words + before_in_clause)[-(6 + len(before_in_clause)) :]

        negated_before = _contains_negator(window_before)
        negated_after = _is_negated_after_anchor(tokens, idx)
        if not (negated_before or negated_after):
            all_negated = False
            break

    return not all_negated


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


def _normalize_generic_terms(generic_terms: Optional[Sequence[str]]) -> Set[str]:
    """Normalize configured generic deal-breaker terms to stemmed content words."""
    terms = DEFAULT_GENERIC_DEAL_BREAKER_TERMS if generic_terms is None else generic_terms
    normalized: Set[str] = set()
    for term in terms:
        if not term:
            continue
        ascii_low = normalize_unicode_ascii(str(term)).lower().strip()
        if not ascii_low:
            continue
        for tok in re.findall(r"[a-z0-9]+", ascii_low):
            if len(tok) >= 2 and tok not in _DEAL_BREAKER_STOPWORDS:
                normalized.add(_simple_stem_word(tok))
        compact = re.sub(r"[^a-z0-9]+", "", ascii_low)
        if len(compact) >= 2 and compact not in _DEAL_BREAKER_STOPWORDS:
            normalized.add(_simple_stem_word(compact))
    return normalized


def _analyze_profile_deal_breaker_overlap(
    quote: str,
    deal_breakers: Sequence[str],
    generic_terms: Optional[Sequence[str]] = None,
) -> Tuple[bool, Optional[str], Set[str]]:
    """
    Tightened profile deal-breaker overlap check:
    - Computes `coverage = len(matched_content_words) / len(entry_content_words)`.
    - Requires `coverage >= 0.5` AND at least one matched content word NOT in `generic_terms`.
    - Returns `(passed, best_matching_entry, union_of_matched_anchor_stems)`.
    """
    clean_entries = [d.strip() for d in deal_breakers if d and d.strip()]
    if not clean_entries or not quote or not quote.strip():
        return False, None, set()

    quote_words = _extract_deal_breaker_content_words(quote)
    if not quote_words:
        return False, None, set()

    norm_generic = _normalize_generic_terms(generic_terms)
    best_entry: Optional[str] = None
    best_rank: Tuple[int, float, int, int] = (-1, -1.0, -1, 0)
    qualifying_anchors: Set[str] = set()

    for idx, entry in enumerate(clean_entries):
        entry_words = _extract_deal_breaker_content_words(entry)
        if not entry_words:
            continue
        matched = quote_words & entry_words
        if not matched:
            continue
        coverage = len(matched) / len(entry_words)
        non_generic = matched - norm_generic
        if coverage < 0.5 or not non_generic:
            continue
        qualifying_anchors.update(matched)
        rank = (len(non_generic), coverage, len(matched), -idx)
        if rank > best_rank:
            best_rank = rank
            best_entry = entry

    if best_entry is not None:
        return True, best_entry, qualifying_anchors
    return False, None, set()


def check_profile_deal_breaker_overlap(
    quote: str,
    deal_breakers: Sequence[str],
    generic_terms: Optional[Sequence[str]] = None,
) -> Tuple[bool, Optional[str]]:
    """
    Check whether `quote` matches at least one entry in `deal_breakers` with
    `coverage >= 0.5` and at least one non-generic matched content word.
    Returns `(passed, best_matched_entry_or_none)`.
    """
    passed, best_entry, _ = _analyze_profile_deal_breaker_overlap(
        quote, deal_breakers, generic_terms=generic_terms
    )
    return passed, best_entry


def verify_deal_breaker_quote(
    quote: str,
    text: str,
    deal_breakers: Sequence[str],
    checks: Optional[Sequence[str]] = None,
    generic_terms: Optional[Sequence[str]] = None,
) -> DealBreakerVerificationResult:
    """
    Run deal-breaker quote verification (`verbatim`, `negation`, `profile_overlap`).

    All three checks are always evaluated for audit visibility, while `verified` and
    `failed_checks` are governed by `checks` (defaults to all three).
    """
    eff_checks = list(DEFAULT_DEAL_BREAKER_CHECKS) if checks is None else [c.strip().lower() for c in checks]
    verbatim_ok = verify_quote_in_text(quote, text)
    overlap_ok, matched_entry, anchor_stems = _analyze_profile_deal_breaker_overlap(
        quote, deal_breakers, generic_terms=generic_terms
    )
    negation_ok = check_quote_negation(quote, text, anchor_words=sorted(anchor_stems) if anchor_stems else None)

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
        matched_anchor_words=sorted(anchor_stems),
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
