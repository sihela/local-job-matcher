"""Skill verification and alias mapping against text."""

from __future__ import annotations

import re
from typing import Dict, List, Set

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
        # Check if skill matches any canonical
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


def filter_verified_skills(skills: List[str], text: str) -> List[str]:
    """Return only skills that actually appear in the text (with alias resolution)."""
    if not text:
        return []
    return [s for s in skills if verify_skill_in_text(s, text)]
