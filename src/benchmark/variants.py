"""Deterministic seeded messy and buried job-description variants for benchmarking."""

from __future__ import annotations

import html
import random
from typing import List, Literal
from src.models import Job

VariantMode = Literal["clean", "messy", "both"]

BURIED_BASE_IDS = ("bench-01", "bench-02", "bench-11")

_INTRO_SENTENCES = [
    "{company} builds dependable software products for modern European enterprises and growing teams.",
    "We partner closely with customers across product, engineering, and operations to solve daily workflow challenges.",
    "Our culture prizes calm written communication, thorough engineering reviews, and steady long-term craftsmanship.",
    "Team members collaborate across transparent quarterly plans with clear expectations and zero surprise crunch.",
    "Every squad owns its architecture end to end—from design documents and automated tests to production telemetry.",
    "We believe diverse perspectives lead to better software decisions and welcoming engineering environments.",
    "Regular technical brown-bag sessions give engineers space to share lessons on reliability, tooling, and testing.",
    "Our offices and remote hubs prioritize ergonomic workspaces, flexible schedules, and uninterrupted focus time.",
]

_OUTRO_PARAGRAPHS = [
    (
        "BENEFITS & PERKS: Competitive compensation packages, 30 days of annual paid leave, "
        "annual learning & conference stipends, commuter transit support, and modern equipment setup."
    ),
    (
        "EQUAL OPPORTUNITY STATEMENT: {company} is an equal opportunity employer. "
        "We consider all qualified applicants without regard to background, identity, age, or personal status, "
        "and we provide reasonable workplace accommodations throughout every stage of interviewing."
    ),
    (
        "PRIVACY NOTICE FOR APPLICANTS: Submitted application details are reviewed strictly for recruitment "
        "evaluation and stored according to regional retention standards (see https://example.com/privacy)."
    ),
]


def base_job_id(job_id: str) -> str:
    """Return the underlying benchmark base ID (stripping :messy or :buried suffixes)."""
    for suffix in (":messy", ":buried"):
        if job_id.endswith(suffix):
            return job_id[: -len(suffix)]
    return job_id


def variant_kind(job_id: str) -> Literal["clean", "messy", "buried"]:
    """Return the variant type ('clean', 'messy', or 'buried') for a benchmark job ID."""
    if job_id.endswith(":messy"):
        return "messy"
    if job_id.endswith(":buried"):
        return "buried"
    return "clean"


def _transform_paragraphs(
    description: str,
    rng: random.Random,
    *,
    drop_or_upper_headings: bool = True,
    duplicate_paragraph: bool = True,
    use_unicode_bullets: bool = True,
) -> List[str]:
    raw_lines = description.strip().splitlines()
    paragraphs: List[str] = []
    current: List[str] = []

    def flush() -> None:
        if current:
            paragraphs.append("\n".join(current).strip())
            current.clear()

    emoji_bullets = ["🚀 ", "✅ ", "✨ "]

    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            flush()
            continue

        if stripped.startswith("#"):
            flush()
            heading_text = stripped.lstrip("#").strip()
            if drop_or_upper_headings:
                if rng.random() < 0.45:
                    # Drop heading completely
                    continue
                paragraphs.append(heading_text.upper())
            else:
                paragraphs.append(heading_text)
            continue

        if stripped.startswith("- ") and use_unicode_bullets:
            bullet = rng.choice(emoji_bullets)
            text_part = stripped[2:].replace("'", "\u2019").replace(" - ", " \u2014 ")
            current.append(f"{bullet}{text_part}")
        else:
            text_part = stripped.replace("'", "\u2019").replace(" - ", " \u2014 ")
            current.append(text_part)

    flush()

    if duplicate_paragraph and len(paragraphs) >= 2:
        # Duplicate one body paragraph deterministically to mimic CMS copy-paste noise
        candidates = [p for p in paragraphs if len(p) > 60]
        if candidates:
            dup = rng.choice(candidates)
            insert_at = rng.randint(1, len(paragraphs))
            paragraphs.insert(insert_at, dup)

    return paragraphs


def _wrap_greenhouse_escaped_html(blocks: List[str], rng: random.Random) -> str:
    """
    Wrap paragraphs in nested Greenhouse-style entity-escaped HTML with inline styles,
    NBSP entities, and smart quotes.
    """
    html_parts: List[str] = [
        '<div class="content-intro" style="font-family: Arial, sans-serif; line-height: 1.5;">'
    ]
    for idx, block in enumerate(blocks):
        lines = block.splitlines()
        if len(lines) > 1 and any(ln.lstrip().startswith(("🚀", "✅", "✨", "- ")) for ln in lines):
            html_parts.append('<ul style="margin: 8px 0; padding-left: 20px;">')
            for ln in lines:
                clean_ln = html.escape(ln.lstrip("- ").strip())
                clean_ln = clean_ln.replace(" ", "&nbsp;", 1)
                html_parts.append(
                    f'<li style="margin-bottom: 4px;"><span style="color: #222222;">{clean_ln}</span></li>'
                )
            html_parts.append("</ul>")
        else:
            escaped = html.escape(block).replace("\n", "<br/>")
            if idx % 2 == 0:
                escaped = f"&ldquo;{escaped}&rdquo;" if rng.random() < 0.25 else escaped
            escaped = escaped.replace(" ", "&nbsp;", 1)
            html_parts.append(
                f'<div style="margin-bottom: 10px;"><p style="margin: 0;">'
                f'<span style="font-size: 14px;">{escaped}</span></p></div>'
            )
    html_parts.append("</div>")
    raw_html = "".join(html_parts)
    # Greenhouse escapes HTML entities once so the JSON field carries &lt;div...&gt;
    return html.escape(raw_html, quote=False)


def make_messy_description(
    description: str,
    company: str,
    seed: int,
    case_index: int = 0,
) -> str:
    """
    Generate a deterministic Greenhouse-style noisy HTML posting with intro/outro boilerplate,
    odd unicode (NBSP, smart quotes, emoji bullets), duplicated paragraph, and stripped/ALL-CAPS headings.
    """
    rng = random.Random(f"{seed}:{case_index}:messy")

    intro_sentences = rng.sample(_INTRO_SENTENCES, k=min(5, len(_INTRO_SENTENCES)))
    intro_text = " ".join(s.format(company=company) for s in intro_sentences)

    body_paragraphs = _transform_paragraphs(
        description,
        rng,
        drop_or_upper_headings=True,
        duplicate_paragraph=True,
        use_unicode_bullets=True,
    )

    outro_blocks = [p.format(company=company) for p in _OUTRO_PARAGRAPHS]
    all_blocks = [f"ABOUT {company.upper()}\u00a0\u2014 WHO WE ARE", intro_text] + body_paragraphs + outro_blocks
    return _wrap_greenhouse_escaped_html(all_blocks, rng)


def make_buried_description(
    description: str,
    company: str,
    seed: int,
    max_job_chars: int = 6000,
    case_index: int = 0,
) -> str:
    """
    Generate a deterministic posting where long synthetic company/benefits boilerplate
    exceeds `max_job_chars` BEFORE the actual role requirements begin, simulating
    truncation-limited postings.
    """
    rng = random.Random(f"{seed}:{case_index}:buried")
    target_prefix_chars = max_job_chars + 900

    prefix_blocks: List[str] = [f"WELCOME TO {company.upper()} — OUR STORY AND VALUES"]
    current_len = len(prefix_blocks[0])

    sentence_pool = [s.format(company=company) for s in _INTRO_SENTENCES]
    extra_pool = [p.format(company=company) for p in _OUTRO_PARAGRAPHS]

    paragraph_idx = 0
    while current_len < target_prefix_chars:
        chosen = rng.sample(sentence_pool, k=4)
        para = (
            f"Company Culture & Chapter {paragraph_idx + 1}: "
            + " ".join(chosen)
            + " "
            + extra_pool[paragraph_idx % len(extra_pool)]
        )
        prefix_blocks.append(para)
        current_len += len(para) + 2
        paragraph_idx += 1

    body_paragraphs = _transform_paragraphs(
        description,
        rng,
        drop_or_upper_headings=False,
        duplicate_paragraph=False,
        use_unicode_bullets=False,
    )
    return _wrap_greenhouse_escaped_html(prefix_blocks + body_paragraphs, rng)


def build_benchmark_jobs(
    base_jobs: List[Job],
    variants: VariantMode = "both",
    seed: int = 42,
    max_job_chars: int = 6000,
) -> List[Job]:
    """
    Expand clean benchmark postings into requested variants ('clean', 'messy', or 'both').
    In 'messy' and 'both' modes, also includes ':buried' variants for BURIED_BASE_IDS.
    """
    if variants not in ("clean", "messy", "both"):
        raise ValueError(f"Invalid variants mode '{variants}'; expected 'clean', 'messy', or 'both'.")

    result: List[Job] = []
    if variants in ("clean", "both"):
        result.extend(base_jobs)

    if variants in ("messy", "both"):
        for idx, job in enumerate(base_jobs):
            messy_desc = make_messy_description(
                job.description,
                company=job.company,
                seed=seed,
                case_index=idx,
            )
            result.append(
                job.model_copy(
                    update={
                        "id": f"{job.id}:messy",
                        "description": messy_desc,
                    }
                )
            )
        for idx, job in enumerate(base_jobs):
            if job.id in BURIED_BASE_IDS:
                buried_desc = make_buried_description(
                    job.description,
                    company=job.company,
                    seed=seed,
                    max_job_chars=max_job_chars,
                    case_index=idx,
                )
                result.append(
                    job.model_copy(
                        update={
                            "id": f"{job.id}:buried",
                            "description": buried_desc,
                        }
                    )
                )

    return result
