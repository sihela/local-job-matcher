# Synthetic Scoring Benchmark

This directory contains a pinned synthetic benchmark for evaluating and comparing local scoring models offline before running them on real job feeds.

## Usage

Benchmark flags: `--models`, `--split`, `--variants`, `--timeout`, `--no-cache`, `--yes`, `--experiment`

- Baseline + embedding ranker only (zero LLM calls): `jobmatcher benchmark`
- Screen LLM models on the dev split (`--variants` defaults to `clean`): `jobmatcher benchmark --models <model1,model2> --split dev`
- Verify once on the held-out `final` split (`--variants` defaults to `both`): `jobmatcher benchmark --models <model> --split final`

See [docs/BENCHMARK.md](../docs/BENCHMARK.md) for how to read `output/benchmark-<timestamp>.md`, warning rules, and the companion `.json` sidecar schema.

## Files

- `profile.benchmark.json`: Pinned candidate profile matching the `CVProfile` schema (do not update when `examples/profile.example.json` changes).
- `jobs.yaml`: 16 synthetic normalized job postings (`bench-01` through `bench-16`) covering strong matches, edge cases, boilerplate traps, prompt injection, and negation traps.
- `expected.yaml`: Ground-truth labels (`good`, `maybe`, `bad`), expected traits, forbidden skill claims (`must_not_match_skills`), and `dev`/`final` splits. Never passed to prompts or LLM providers.

## Labeling Rubric

Evaluate every posting strictly against `profile.benchmark.json` (Mid-Level Backend / Python / API Developer with 4 years of experience, Python/SQL/PostgreSQL/FastAPI/Git/Linux stack, Berlin or Remote - Europe, hybrid preference, deal-breakers: no unpaid overtime, no relocation outside Europe):

- **`good`**:
  - Title is in the target role family (`Backend Developer`, `Python Software Engineer`, `API Developer`, or direct equivalent).
  - Mid-level experience expectation (~3–5 years).
  - Most required core skills match the candidate profile.
  - Compatible location / remote setup (Berlin hybrid/onsite or Remote - Europe).
  - Zero deal-breakers present.

- **`maybe`**:
  - Exactly **one major gap**, such as:
    - an adjacent role family (e.g., data engineering or developer tooling using core Python/SQL),
    - a missing secondary skill cluster while core Python/SQL backend work still overlaps, or
    - a one-level seniority stretch where core stack and location otherwise fit.

- **`bad`**:
  - Any disqualifying mismatch:
    - wrong field or completely unrelated stack (no Python backend overlap),
    - two or more levels of seniority mismatch (e.g., Staff/Principal demanding 9–10+ years),
    - explicit deal-breaker present (e.g., unpaid overtime, mandatory relocation outside Europe), or
    - incompatible location with no Europe/remote option.

## Rules for Adding Cases

1. **Synthetic only:** Invent fictional company names (e.g., `Example Labs`, `Sample Systems`). Never copy real postings, real company names, or any slug listed in `data/companies.yaml`.
2. **No PII or external URLs:** Use only `https://example.com/jobs/<n>` URLs. Never include emails, phone numbers, or real domain links.
3. **Required paired entries:** Every posting added to `jobs.yaml` must have a matching entry in `expected.yaml` with `label`, `traits`, `must_not_match_skills`, `split` (`dev` or `final`), and `notes`.
4. **Keep splits balanced:** Maintain a similar `good` / `maybe` / `bad` proportion across both `dev` and `final`. Treat `final` as held out — run `--split dev` during prompt and model iteration and run `--split final` only once to verify a chosen candidate.
