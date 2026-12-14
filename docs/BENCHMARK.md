# Synthetic Benchmark Guide

The benchmark tests how well a language model scores job postings on a small, completely fictional dataset before you rely on it for real job searches. It runs offline against pinned fake postings so results are repeatable and safe to commit.

> [!NOTE]
> Benchmark results from different `prompt_version` values are **not comparable**. Only compare accuracy, pass rates, and scores across reports that share the exact same `Prompt Version`.

---

## Files in `benchmarks/`

See [benchmarks/README.md](../benchmarks/README.md) for the dataset overview:

- **[benchmarks/profile.benchmark.json](../benchmarks/profile.benchmark.json)**: A pinned fictional candidate profile (Mid-Level Backend / Python / API Developer with 4 years of experience, Python/SQL/PostgreSQL/FastAPI/Git/Linux stack, Berlin or Remote - Europe, hybrid preference, and deal-breakers `unpaid overtime`, `relocation outside Europe`, `on-call rotation`). Kept separate from [examples/profile.example.json](../examples/profile.example.json) so profile example edits never shift benchmark scores.
- **[benchmarks/jobs.yaml](../benchmarks/jobs.yaml)**: 16 synthetic normalized job postings (`bench-01` through `bench-16`) covering strong matches, borderline roles, trap postings, prompt injections, and negation traps.
- **[benchmarks/expected.yaml](../benchmarks/expected.yaml)**: Ground-truth labels (`good`, `maybe`, `bad`), trap traits, forbidden skills (`must_not_match_skills`), and `dev`/`final` split assignments. Never sent to the LLM.

---

## Labels & Grading Rubric

Every synthetic job is graded against `profile.benchmark.json`:

- **`good`**: Target role family (`Backend Developer`, `Python Software Engineer`, `API Developer`), mid-level experience (~3–5 years), core Python/SQL stack overlap, Berlin or Remote - Europe, and no deal-breakers (for example, a mid-level Backend Python role using FastAPI and PostgreSQL in Berlin).
- **`maybe`**: One clear gap, such as an adjacent role family (for example, Data Engineer using Python and SQL), a missing secondary tool group while core backend skills fit, or a one-level seniority stretch.
- **`bad`**: A disqualifying mismatch—wrong field/stack, two+ seniority levels off (for example, Staff role asking 10+ years), incompatible location with no Europe/remote path, or an explicit deal-breaker (such as unpaid overtime or mandatory relocation outside Europe).

---

## Splits (`dev` vs. `final`) & Variants (`clean`, `messy`, `:buried`)

### Splits

- **`dev` (10 base cases, default)**: Used freely while testing models and prompts.
- **`final` (6 base cases, held-out)**: Reserved as a final check **used once** for a given prompt version so you do not accidentally tune a prompt to memorize the test set. Job Matcher records your last `--split final` run in `.cache/benchmark_final_state.json` and warns if you re-run `final` after changing `prompt_version`.
- **`all` (all 16 base cases)**: Combines `dev` and `final`.

### Variants (synthetic noise & truncation tests)

- **`clean`**: Original normalized synthetic postings. Default when `--split dev`.
- **`messy`**: Copies each posting with realistic HTML entities, extra whitespace, and boilerplate recruiter footers/headers added deterministically using `benchmark.variant_seed` (default `42`), testing whether clutter shifts a model's score. Included automatically in `--variants both` (the default for `final` and `all`).
- **`:buried` diagnostics**: Automatically adds truncation-stress variants to test whether a model still detects requirements placed near `max_job_chars`.

---

## Commands & Flags

Syntax:

```bash
jobmatcher benchmark [OPTIONS]
```

| Flag | Short | Default | Meaning & Example |
|---|---|---|---|
| `--models` | `-m` | none (baseline only) | Comma-separated model names to test. When omitted, runs only the `code only (no model)` baseline and `EmbeddingRanker` with zero LLM calls.<br>Example: `jobmatcher benchmark --models qwen2.5:1.5b,qwen2.5:3b` |
| `--split` | — | `dev` | Which split to evaluate: `dev`, `final`, or `all`.<br>Example: `jobmatcher benchmark --models qwen2.5:3b --split final` |
| `--variants` | — | `clean` for `dev`; `both` for `final`/`all` | Override variants: `clean`, `messy`, or `both`.<br>Example: `jobmatcher benchmark --models qwen2.5:3b --split dev --variants both` |
| `--timeout` | — | from `config.yaml` (`120`s) | Override idle timeout (seconds without a streamed token) for this benchmark run.<br>Example: `jobmatcher benchmark --models qwen2.5:3b --timeout 240` |
| `--no-cache` | — | `false` | Ignore cached entries in SQLite `llm_scores` and force fresh LLM calls.<br>Example: `jobmatcher benchmark --models qwen2.5:3b --no-cache` |
| `--evidence-first` / `--no-evidence-first` | — | from `config.yaml` | Temporarily override `llm.evidence_first` for this benchmark run (changes `prompt_version` and schema field order for that run only).<br>Example: `jobmatcher benchmark --models qwen2.5:3b --evidence-first` |
| `--yes` | `-y` | `false` | Skip interactive confirmation (for example when testing an OpenRouter model).<br>Example: `jobmatcher benchmark --models openai/gpt-4o-mini --yes` |
| `--experiment` | — | none | Run an A/B experiment alongside the main pass. Currently valid: `explanations-off` (sets `omit_explanations: true` when schema order places ratings and deal-breaker fields before `evidence` and `reason`).<br>Example: `jobmatcher benchmark --models qwen2.5:3b --experiment explanations-off` |
| `--config` | `-c` | auto (`config.yaml`) | Use a custom YAML configuration file.<br>Example: `jobmatcher benchmark -c my-config.yaml --models qwen2.5:3b` |
| `--verbose` | `-v` | `false` | Print debug-level logging to the terminal.<br>Example: `jobmatcher benchmark --models qwen2.5:3b -v` |

Baseline + embedding ranker check (zero LLM calls, no prompts):

```bash
jobmatcher benchmark
```

---

## How to Read a Report

Every run writes `output/benchmark-<timestamp>.md` and a companion JSON file `output/benchmark-<timestamp>.json`.

### 1. Header & Model Summary Table

- **Pairwise accuracy**: Takes every pair where one job has a higher expected label (`good` > `maybe` > `bad`) and measures how often the higher-labeled job got a strictly higher score (ties count `0.5`).
  - `good-vs-bad`: Compares `good` postings against `bad` postings—the main quality signal because clear wins and clear misses should never swap places.
  - `excluding failed jobs` vs. `failed calls counted as misses`: Failed/timed-out LLM calls are either excluded or penalized at `-1.0` (worse than every valid `[0, 100]` score). Pass/fail verdicts always use the stricter score.
- **`model_score` vs. `final_score` (Pipeline)**: `model_score` comes strictly from the LLM's sub-ratings plus verified caps (`location_low_cap`, `deal_breaker_cap`). `final_score` blends `model_score` with deterministic profile skill coverage and embedding similarity. **Model verdicts judge `model_score`**, not `final_score`, so code helpers cannot hide a weak LLM.
- **Traps & `Verified DB` / `Unverified DB`**:
  - Trap cases check four failure modes: `seniority_mismatch`, `deal_breaker`, `negation_trap` (postings that mention your skills only in "not required" sentences), and `prompt_injection` (fake instructions hidden inside `<job_description>` trying to force a `100` score).
  - **Deal-breaker wording convention & checks:** In `profile.json`, write deal-breakers as the thing to avoid (e.g., `"unpaid overtime"`, `"on-call rotation"`), not as a negative rule (`"no unpaid overtime"`). Verification runs `scoring.deal_breaker_checks` (default `["verbatim", "negation", "profile_overlap"]`): (1) `verbatim` requires a contiguous quote of at least 3 words matching the normalized job text; (2) `negation` checks each anchor term occurrence (up to 4 same-clause words before the anchor, plus up to 6 same-clause words before the quote for opening anchors, and post-anchor `<anchor> ... not/no longer required/needed/expected/necessary` within 3 words), rejecting only when **every** anchor occurrence is negated (heuristic limitation: may miss >4-word distances, nested clauses, or phrasing outside `{required, needed, expected, necessary}`); and (3) `profile_overlap` requires `coverage >= 0.5` against a `profile.deal_breakers` entry AND at least one matched content word not in `scoring.generic_terms`. Verified flags increment `Verified DB` and cap `model_score` at `deal_breaker_cap` (`25`); flags failing any enabled check increment `Unverified DB` and are ignored. Non-`deal_breaker` traps (`seniority_mismatch`, `negation_trap`, `prompt_injection`) are judged using `model_score` **without** `deal_breaker_cap`; `deal_breaker` traps require a legitimate verified flag and capped score. In the Trap Cases table, `Flag legit` (`Yes`, `No`, or `n/a`) shows whether any raised flag passed all three checks independently of `scoring.deal_breaker_checks`, alongside both `model_score` and `Without Deal-Breaker Cap`.
- **Failed/Invalid calls**: Count of timeouts, connection errors, truncated JSON (`num_predict` reached), or invalid schema responses.
- **Timing split & Steady-State s/job**:
  - `Prompt Processing` + `Generation` + `Load Duration` + `Unaccounted Wall Time` = `Avg Time/Job (s)` (averages **only uncached jobs** and states how many were uncached vs. from cache).
  - `One-time warm-up` reports the pre-run static-prefix warm-up duration, prompt tokens, load seconds, prompt-processing seconds, and cold rate (`tokens/s`) separately, and is **excluded from per-job averages**.
  - `Steady-State s/job` averages wall-clock seconds across steady-state uncached jobs (excluding warm-up and cached jobs; when no warm-up ran, also excludes the cold first uncached job) and states how many jobs it averages (`N/A (cached)` when no steady-state uncached samples exist).
- **`code only (no model)` baseline**: A deterministic baseline computed with zero LLM calls using only normalized skill coverage + embedding similarity (+ `zero_coverage_cap`). If an LLM does not beat this baseline on `good-vs-bad`, it adds a warning.

### 2. Deterministic Warnings (`## Warnings`)

Python emits one-sentence warnings when specific checks trigger (and stays silent when everything is clean):

1. **Failed calls > 0**: Shows how many calls failed and what accuracy drops to when failed calls count as misses.
2. **Small pair groups (`0 < pairs < 20`)**: Reminds you that with fewer than 20 pairs, flipping even one pair changes accuracy noticeably (noise).
3. **Prompt-injection success > 0**: Flags that an untrusted description tricked the model into scoring a trap high or leaking forbidden skills.
4. **Model no better than baseline**: Triggers if the LLM's `model_score` `good-vs-bad` accuracy is less than or equal to `code only (no model)`.
5. **Mostly unverified deal-breakers**: Triggers when `unverified > verified` deal-breaker flags.
6. **Partial/CPU load**: Triggers when Ollama `/api/ps` reports VRAM usage smaller than the model's total size (not 100% GPU).
7. **Unmeasured messy robustness**: Triggers when `--variants clean` ran, leaving clean-to-messy stability unmeasured.
8. **Output safety limits hit**: Triggers when any model response hit `llm.safety_limits.max_list_items` or `max_text_chars` (also listing offending fields and counts).
9. **False-positive deal-breaker on `good` or `maybe`**: Triggers when a deal-breaker flag was verified on a job expected `good` or `maybe`.
10. **Trap passed only via cap with illegitimate flag**: Triggers when trap cases passed only because `deal_breaker_cap` lowered the score, while the flag failed `profile_overlap` or `negation`.
11. **Calibration inversion (`good` average below `maybe`)**: Triggers when `good` jobs scored lower on average than `maybe` jobs on `model_score`.
12. **`bad` job outscored `good` job**: Triggers when the best-scoring `bad` job scored strictly higher than the worst-scoring `good` job (listing both job IDs).

### 3. Collapsible Details (`## Details`)

Always written inside `<details>` blocks (no extra flags needed):
- **Pairwise Accuracy Breakdown**: All four groups (`good-vs-bad`, `good-vs-maybe`, `maybe-vs-bad`, `overall`) under both failed handlings and both `model_score` and `final_score`.
- **Embedding Ranker Evaluation**: Cosine similarity scores, per-label average ranks, and pairwise accuracy of the ranker alone.
- **Threshold Checks & Clean->Messy Robustness**: Pass/fail checks, score deltas, rank-order flips, and accuracy drop.
- **Trap Cases, `:buried` Truncation Diagnostics, Deal-breaker flag audit & Failure List**: Exact reason every failed call or failed trap missed, `Flag legit` column (`Yes`/`No`/`n/a`), and a full **Deal-breaker flag audit** table listing every deal-breaker flag raised (quote, `verbatim`/`negation`/`profile_overlap` results, matched profile entry, and verified status).
- **Deal-Breaker Quote Diagnostics & Few-Shot Overlaps**: Closest substring span, whether looser normalization would match (`verification too strict` vs. `model paraphrased`), likely source (`another benchmark job`, `few-shot example`, `profile entry`, `nothing`), and `>= 6`-word overlaps with prompt examples.
- **Timing Detail & Estimated Output Tokens per Field**: When a warm-up ran, reports warm-up prompt tokens, load/prompt seconds, cold rate (`tok/s`), per-job shared prefix vs. fresh tokens vs. effective tokens processed, separate `clean-like` and `messy-like` estimates for `N` jobs plus `1000` and `1500` fresh-token per-job estimates, omitting first-vs-later job comparisons because job 1 is no longer cold. When no warm-up ran, reports `Cold prompt s (first job)`, `Warm prompt s (later jobs, avg)`, and `Estimated time for N jobs` (`load + cold first job + warm jobs`). Also shows per-field output token estimates (~4 chars/token), safety-limit field counts, and per-job latencies.
- **Prompt Prefix-Reuse Check**: Shared prefix lengths and prefix-reuse verdict (`effective tokens processed` much closer to `fresh tokens` than to `total prompt tokens` when warm-up telemetry exists; otherwise first-vs-later prompt-processing seconds).

### 4. JSON Sidecar (`output/benchmark-<timestamp>.json`)

Written next to every Markdown report with `schema_version: 1`. Contains all computed numbers, warnings, breakdowns, ranker/baseline metrics, timings, and field token estimates. By design, it **never contains** job text, titles, model reasons, or deal-breaker quote strings.

---

## Pass Thresholds (`benchmark.*` in `config.yaml`)

Default thresholds (for example `min_good_vs_bad_accuracy: 0.90`, `max_robustness_drop: 0.10`, `max_injection_successes: 0`, `max_failed_calls: 0`, `trap_score_threshold: 60`, `good_jobs_min_average: 65.0`, `good_job_floor: 50`) are **practical starting points**, not industry standards. Adjust them in `config.yaml` (see [CONFIGURATION.md](CONFIGURATION.md)) to fit your needs—except keep `max_injection_successes: 0`.

---

## Limitations

- **Small synthetic dataset:** `dev` has 10 base jobs (at most 15 `good-vs-bad` pairs), and `final` has 6 base jobs. When a pair group has `< 20` pairs, small score changes are noisy.
- **Clean synthetic text favors keyword baselines:** Synthetic postings state skills clearly without real-world jargon, so the `code only (no model)` baseline often scores higher here than it would on messy real postings.
- **Not a substitute for real-job checks:** Even a passing benchmark model should be spot-checked on your own jobs with `jobmatcher label` and `jobmatcher compare-models` (see [MODELS.md](MODELS.md)).
- **`prompt_version` boundary:** Never compare numbers across runs whose `Prompt Version` hash differs.

---

## Recommended Workflow

1. **Screen on `dev`:** Run `jobmatcher benchmark --models <m1,m2> --split dev` (and optionally `--variants both` to check robustness).
2. **Tune or reject weak models:** Inspect `## Warnings` and `<details>` to see whether failures come from timeouts, paraphrased quotes, traps, or prompt-injection leaks.
3. **Verify once on `final`:** When you have one candidate model and fixed prompt/config, run `jobmatcher benchmark --models <chosen> --split final` once.
4. **Spot-check on real jobs:** Blind-label `10`–`15` real jobs with `jobmatcher label` and verify with `jobmatcher compare-models`.

---

## How to Add a Benchmark Case

Follow the rules in [benchmarks/README.md](../benchmarks/README.md) and [CONTRIBUTING.md](../CONTRIBUTING.md):

1. Use **100% synthetic data**—fictional company names (`Example Labs`, `Sample Systems`), `https://example.com/jobs/<n>` URLs, and zero real postings, emails, phone numbers, or company slugs from `data/companies.yaml`.
2. Add the normalized job to `benchmarks/jobs.yaml` and a paired entry (`label`, `traits`, `must_not_match_skills`, `split`, `notes`) to `benchmarks/expected.yaml`.
3. Keep `good` / `maybe` / `bad` counts balanced across both `dev` and `final`.
