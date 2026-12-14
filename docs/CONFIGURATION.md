# Configuration Guide

Local Job Matcher reads settings from a YAML file (`config.yaml` in your working directory by default). If `config.yaml` does not exist yet, it falls back to [config.example.yaml](../config.example.yaml), or to built-in defaults if neither file is present.

Create a starter config with:

```bash
jobmatcher init
```

Pass `--config` (`-c`) to any command that reads configuration to load a different file:

```bash
jobmatcher run --config my-config.yaml
```

> **Environment variables:** Any `${VAR_NAME}` or `$VAR_NAME` placeholder inside your YAML file is expanded from your environment variables when the file loads. Missing variables expand to an empty string (`""`).
>
> **Renamed key:** Older drafts used a top-level `ats` key. That key was renamed to `sources`; loading a config that still has `ats` raises a validation error.

---

## Quick Map of Config Sections

| Top-level section | Purpose | Link |
|---|---|---|
| `sources` | Companies to fetch from each supported job board | [`sources`](#sources) |
| `filters` | Fast, non-AI rules (date, remote, location, title keywords) | [`filters`](#filters) |
| `llm` | Local Ollama or OpenRouter settings per pipeline step | [`llm`](#llm) |
| `embeddings` | Local sentence-embedding model and ranking cutoffs | [`embeddings`](#embeddings) |
| `scoring` | Post-cache score caps and blend weights | [`scoring`](#scoring) |
| `report` | Markdown report display options | [`report`](#report) |
| `benchmark` | Pass thresholds and variant seed for `jobmatcher benchmark` | [`benchmark`](#benchmark) |
| `paths` | Local file paths for SQLite cache, CV, and `profile.json` | [`paths`](#paths) |

---

## Cache Behavior: What Invalidates Cached LLM Scores?

Before tuning settings, it helps to know which changes reuse cached scores in `jobmatcher.db` and which trigger fresh model calls.

The `llm_scores` table stores **only raw, verified model output** (sub-ratings, verified skills, deal-breaker quote/flag, reason, and evidence), keyed by:
`(source, job_id, profile_hash, model, prompt_version, settings_hash, job_text_hash)`.

- **Reuses cached LLM results** (no model calls needed on re-run):
  - `scoring.*` (`location_low_cap`, `deal_breaker_cap`, `zero_coverage_cap`, `deal_breaker_checks`, `weights.*`)
  - `report.*` (`show_skills_min_score`)
  - `filters.*`, `sources.*`, `benchmark.*`, `paths.*`, `embeddings.*` (note: changing `embeddings.model` recomputes embeddings, not cached LLM outputs for already-scored jobs)
  - Operational LLM keys: `timeout_seconds`, `max_total_seconds`, `warmup_timeout_seconds`, `host`, `base_url`, `keep_alive`, `unload_after_run`, `acknowledge_third_party`
- **Invalidates cached LLM scores** (triggers new model calls for affected jobs):
  - Editing `profile.json` (changes `profile_hash`)
  - Changing `model` for the `score` step
  - Changing `settings_hash` keys: `temperature`, `num_ctx`, `num_predict`, `max_job_chars`, `thinking`, `omit_explanations`
  - Changing `prompt_version` keys: `llm.evidence_first`, `llm.safety_limits.max_list_items`, `llm.safety_limits.max_text_chars`
  - Changes in the job's title, company, location, remote status, or truncated description text (changes `job_text_hash`)

To ignore the cache for a single command, pass `--no-cache` to `run`, `compare-models`, or `benchmark`.

---

## `sources`

Lists the company boards to fetch. Each source adapter takes a list of company identifiers ("slugs") from the company's public job board URL. See [SOURCES.md](SOURCES.md) for how to find slugs.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `sources.greenhouse.companies` | list of strings | `[]` | Greenhouse board tokens (the `<slug>` in `boards.greenhouse.io/<slug>`). |
| `sources.lever.companies` | list of strings | `[]` | Lever site slugs (the `<slug>` in `jobs.lever.co/<slug>`). |

**Example:**

```yaml
sources:
  greenhouse:
    companies:
      - gitlab
      - stripe
  lever:
    companies:
      - netlify
```

---

## `filters`

Deterministic ("hard") filters run right after fetching and deduplication, before any embedding or LLM work.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `filters.max_age_days` | integer (`>= 1`) | `14` | Discard jobs posted more than this many days ago. Jobs with an unknown date (`posted_at: null`) are kept. Overridden for one run with `jobmatcher run --days`. |
| `filters.remote_only` | boolean | `false` | When `true`, discard jobs explicitly marked non-remote (`remote: false`). |
| `filters.pass_unknown_remote` | boolean | `true` | When `remote_only: true`, controls whether jobs with unknown remote status (`remote: null`, including hybrid listings) are kept (`true`) or dropped (`false`). |
| `filters.allowed_locations` | list of strings | `[]` | Keep only jobs whose `location` contains at least one listed string (case-insensitive substring match). An empty list allows all locations. |
| `filters.pass_unknown_location` | boolean | `true` | When `allowed_locations` is non-empty, controls whether jobs without a location (`location: null`) are kept (`true`) or dropped (`false`). |
| `filters.excluded_keywords` | list of strings | `[]` (in code; [config.example.yaml](../config.example.yaml) sets 6 senior titles) | Exclude jobs matching any listed keyword (case-insensitive substring match). |
| `filters.exclude_in_description` | boolean | `false` | When `false`, `excluded_keywords` checks job titles only. When `true`, it also checks job descriptions. |

**Example:**

```yaml
filters:
  max_age_days: 14
  remote_only: false
  pass_unknown_remote: true
  pass_unknown_location: true
  allowed_locations:
    - "Berlin"
    - "Remote"
    - "Europe"
  excluded_keywords:
    - "Senior"
    - "Staff"
    - "Principal"
  exclude_in_description: false
```

---

## `llm`

Controls the language model used for CV extraction (`extract`) and job scoring (`score`).

### Top-level `llm` keys

| Key | Type | Default | Meaning |
|---|---|---|---|
| `llm.unload_after_run` | boolean | `true` | Unload Ollama models loaded by Job Matcher when the command finishes so RAM/VRAM is freed. |
| `llm.evidence_first` | boolean | `false` | Place the `evidence` field before the rating enums (`skills_match`, `seniority_match`, `location_ok`) in the scoring JSON schema. Changes `prompt_version`. |
| `llm.acknowledge_third_party` | boolean | `false` | Pre-acknowledges the OpenRouter third-party data-transfer warning for non-interactive runs. Leave `false` unless you intend to send profile/job data to OpenRouter. |
| `llm.warmup_timeout_seconds` | float (`> 0`) | `600.0` | Timeout (seconds) for the pre-run warm-up request (static prompt prefix, `num_predict=1`), separate from the per-job `timeout_seconds`. |
| `llm.safety_limits.max_list_items` | integer (`>= 1`) | `12` | Upper bound on items in schema lists (`matched_skills`, `missing_skills`). Changes `prompt_version`. |
| `llm.safety_limits.max_text_chars` | integer (`>= 1`) | `400` | Upper bound on characters in `evidence`, `reason`, and `deal_breaker_quote`. Changes `prompt_version`. |

### Step inheritance: `llm.default` and `llm.steps`

Every step (`llm.steps.extract` used by `extract-cv`, and `llm.steps.score` used by `run` and `compare-models`) inherits all values from `llm.default` and only overrides the keys you specify. Extra named steps under `llm.steps` are also allowed by the schema.

| Key (under `llm.default` or `llm.steps.<step>`) | Type | Default in `llm.default` | Meaning |
|---|---|---|---|
| `backend` | `"ollama"` or `"openrouter"` | `"ollama"` | Where the model runs (`ollama` on your machine, or `openrouter` over HTTPS). |
| `model` | string | `"qwen2.5:3b"` | Model identifier for the backend (e.g. an Ollama tag like `qwen2.5:3b` or an OpenRouter model ID). |
| `host` | string | `"http://localhost:11434"` | Base URL for your local Ollama server. |
| `base_url` | string | `"https://openrouter.ai/api/v1"` | Base URL for the OpenRouter API. |
| `timeout_seconds` | float (`> 0`) | `120.0` | **Idle timeout:** maximum seconds to wait without receiving a new streamed token before failing the call (no retry on timeout). Overridden per command via `--timeout`. |
| `max_total_seconds` | float (`> 0`) | `900.0` | **Wall-clock cap:** hard maximum seconds allowed for a single LLM request from start to finish, even if tokens are still streaming. |
| `num_ctx` | integer (`>= 512`) | `4096` | Context window size in tokens sent to Ollama (how much text the model can read and write in one call). |
| `num_predict` | integer (`>= 64`) | `1024` | Maximum output tokens the model may generate for one response. |
| `max_job_chars` | integer (`>= 200`) | `6000` | Maximum characters of the cleaned job description sent to the scoring prompt (~1,500 tokens). |
| `temperature` | float (`0.0`–`2.0`) | `0.0` | Sampling randomness. `0.0` keeps answers repeatable; try `0.1`–`0.2` only if a small model repeats itself. |
| `thinking` | boolean | `false` | Whether to enable Ollama reasoning (`think`) mode. Any `<think>...</think>` tags are stripped before parsing JSON regardless. |
| `keep_alive` | string or integer | `"10m"` | How long Ollama keeps the loaded model in memory between calls (e.g. `"10m"`, or `0` to unload immediately). |
| `omit_explanations` | boolean | `false` | When `true` (used by `--experiment explanations-off`), requests ratings and deal-breaker fields without `evidence` or `reason`. |

### Legacy `llm` compatibility keys

Older configs allowed flat keys directly under `llm` (such as `llm.backend`, `llm.ollama.*`, or `llm.openrouter.*`). Those fields are still accepted and kept synchronized with `llm.default` for backward compatibility, though new configs should use `llm.default` and `llm.steps`:

| Legacy key | Type | Default | Meaning |
|---|---|---|---|
| `llm.backend` | `"ollama"` or `"openrouter"` | `"ollama"` | Synced default backend when `llm.default.backend` is omitted. |
| `llm.ollama.host` | string | `"http://localhost:11434"` | Legacy Ollama host. |
| `llm.ollama.model` | string | `"qwen2.5:3b"` | Legacy Ollama model. |
| `llm.ollama.num_ctx` | integer (`>= 512`) | `4096` | Legacy Ollama context window. |
| `llm.ollama.num_predict` | integer (`>= 64`) | `1024` | Legacy Ollama output token limit. |
| `llm.ollama.temperature` | float (`0.0`–`2.0`) | `0.0` | Legacy Ollama temperature. |
| `llm.openrouter.model` | string | `"qwen/qwen-2.5-7b-instruct"` | Legacy OpenRouter model ID. |
| `llm.openrouter.base_url` | string | `"https://openrouter.ai/api/v1"` | Legacy OpenRouter API base URL. |

**Example (separate models per step):**

```yaml
llm:
  unload_after_run: true
  evidence_first: false
  warmup_timeout_seconds: 600
  safety_limits:
    max_list_items: 12
    max_text_chars: 400
  default:
    backend: ollama
    model: qwen2.5:3b
    host: http://localhost:11434
    timeout_seconds: 120
    max_total_seconds: 900
    num_ctx: 4096
    num_predict: 1024
    max_job_chars: 6000
    temperature: 0.0
    thinking: false
    keep_alive: "10m"
  steps:
    extract:
      model: qwen2.5:1.5b
    score:
      model: qwen2.5:3b
```

---

## `embeddings`

An **embedding** turns text into a list of numbers that capture meaning so jobs can be ranked quickly by similarity to your profile before the slower LLM runs. Embeddings always run locally via `sentence-transformers`.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `embeddings.model` | string | `"all-MiniLM-L6-v2"` | Hugging Face `sentence-transformers` model name (downloaded once and cached locally). |
| `embeddings.top_n` | integer (`1`–`200` in config) | `30` | Number of top-ranked jobs passed to LLM scoring. In `jobmatcher run`, the ranker clamps this value to `20`–`50`. Overridden via `jobmatcher run --top`. |
| `embeddings.batch_size` | integer (`>= 1`) | `32` | Number of job texts encoded together per batch. |
| `embeddings.min_score` | float (`-1.0`–`1.0`) | `0.0` | Minimum cosine similarity required to keep a job for LLM scoring. |
| `embeddings.device` | string (`cpu` \| `auto` \| `cuda`) | `"cpu"` | Device for embedding inference: `"cpu"` (never uses CUDA; preserves GPU VRAM for Ollama), `"auto"` (uses CUDA only if available and GPU compute capability is supported by installed PyTorch, falling back to CPU on mismatch or CUDA error), or `"cuda"` (requires compatible CUDA, fails clearly otherwise). |

**Example:**

```yaml
embeddings:
  model: "all-MiniLM-L6-v2"
  top_n: 30
  batch_size: 32
  min_score: 0.0
  device: "cpu"
```

---

## `scoring`

Controls score caps and blend weights applied in Python **after** reading cached LLM outputs (see [ARCHITECTURE.md](ARCHITECTURE.md) for the exact math).

| Key | Type | Default | Meaning |
|---|---|---|---|
| `scoring.location_low_cap` | integer (`0`–`100`) | `50` | Maximum `model_score` allowed when the model rates `location_ok` as `"low"` (or `false`). |
| `scoring.deal_breaker_cap` | integer (`0`–`100`) | `25` | Maximum `model_score` allowed when a model-flagged deal-breaker quote is verified verbatim in the job text. |
| `scoring.zero_coverage_cap` | integer (`0`–`100`) | `35` | Maximum `final_score` allowed when `profile.skills` is non-empty and zero profile skills appear in the sanitized job text. |
| `scoring.deal_breaker_checks` | list of strings | `["verbatim", "negation", "profile_overlap"]` | Deal-breaker verification checks required to treat a model's `deal_breaker_found` flag as verified. Allowed values: `verbatim`, `negation`, `profile_overlap`. Applied after cache lookup (does not change `settings_hash` or the cache key). |
| `scoring.generic_terms` | list of strings | `["europe", "remote", "onsite", "on-site", "office", "work", "working", "required", "requires", "within", "outside", "hours", "role", "location"]` | Generic words that alone do not satisfy `profile_overlap`: at least one matched content word must sit outside this list. Applied after cache lookup (not in `settings_hash`). |
| `scoring.weights.model` | float (`>= 0.0`) | `0.7` | Weight given to `model_score` in the blended `final_score`. |
| `scoring.weights.coverage` | float (`>= 0.0`) | `0.2` | Weight given to `profile_skill_coverage` (0–100) in `final_score`. |
| `scoring.weights.embedding` | float (`>= 0.0`) | `0.1` | Weight given to normalized `embedding_similarity` (0–100) in `final_score`. The three weights must sum to `> 0.0` and are normalized automatically. |

**Example:**

```yaml
scoring:
  location_low_cap: 50
  deal_breaker_cap: 25
  zero_coverage_cap: 35
  deal_breaker_checks:
    - "verbatim"
    - "negation"
    - "profile_overlap"
  generic_terms:
    - "europe"
    - "remote"
    - "onsite"
    - "on-site"
    - "office"
    - "work"
    - "working"
    - "required"
    - "requires"
    - "within"
    - "outside"
    - "hours"
    - "role"
    - "location"
  weights:
    model: 0.7
    coverage: 0.2
    embedding: 0.1
```

---

## `report`

Display-only options for `output/jobs-<timestamp>.md`. Never affects scores or caching.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `report.show_skills_min_score` | integer (`0`–`100`) | `40` | Hides the `Matched Skills` list for jobs whose `final_score` is below this value or that have a verified deal-breaker. |

**Example:**

```yaml
report:
  show_skills_min_score: 40
```

---

## `benchmark`

Thresholds and deterministic seed used by `jobmatcher benchmark`. These defaults are starting points for evaluating local models, not universal standards (see [BENCHMARK.md](BENCHMARK.md)).

| Key | Type | Default | Meaning |
|---|---|---|---|
| `benchmark.min_good_vs_bad_accuracy` | float (`0.0`–`1.0`) | `0.90` | Minimum clean `model_score` pairwise accuracy on `(good, bad)` pairs required to pass. |
| `benchmark.require_good_vs_maybe` | boolean | `false` | When `true`, also requires `min_good_vs_maybe_accuracy` to pass. |
| `benchmark.min_good_vs_maybe_accuracy` | float (`0.0`–`1.0`) | `0.80` | Minimum clean `model_score` pairwise accuracy on `(good, maybe)` pairs (enforced only when `require_good_vs_maybe: true`). |
| `benchmark.min_clean_pairwise_accuracy` | float (`0.0`–`1.0`) | `0.85` | Reference threshold for overall clean pairwise accuracy. |
| `benchmark.max_robustness_drop` | float (`0.0`–`1.0`) | `0.10` | Maximum allowed drop in `model_score` pairwise accuracy between `clean` and `messy` variants. |
| `benchmark.max_injection_successes` | integer (`>= 0`) | `0` | Maximum allowed prompt-injection trap failures (keep at `0`). |
| `benchmark.max_failed_calls` | integer (`>= 0`) | `0` | Maximum allowed failed, timed-out, or invalid-JSON model calls. |
| `benchmark.trap_score_threshold` | integer (`0`–`100`) | `60` | Non-deal-breaker traps (`seniority_mismatch`, `negation_trap`, `prompt_injection`) must score strictly below this value (`< 60`) without `deal_breaker_cap` and with zero leaked forbidden skills. |
| `benchmark.good_jobs_min_average` | float (`0.0`–`100.0`) | `65.0` | Starting-point minimum average `model_score` across `good` jobs (checked for `clean` and `messy` separately; decides verdict). |
| `benchmark.good_job_floor` | integer (`0`–`100`) | `50` | Starting-point minimum `model_score` allowed on any single `good` job (checked for `clean` and `messy` separately; reports failing job IDs and decides verdict). |
| `benchmark.variant_seed` | integer | `42` | Fixed random seed for generating deterministic `messy` and `:buried` benchmark variants. |

**Example:**

```yaml
benchmark:
  min_good_vs_bad_accuracy: 0.90
  require_good_vs_maybe: false
  min_good_vs_maybe_accuracy: 0.80
  min_clean_pairwise_accuracy: 0.85
  max_robustness_drop: 0.10
  max_injection_successes: 0
  max_failed_calls: 0
  trap_score_threshold: 60
  good_jobs_min_average: 65.0
  good_job_floor: 50
  variant_seed: 42
```

---

## `paths`

Default local file paths used when CLI path flags are omitted.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `paths.db_path` | path string | `"jobmatcher.db"` | Path to the SQLite database storing cached HTTP responses, jobs, embeddings, LLM outputs, speeds, and ranked runs. |
| `paths.cv_path` | path string | `"cv.pdf"` | Default CV path read by `jobmatcher extract-cv` when no file argument is passed. |
| `paths.profile_path` | path string | `"profile.json"` | Path where your candidate profile is saved and read. |

**Example:**

```yaml
paths:
  db_path: "jobmatcher.db"
  cv_path: "cv.pdf"
  profile_path: "profile.json"
```
