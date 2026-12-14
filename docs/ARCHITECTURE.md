# Architecture

Local Job Matcher processes job postings in a clear, staged funnel so slow language-model calls only inspect the top candidates, and final scores are computed and verified in deterministic Python code.

---

## End-to-End Pipeline

1. **CLI & Command Orchestration ([`src/cli.py`](../src/cli.py))**
   Provides 9 commands built with Typer: `init`, `extract-cv`, `list-models`, `check-speed`, `list-sources`, `run`, `label`, `compare-models`, and `benchmark`.
2. **CV Extraction ([`src/cv/extractor.py`](../src/cv/extractor.py), [`src/cv/profile.py`](../src/cv/profile.py))**
   Reads `.pdf` (via `pypdf`), `.txt`, or `.md` CVs, optionally extracts fields into a [`CVProfile`](../src/models.py) using the `extract` LLM step (or creates a blank template with `--template`), and saves `profile.json`. No contact or name fields exist in `CVProfile`.
3. **Job Source Adapters ([`src/adapters/greenhouse/adapter.py`](../src/adapters/greenhouse/adapter.py), [`src/adapters/lever/adapter.py`](../src/adapters/lever/adapter.py), [`src/adapters/http.py`](../src/adapters/http.py))**
   Fetch public JSON listings through polite shared HTTP helpers (rate-limit throttle, `429`/`5xx` retries with backoff, descriptive `User-Agent`, SQLite HTTP caching) and normalize every posting into the common [`Job`](../src/models.py) schema.
4. **Hard Filters & Deduplication ([`src/pipeline/filters.py`](../src/pipeline/filters.py))**
   Applies fast rule-based checks (`max_age_days`, `remote_only` / `pass_unknown_remote`, `allowed_locations` / `pass_unknown_location`, `excluded_keywords` / `exclude_in_description`) and removes duplicate postings.
5. **Embedding Ranker ([`src/pipeline/ranker.py`](../src/pipeline/ranker.py))**
   Encodes the candidate profile and each filtered job (`title + company + optional department + first 1,000 chars of cleaned description`) locally using `sentence-transformers` (`all-MiniLM-L6-v2` by default), caches job vectors in SQLite, scores by maximum cosine similarity across profile texts, filters by `min_score`, and selects the top `N` jobs (default `30`, clamped `20`–`50` during `run`).
6. **LLM Scoring & Providers ([`src/llm/scorer.py`](../src/llm/scorer.py), [`src/llm/base.py`](../src/llm/base.py), [`src/llm/ollama_provider.py`](../src/llm/ollama_provider.py), [`src/llm/openrouter_provider.py`](../src/llm/openrouter_provider.py), [`src/llm/lifecycle.py`](../src/llm/lifecycle.py))**
   Calls Ollama locally (or OpenRouter if configured and explicitly confirmed) with a static prefix followed by untrusted `<job_description>` text at the end ([`src/llm/prompts/scoring_v2.py`](../src/llm/prompts/scoring_v2.py)). For local Ollama runs with uncached work, sends one pre-run warm-up request containing only the static prefix (`num_predict=1`, `llm.warmup_timeout_seconds`) before starting per-job idle (`timeout_seconds`) and wall-clock (`max_total_seconds`) timeouts, and unloads models on step switch or exit (`ModelLifecycleManager`).
7. **Deterministic Verification & Scoring ([`src/llm/skill_verifier.py`](../src/llm/skill_verifier.py), [`src/llm/base.py`](../src/llm/base.py))**
   Strips `<think>...</think>` blocks, parses strict JSON, enforces `safety_limits`, verifies every claimed `matched_skill` against both `profile.skills` and the sanitized posting text (ignoring prompt-injection spans, using a skill alias map), verifies `deal_breaker_quote` verbatim, and computes `model_score` and `final_score` after cache lookup.
8. **Report Output ([`src/report/generator.py`](../src/report/generator.py))**
   Sorts scored jobs by `final_score`, prints funnel counts and any warnings, and writes `output/jobs-<timestamp>.md`.
9. **Offline Evaluation Tools ([`src/labels.py`](../src/labels.py), [`src/llm/compare.py`](../src/llm/compare.py), [`src/benchmark/`](../src/benchmark/__init__.py))**
   Supports blind human labeling (`label`), real-job multi-model comparison (`compare-models`), and synthetic benchmarking (`src/benchmark/loader.py`, `variants.py`, `metrics.py`, `diagnostics.py`, `report.py`, `runner.py`, `state.py`).

---

## Common Data Schemas ([`src/models.py`](../src/models.py))

Every job source normalizes into one `Job` structure before any filtering or scoring runs:

| Field | Type | Meaning |
|---|---|---|
| `id` | `str` | Unique ID across sources (`"<source>:<slug>:<raw_id>"`) |
| `title` | `str` | Job posting title |
| `company` | `str` | Company display name or slug |
| `location` | `str \| None` | Human-readable location, or `None` if missing |
| `remote` | `bool \| None` | `True` (remote), `False` (on-site), or `None` (unknown or hybrid) |
| `description` | `str` | Plain text stripped of HTML |
| `url` | `str` | Link to the original posting |
| `posted_at` | `str \| None` | ISO 8601 UTC timestamp, or `None` if unavailable |
| `source` | `str` | Adapter name (`"greenhouse"`, `"lever"`) |
| `date_kind` | `str \| None` | Whether `posted_at` is `"published"`, `"created"`, or `"updated"` |
| `department` | `str \| None` | Department name(s), if provided |
| `date_unknown` | `bool` | `True` when `posted_at` could not be parsed |
| `embedding_score` | `float \| None` | Cosine similarity from `EmbeddingRanker` |
| `llm_score` | `int \| None` | Effective final `0`–`100` score used for sorting reports |
| `score_result` | `ScoreResult \| None` | Full ratings, verified lists, deal-breaker fields, `model_score`, and `final_score` |

---

## How Scores Are Computed

All numeric math lives in [`src/llm/base.py`](../src/llm/base.py) and [`src/llm/skill_verifier.py`](../src/llm/skill_verifier.py), and runs **after** reading cached raw LLM outputs:

1. **Categorical sub-ratings (`LLMSubRatings`):**
   The model outputs `skills_match`, `seniority_match`, and `location_ok` as `"low"` (`2.0`), `"medium"` (`6.0`), or `"high"` (`10.0`). (Legacy numeric `0`–`10` or boolean `location_ok` values are still accepted by validators.)
2. **`model_score` (0–100):**
   $$\text{raw} = (\text{skills} \times 5.5) + (\text{seniority} \times 3.0) + (\text{location} \times 1.5)$$
   - If `location_ok == "low"` (or `False`), capped at `scoring.location_low_cap` (default `50`).
   - If `deal_breaker_found == true` and `deal_breaker_quote` passes verification, capped at `scoring.deal_breaker_cap` (default `25`).
   - Rounded and clamped to `[0, 100]`.
3. **Verification rules:**
   - **Matched skills:** Kept only if the skill (or a known alias) matches both `profile.skills` and the sanitized posting text (with prompt-injection spans stripped) via word boundaries.
   - **Deal-breaker quotes:** Controlled by `scoring.deal_breaker_checks` (default `["verbatim", "negation", "profile_overlap"]`, applied after cache lookup without changing `settings_hash`):
     1. `verbatim`: Both quote and job text are normalized (lowercase, whitespace collapsed, Unicode quotes/dashes mapped to ASCII, outer punctuation stripped from the quote). The quote must be at least **3 words** and an exact **contiguous substring** of the normalized job text.
     2. `negation`: Uses anchor terms (the stemmed content words matched from `profile_overlap`, or quote content words if none matched). For each anchor occurrence inside the quote, inspects up to **4 words immediately before it** within the same clause (stopping at `,`, `;`, `:`, `.`, `!`, `?`, or `and`/`but`/`while`/`however`/`although`), plus up to **6 same-clause words of job text before the quote** for early opening-clause anchors, and post-anchor forms like `<anchor> ... not/no longer/... required/needed/expected/necessary` (negator within 3 words after anchor). Negators: `no`, `not`, `zero`, `without`, `never`, `none`, `free of`, `no longer`, and `n't` contractions. Rejects only if **every** anchor occurrence is negated. *Heuristic limitation:* can still miss negators sitting >4 words earlier, complex nested clauses or parentheticals, or passive phrasing outside `{required, needed, expected, necessary}`.
     3. `profile_overlap`: After lowercasing, stripping punctuation, dropping stopwords, simple stemming (`s`/`ed`/`ing`/`ies`), and checking known aliases, requires `coverage = matched_content_words / entry_content_words >= 0.5` AND at least one matched content word not in `scoring.generic_terms` (picking the best-matching entry in `profile.deal_breakers`).
     Flags failing any enabled check are ignored and counted as `unverified_deal_breaker`.
4. **`final_score` (0–100):**
   - `profile_skill_coverage` (`0.0`–`1.0`): share of `profile.skills` found via word boundaries and aliases in the sanitized `title + description` (truncated to `max_job_chars`).
   - `embedding_similarity_norm` (`0.0`–`1.0`): `embedding_score` clamped to `[0.0, 1.0]`.
   - Normalized weights `(wm, wc, we)` from `scoring.weights` (defaults `0.7`, `0.2`, `0.1`):
     $$\text{blended} = wm \cdot \text{model\_score} + wc \cdot (\text{coverage} \times 100) + we \cdot (\text{emb\_norm} \times 100)$$
   - If `profile.skills` is non-empty and **zero** profile skills appear in the job text, `final_score` is capped at `scoring.zero_coverage_cap` (default `35`).
   - Rounded and clamped to `[0, 100]`.

---

## SQLite Cache & Tables ([`src/db.py`](../src/db.py))

All local persistence lives in one SQLite database (`paths.db_path`, default `jobmatcher.db`):

| Table | Primary Key | Stored Data | What Invalidates / Bypasses It |
|---|---|---|---|
| `http_cache` | `url` | Raw JSON response + timestamp | TTL expiration or `--no-cache` |
| `jobs` | `id` | Normalized job posting fields | Re-fetched updates overwrite on save |
| `job_embeddings` | `(job_id, model_name)` | Float32 embedding vector blob | Changing `embeddings.model` |
| `llm_scores` | `(source, job_id, profile_hash, model, prompt_version, settings_hash, job_text_hash)` | Raw verified model output (never `model_score` or `final_score`) | Changing profile, model, `prompt_version`, `settings_hash`, job text, or `--no-cache` |
| `model_speeds` | `model` | Measured `prompt_tok_s`, `gen_tok_s`, `seconds_per_job` | Re-running `jobmatcher check-speed` |
| `ranked_runs` | `(run_id, job_id)` | Ordered ranked job IDs + embedding scores (last 20 runs kept) | Automatic cleanup past 20 runs |

---

## Design Decisions

- **Local-first:** Running CV extraction, embeddings, and scoring locally by default ensures candidate data never leaves your machine unless you explicitly opt into OpenRouter.
- **Adapters instead of AI plumbing:** Explicit Python adapters per source make HTTP fetching, retries, rate limits, and terms compliance predictable, while preventing the LLM from choosing URLs or guessing fields.
- **Verification of model output:** Small models hallucinate skills and paraphrase quotes, so every claimed skill and deal-breaker quote is checked against the sanitized posting before affecting decisions.
- **Final score computed in code:** Computing `model_score` and `final_score` in Python after SQLite cache lookup keeps arithmetic deterministic and lets you tune weights or caps without re-running the LLM.
- **Synthetic benchmark:** Pinning a self-contained synthetic benchmark dataset enables reproducible offline model checks without leaking personal CVs or real employer postings.
- **Synthetic fixtures only:** Keeping all committed test and benchmark data fictional prevents copyright, privacy, and terms-of-service issues in the repository.
- **No scraping:** Accessing only official public APIs and feeds with documented `TERMS.md` notes avoids violating site terms that prohibit automated scraping.
