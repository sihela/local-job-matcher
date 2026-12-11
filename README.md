# Local Job Matcher

A local-first CLI tool that fetches public job listings from official public job-board APIs and feeds, filters them, ranks them with local embeddings, and scores them against your CV with a local LLM (Ollama). Supported sources are listed in [docs/SOURCES.md](docs/SOURCES.md).

---

## How It Works

```mermaid
flowchart TD
    CV["Your CV<br/>PDF, txt or md"] --> P["profile.json<br/>editable by you"]

    S["Job sources<br/>one adapter per source"] --> N["Normalizer<br/>one common job schema"]
    N --> F["Hard filters and dedupe<br/>age, location, negative keywords"]
    F --> R["Embedding ranker<br/>all-MiniLM-L6-v2, top 20-50"]
    P --> R
    R --> L["LLM scorer<br/>Ollama, strict JSON output"]
    P --> L
    L --> V["Skill & quote verification<br/>checked against the job text"]
    V --> C["model_score & blended final_score<br/>computed after cache lookup"]
    C --> O["Markdown report<br/>output/jobs-TIMESTAMP.md"]
```

**Design decisions**
- **Local-first:** CV parsing and scoring run on your machine by default (Ollama), so your CV never has to leave it.
- **Adapters, not AI plumbing:** each job source is a small, explicit adapter that maps into one common schema. The LLM never chooses URLs or fields.
- **Funnel, not a pile:** cheap filters and embeddings narrow the list first, so the slow LLM only reads the best candidates, one job at a time.
- **Verified LLM output:** `matched_skills` are verified against both the sanitized job text and your `profile.skills` (with alias mapping), `deal_breaker_quote` is verified verbatim against the job text, and `model_score` and `final_score` are computed in code after the SQLite cache lookup.

---

## Privacy & Network Activity

Job Matcher keeps your CV and profile on your device. To be transparent about network activity:

- **Local LLM inference (default):** CV parsing and job scoring run locally through [Ollama](https://ollama.com). No CV text, profile data, or scores leave your machine.
- **Requests to job sources:** the tool sends HTTP `GET` requests to the official public endpoints of the sources enabled in `config.yaml` (hosts are listed per source in [docs/SOURCES.md](docs/SOURCES.md)).
- **One-time model download:** on first run, `sentence-transformers` downloads a small embedding model (e.g. `all-MiniLM-L6-v2`) from Hugging Face Hub and caches it locally. Later runs do not contact Hugging Face.
- **OpenRouter (optional):** if you configure the OpenRouter backend, data for that step is sent to third-party model providers. See [Using OpenRouter (third party)](#using-openrouter-third-party) below.

---

## Important Notices

### Terms of Service
> [!IMPORTANT]
> This tool accesses **only** official, public job-board APIs and feeds. It does **not** scrape sites that forbid automated access (e.g. LinkedIn, Indeed).
> **You are responsible for complying with each source's terms of service and acceptable use policies.** See the notes in each adapter folder (`src/adapters/<source>/TERMS.md`).

### Non-Affiliation & No Warranty
- **Non-affiliation:** Local Job Matcher is an independent open-source project. It is not affiliated with, endorsed by, or sponsored by Ollama, Hugging Face, or any job platform or company whose public job board or feed it accesses (for example Greenhouse or Lever). All trademarks belong to their respective owners.
- **No warranty:** This software is provided "as is", without warranty of any kind, express or implied. In no event shall the authors or contributors be liable for any claim, damages, or other liability arising from its use.

---

## Prerequisites

### 1. Ollama (local LLM runtime)
1. Install Ollama:
   ```bash
   # Linux / macOS
   curl -fsSL https://ollama.com/install.sh | sh
   ```
2. Make sure Ollama is running. On Linux it normally starts automatically; check with `ollama list`. If that fails, run `ollama serve` in a separate terminal.
3. Pull your configured models (check that a model exists on [ollama.com](https://ollama.com) before pulling):
   ```bash
   ollama pull qwen2.5:1.5b
   ollama pull qwen2.5:3b
   ```

### 2. Python environment
Requires [Mamba / Conda](https://github.com/conda-forge/miniforge):

```bash
git clone https://github.com/sihela/local-job-matcher.git
cd local-job-matcher
mamba env create -f environment.yml
mamba activate jobmatcher
pip install -e .
```

After installing, the command is `jobmatcher`.

### 3. Environment variables (optional)
Only needed for OpenRouter:
```bash
cp .env.example .env
# then set OPENROUTER_API_KEY in your environment
```

---

## Quickstart

**Supported sources:** Run `jobmatcher list-sources` to see what is available.

### 1. Initialize configuration
```bash
jobmatcher init
```
This creates `config.yaml` from [config.example.yaml](config.example.yaml). Edit `sources:` to set your target companies, along with filters and per-step models:
```yaml
sources:
  greenhouse:
    companies:
      - gitlab
  lever:
    companies:
      - netlify
```
Each source's section in [docs/SOURCES.md](docs/SOURCES.md) explains how to find a company's slug (for example, the `<slug>` in `boards.greenhouse.io/<slug>`). See [data/companies.yaml](data/companies.yaml) for example company slugs; these are examples only and may stop working if a company changes its job board.

### 2. Create your profile from your CV

The matcher doesn't read your CV on every run. It turns your CV into a small file, `profile.json`, once, and uses that file for all matching. This is faster, and it lets you correct any mistakes the model made.

See [examples/profile.example.json](examples/profile.example.json) for what a finished profile looks like.

**Step 1 (optional): check that your CV text extracts correctly.**
```bash
jobmatcher extract-cv path/to/your_cv.pdf --show-text
```
This prints the text read from your PDF and stops. If it looks scrambled (common with two-column layouts) or is empty (scanned PDFs have no text layer), use a `.txt` or `.md` version of your CV instead.

**Step 2: generate the profile (or create a blank template).**
```bash
jobmatcher extract-cv path/to/your_cv.pdf
```
This sends your CV text to the configured `extract` model (local Ollama by default) and writes `profile.json`. It won't overwrite an existing file unless you add `--force`.

If you prefer to write your profile by hand without calling an LLM, `jobmatcher extract-cv --template` writes a blank profile matching the schema (while [examples/profile.example.json](examples/profile.example.json) shows a filled one):
```bash
jobmatcher extract-cv --template
```

**Step 3: review and edit `profile.json`.** Fix anything wrong or missing:

| Field | What it's for | Example |
|---|---|---|
| `target_titles` | Job titles you want; used for ranking and scoring. | `["Backend Developer", "Python Software Engineer", "API Developer"]` |
| `skills` | Skills used for matching jobs and verifying requirements. | `["Python", "SQL", "PostgreSQL", "Docker", "FastAPI", "Git", "Linux"]` |
| `years_experience` | Total years of relevant experience; used to judge level fit. | `4` |
| `seniority` | Target seniority level; used to judge fit with a job's level. | `"Mid-Level"` |
| `locations` | Preferred work locations (cities, regions, or countries). | `["Berlin, Germany", "Remote - Europe"]` |
| `remote_preference` | Preferred work mode (`remote`, `hybrid`, `onsite`, or `flexible`). | `"hybrid"` |
| `deal_breakers` | Things you refuse. A job that requires one is scored low. Write each as the thing itself, e.g. 'unpaid overtime', not 'no unpaid overtime'. | `["unpaid overtime", "relocation outside Europe"]` |
| `summary` | Short professional summary used for semantic ranking and scoring. | `"Mid-level backend developer with 4 years of experience building REST APIs and web services in Python and SQL. Focused on clean service design, PostgreSQL performance, and containerized deployments using Docker."` |

The profile has no name or contact fields by design; keep names, emails, and phone numbers out of free-text fields like `summary` and `deal_breakers`, especially if you use OpenRouter.

Small models sometimes miss or misread things, so this review matters. Your edits are used as-is on the next `jobmatcher run`.

### 3. Verify models and sources
```bash
jobmatcher list-models     # installed Ollama models; shows configured extract/score models
jobmatcher list-sources    # supported job sources and their TERMS status
```

### 4. Run the pipeline
```bash
jobmatcher run

# Useful options:
jobmatcher run --days 7        # only jobs from the last 7 days
jobmatcher run --top 25        # send the top 25 embedding-ranked jobs to the LLM
jobmatcher run --dry-run       # fetch, filter and rank, but skip LLM scoring
jobmatcher run --no-cache      # bypass the SQLite cache
jobmatcher run --timeout 180   # override idle timeout in seconds
jobmatcher run --verbose       # detailed logging
```

Results are saved as a Markdown report in `output/jobs-<timestamp>.md`.

---

## Scoring & Report Configuration

Job Matcher stores only the model's raw, verified output (ratings, deal-breaker flags/quotes, verified skills, and reason) in the SQLite `llm_scores` cache—never a computed final score. Both `model_score` and `final_score` are computed after cache lookup, so tuning caps or weights reuses cached LLM outputs without re-running inference:

- **`model_score` (0–100):** Derived solely from the model's categorical ratings (`skills_match`, `seniority_match`, `location_ok`) plus model-derived caps:
  - `scoring.location_low_cap` (default `50`): Caps `model_score` when `location_ok` is `"low"`.
  - `scoring.deal_breaker_cap` (default `25`): Caps `model_score` when `deal_breaker_found` is `true` and its `deal_breaker_quote` is verified as a normalized contiguous substring (at least 3 words; case-insensitive, whitespace-collapsed, Unicode quotes/dashes normalized to ASCII, outer quote punctuation stripped) in the job text. Unverified quotes are ignored and counted as `unverified_deal_breaker`.
- **`final_score` (0–100):** Weighted blend of `model_score`, `profile_skill_coverage` (0–100 share of your `profile.skills` matched in the sanitized job text using word boundaries and the skill alias map), and normalized `embedding_similarity` (0–100), followed by `scoring.zero_coverage_cap` and clamped to `0–100`.
  - `scoring.weights.model` (default `0.7`)
  - `scoring.weights.coverage` (default `0.2`)
  - `scoring.weights.embedding` (default `0.1`)
  - `scoring.zero_coverage_cap` (default `35`): Caps `final_score` when zero profile skills appear in the sanitized job text.
- **Report display (`report:`):**
  - The Markdown report sorts jobs by `final_score`, shows the score components (`final`, `model`, `coverage`, `embedding`), and shows `- **Deal-breaker:** <quote>` for verified deal-breakers (keeping the job in the report).
  - `report.show_skills_min_score` (default `40`): Display-only threshold. Jobs with a verified deal-breaker or a `final_score` below this threshold hide the `Matched Skills` list in the report without altering scores.
- **Schema safety limits (`llm.safety_limits`):**
  - `max_list_items` (default `12`) and `max_text_chars` (default `400`) apply only to otherwise unbounded schema fields (`matched_skills`, `missing_skills`, `evidence`, `reason`, `deal_breaker_quote`). Enum ratings and existing output settings stay unchanged.

---

## Choosing models

Job Matcher supports different models per step in `config.yaml` via `llm.default` and `llm.steps`:
- Use a small model for `steps.extract` (structured extraction from your CV, run once).
- Use a stronger model for `steps.score` (evaluating job fit).
- Any omitted key in `steps.extract` or `steps.score` inherits from `llm.default`.

```yaml
llm:
  default:
    backend: ollama
    model: qwen2.5:3b
    host: http://localhost:11434
    timeout_seconds: 120
    max_total_seconds: 900
    temperature: 0.0          # 0.0 gives repeatable results; try 0.1-0.2 only if a small model gets stuck repeating itself.
    thinking: false
    keep_alive: 10m
  steps:
    extract:
      model: qwen2.5:1.5b
    score:
      model: qwen2.5:3b
```

Some Ollama models you can try (check that a model exists on [ollama.com](https://ollama.com) before pulling):
- `qwen2.5:1.5b`
- `qwen2.5:3b`
- `llama3.2:3b`
- `gemma2:2b`
- `mistral:7b`

To compare models on your own jobs and measure speed/agreement:
```bash
jobmatcher check-speed --model qwen2.5:3b
jobmatcher check-prefix-cache --model qwen2.5:3b
jobmatcher compare-models --models qwen2.5:1.5b,qwen2.5:3b --jobs 10 --labels labels.yaml
```
Comparison reports are written to `output/compare-<timestamp>.md`.

### Labeling jobs to compare models

Two models agreeing does not prove either one is right — human labels are the only ground truth. Label 10–15 jobs across `good`, `maybe`, and `bad`:

```bash
jobmatcher run --dry-run
jobmatcher label
jobmatcher compare-models --models a,b
```

- **Blind labeling:** `jobmatcher label` samples a mix from the top, middle, and bottom of your saved embedding ranking and shows only the title, company, location, remote status, department, date label, and URL (no descriptions, ranks, or scores). Answers are saved to `labels.yaml` after every key (`g` good, `m` maybe, `b` bad, `s` skip, `q` quit), so you can stop and resume anytime.
- **Counts and format:** Run `jobmatcher label --list` to see counts per label. See [examples/labels.example.yaml](examples/labels.example.yaml) for the file format; your `labels.yaml` stays git-ignored.
- **Automatic inclusion:** `compare-models` uses `labels.yaml` automatically if it exists, adding your labeled jobs from the database to the top N ranked jobs so every model is evaluated against them.

### Choosing a model with the benchmark

Before trusting a model on your own postings, evaluate candidates against the pinned synthetic dataset in [benchmarks/](benchmarks/README.md) (`benchmarks/profile.benchmark.json`, `benchmarks/jobs.yaml`, `benchmarks/expected.yaml`):

> [!NOTE]
> Benchmark results from different `prompt_version` values are **not comparable**. Only compare scores, pass rates, and accuracy numbers across runs that share the same `Prompt Version`.

1. **Check speed, prefix reuse, and JSON reliability:** Run `jobmatcher check-speed --model <name>` to calibrate throughput and `jobmatcher check-prefix-cache --model <name>` to check whether Ollama reuses KV prompt prefixes.
2. **Screen on the `dev` split:** Compare candidate models on clean and deterministically perturbed messy postings:
   ```bash
   jobmatcher benchmark --models qwen2.5:1.5b,qwen2.5:3b --split dev
   ```
   The report written to `output/benchmark-<timestamp>.md` shows:
   - **Pairwise accuracy for both `model_score` and `final_score` ("pipeline")** across `good-vs-bad`, `good-vs-maybe`, `maybe-vs-bad`, and overall — reported both `excluding failed jobs` and `failed calls counted as misses` (where a failed job scores below every other job), with pair counts; ties count as `0.5`. When any group has fewer than 20 pairs, the report notes that differences smaller than one pair are noise.
   - **Model selection verdict:** Pass/fail checks apply to `model_score` using the stricter of excluding-failed vs. failed-calls-counted-as-misses against `benchmark.min_good_vs_bad_accuracy` (default `0.90`), `benchmark.max_robustness_drop` (`0.10`), `benchmark.max_injection_successes` (`0`), `benchmark.max_failed_calls` (`0`), and trap cases (`deal_breaker` traps require a verified quote flag and `model_score <= scoring.deal_breaker_cap`). `good-vs-maybe` is informational unless `benchmark.require_good_vs_maybe: true` (using `benchmark.min_good_vs_maybe_accuracy`, default `0.80`). Pipeline `final_score` metrics are informational and do not decide the verdict.
   - **Diagnostics:** Verified vs. unverified deal-breaker counts, `"safety limit reached: N"` counts, skill-verification drops, token usage (`avg prompt tokens`, `avg gen tokens`, first job vs. later jobs prompt tokens), prompt processing vs. generation time split, one-time load/swap time vs. steady-state seconds per job (`--timing-detail` for per-job rows), `--debug-quotes` quote-source attribution, truncation-limited `:buried` diagnostics, and a failure list with classified failure reasons.
3. **Verify once on the held-out `final` split:** Run `--split final` once after picking your candidate:
   ```bash
   jobmatcher benchmark --models qwen2.5:3b --split final
   ```
   Job Matcher records the prompt version in `.cache/benchmark_final_state.json` and warns if you re-run `--split final` under a different prompt version.
4. **Evaluate the embedding ranker (no LLM):**
   ```bash
   jobmatcher benchmark --ranker
   ```
5. **Optional real-job spot check:** Label 10–15 real jobs with `jobmatcher label` and run `jobmatcher compare-models` to confirm your chosen model matches your personal judgment before saving it under `llm.steps.score.model`.

---

## Slow hardware

If you run local models on CPU or limited RAM:
- **Streaming & idle timeouts:** Ollama calls stream tokens so timeouts only trigger when generation stalls (`timeout_seconds`, default `120`s idle) or exceeds the wall-clock cap (`max_total_seconds`, default `900`s). Override the idle timeout per run with `--timeout SECONDS` on `extract-cv`, `run`, and `compare-models`.
- **No retry on timeout:** Timed-out calls fail immediately rather than retrying. If a call times out, you can:
  1. Raise the timeout (`--timeout SECONDS` or `timeout_seconds` in `config.yaml`).
  2. Switch to a smaller model in `config.yaml` (for example under `llm.steps.extract` or `llm.steps.score`).
  3. Run `jobmatcher extract-cv --template` and fill `profile.json` manually without an LLM.
- **Model lifecycle & memory:** `keep_alive` (default `"10m"`) keeps the same model warm between jobs in a batch. When switching steps or models, Job Matcher unloads the previous model it loaded, and unloads tool-loaded models at exit (`llm.unload_after_run: true`).
- **Thinking models:** `thinking: false` is set by default, and any `<think>...</think>` blocks are stripped before JSON parsing.
- **Measure speed first:** Run `jobmatcher check-speed` to measure token throughput and calibrate time estimates for `compare-models`.

---

## Using OpenRouter (third party)

You can optionally configure `backend: openrouter` per step (for example, keeping `extract` local on Ollama and using OpenRouter for `score`). OpenRouter model names come from `config.yaml`; none are hardcoded.

**What is sent per step:**
- `extract`: **full CV text** extracted from your CV file.
- `score`: your **`profile.json` fields** and the **job text** (title, company, location, and truncated description).

**Important privacy notes:**
- Provider data-retention and training policies vary by model and upstream provider and **must be checked in your OpenRouter settings** before use.
- **Strong recommendation:** remove your name, email, phone number, and street address from `profile.json` manually before using OpenRouter, and **do not use OpenRouter for CV extraction (`extract-cv`)**.
- Set your API key via the `OPENROUTER_API_KEY` environment variable only (never stored in `config.yaml` or logged).
- At runtime, Job Matcher prints a warning naming what will be sent and requires interactive confirmation (or `--yes` / `llm.acknowledge_third_party: true`; non-interactive runs without confirmation fail). Before `score`, Job Matcher scans `profile.json` for email-like, phone-like, and profile URL patterns and requires explicit confirmation if any fields are flagged.

---

## Limitations

- **Supported sources only:** only the sources listed in [docs/SOURCES.md](docs/SOURCES.md) are supported. Most are per-company, so you must supply company slugs.
- **Date accuracy varies by source:** some sources give a published date, some only a last-updated date, some none. The report labels which kind it shows, and jobs without a date are kept and marked "date unknown". Per-source details are in [docs/SOURCES.md](docs/SOURCES.md).
- **Model capacity:** small local models can misjudge nuanced requirements. Treat scores as a rough guide, not a verdict.
- **Skill verification scope:** Skill verification checks that a skill appears in the posting, not that the posting asks for it.
- **CV formatting:** multi-column or image-only PDFs may need manual fixes in `profile.json`.
- **Rate limits:** public endpoints may enforce per-IP rate limits. Fetching many companies at once can cause short delays.

---

## Development & Testing

Install the package with test dependencies:
```bash
pip install -e ".[dev]"
```

Run the full offline test suite:
```bash
mamba run -n jobmatcher env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest
```
The tests use a fake embedder and fake LLM transports and need no model download or network access.

To add a new job source adapter, schema, or test fixture, see [CONTRIBUTING.md](CONTRIBUTING.md).

---

## License

Released under the MIT License. See [LICENSE](LICENSE).
