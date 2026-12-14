# Local Job Matcher

A local-first command-line tool that fetches public job listings from official job-board APIs, filters them with your rules, ranks them with local sentence embeddings, and scores the top matches against your CV using a local language model (Ollama). Supported sources are listed in [docs/SOURCES.md](docs/SOURCES.md).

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

**Design summary** (see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for formulas, schemas, and cache tables):
- **Local-first:** CV parsing, embeddings, and scoring run on your machine by default (Ollama), so your CV never leaves your device.
- **Explicit adapters:** Each job source is plain Python mapping into one common schema; the LLM never chooses URLs or API endpoints.
- **Verified output:** Claimed skills and deal-breaker quotes are checked against the sanitized job text (`scoring.deal_breaker_checks`: `verbatim`, `negation` 6-word-window heuristic, and `profile_overlap` with `profile.deal_breakers`) before scores are computed in Python.

---

## Privacy & Network Activity

- **Local LLM inference (default):** Runs locally via [Ollama](https://ollama.com); no CV text, profile data, or scores leave your machine.
- **Job source requests:** Sends HTTP `GET` requests only to the official public APIs configured in `config.yaml` (see [docs/SOURCES.md](docs/SOURCES.md)).
- **One-time embedding download:** On first run, `sentence-transformers` downloads the configured embedding model (default `all-MiniLM-L6-v2`) from Hugging Face Hub and caches it locally.
- **Optional OpenRouter backend:** If you opt into `backend: openrouter` for a step, CV or profile/job text is sent to third-party API providers (requires explicit confirmation). See [docs/MODELS.md](docs/MODELS.md#using-openrouter-third-party-cloud-api) for privacy rules and safeguards.

---

## Important Notices

### Terms of Service
> [!IMPORTANT]
> This tool accesses **only** official, public job-board APIs and feeds. It does **not** scrape sites that forbid automated access (such as LinkedIn or Indeed).
> **You are responsible for complying with each source's terms of service and acceptable use policies.** See the notes in each adapter folder (`src/adapters/<source>/TERMS.md`).

### Non-Affiliation & No Warranty
- **Non-affiliation:** Local Job Matcher is an independent open-source project. It is not affiliated with, endorsed by, or sponsored by Ollama, Hugging Face, or any job platform or company whose public job board it accesses (for example Greenhouse or Lever). All trademarks belong to their respective owners.
- **No warranty:** This software is provided "as is", without warranty of any kind, express or implied. In no event shall the authors or contributors be liable for any claim, damages, or other liability arising from its use.

---

## Prerequisites

1. **Ollama (local LLM runtime):**
   ```bash
   # Linux / macOS
   curl -fsSL https://ollama.com/install.sh | sh
   ```
   Verify Ollama is running with `ollama list` (or start it with `ollama serve`), then pull the models you want (check tags on [ollama.com](https://ollama.com) first):
   ```bash
   ollama pull qwen2.5:1.5b
   ollama pull qwen2.5:3b
   ```
2. **Python environment ([Mamba / Conda](https://github.com/conda-forge/miniforge)):**
   ```bash
   git clone https://github.com/sihela/local-job-matcher.git
   cd local-job-matcher
   mamba env create -f environment.yml
   mamba activate jobmatcher
   pip install -e .
   ```
   If you install without `environment.yml`, install CPU-only PyTorch first with `pip install torch --index-url https://download.pytorch.org/whl/cpu`, because the default Linux PyPI build downloads gigabytes of CUDA libraries and may not support older GPUs; embeddings run fine on CPU.
3. **Environment variables (optional, OpenRouter only):**
   ```bash
   cp .env.example .env
   # then set OPENROUTER_API_KEY in your environment
   ```

---

## Quickstart

### 1. Initialize configuration
```bash
jobmatcher init
```
Creates `config.yaml` from [config.example.yaml](config.example.yaml). Edit `sources:` to add company slugs from [docs/SOURCES.md](docs/SOURCES.md) (see [data/companies.yaml](data/companies.yaml) for example slugs). All config options, scoring weights, and cache rules are documented in [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

### 2. Create and review `profile.json`
Convert your CV into `profile.json` once (or create a blank template without an LLM):

```bash
jobmatcher extract-cv path/to/your_cv.pdf --show-text   # inspect extracted PDF text first
jobmatcher extract-cv path/to/your_cv.pdf               # extract into profile.json
jobmatcher extract-cv --template                        # create a blank template manually
```

Open `profile.json` (compare against [examples/profile.example.json](examples/profile.example.json)) and fix any errors:

| Field | Purpose | Example |
|---|---|---|
| `target_titles` | Target job titles for ranking and scoring | `["Backend Developer", "Python Software Engineer"]` |
| `skills` | Skills used for matching and coverage verification | `["Python", "SQL", "PostgreSQL", "Docker", "FastAPI"]` |
| `years_experience` | Total years of relevant experience | `4` |
| `seniority` | Target seniority level | `"Mid-Level"` |
| `locations` | Preferred work cities, regions, or countries | `["Berlin, Germany", "Remote - Europe"]` |
| `remote_preference` | Preferred mode (`remote`, `hybrid`, `onsite`, `flexible`) | `"hybrid"` |
| `deal_breakers` | Things you refuse (write the thing itself, not a rule) | `["unpaid overtime", "relocation outside Europe"]` |
| `summary` | Short summary used for semantic ranking and scoring | `"Mid-level backend developer focused on Python APIs."` |

Keep names, emails, and phone numbers out of `profile.json`.

### 3. Check sources and models, then run
```bash
jobmatcher list-sources
jobmatcher list-models
jobmatcher run
```

Common `run` flags: `--days` (`-d`), `--top` (`-t`), `--dry-run`, `--no-cache`, `--timeout`, `--backend`, `--model` (`-m`), `--yes` (`-y`), `--config` (`-c`), `--verbose` (`-v`). Reports are saved to `output/jobs-<timestamp>.md`.

To measure model speed (`check-speed`), blind-label real jobs (`label`), compare models (`compare-models`), or test models on the synthetic benchmark (`benchmark`), see [docs/MODELS.md](docs/MODELS.md) and [docs/BENCHMARK.md](docs/BENCHMARK.md).

> [!NOTE]
> Benchmark results from different `prompt_version` values are **not comparable**. See [docs/BENCHMARK.md](docs/BENCHMARK.md) before comparing benchmark runs.

---

## Limitations

- **Supported sources only:** Only the sources in [docs/SOURCES.md](docs/SOURCES.md) are supported, and most require explicit company slugs.
- **Date accuracy varies:** Some sources provide publish dates, some only update dates, and some omit dates (`"date unknown"`).
- **Small-model judgment:** Small local models can misread nuanced requirements; treat scores as a triage aid, not a final verdict.
- **Skill verification scope:** Verification checks whether a skill appears in the sanitized job text, not whether the posting marks it required vs. optional.
- **PDF layout quirks:** Multi-column or image-only PDFs may require converting to `.txt`/`.md` or editing `profile.json` by hand.
- **Public rate limits:** Fetching many company boards at once can trigger HTTP throttling delays.

---

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — pipeline stages, schemas, score computation, and SQLite cache keys.
- [docs/CONFIGURATION.md](docs/CONFIGURATION.md) — every key in `config.yaml`, defaults, timeouts, and cache invalidation.
- [docs/MODELS.md](docs/MODELS.md) — per-step model selection, hardware notes, OpenRouter privacy, real-job comparison (`check-speed`, `label`, `compare-models`), and recorded benchmark runs.
- [docs/BENCHMARK.md](docs/BENCHMARK.md) — running `jobmatcher benchmark`, reading reports, warning rules, JSON sidecar schema, and adding cases.
- [docs/SOURCES.md](docs/SOURCES.md) — supported job sources, slug lookup, normalization quirks, and limitations.
- [docs/TERMS_TEMPLATE.md](docs/TERMS_TEMPLATE.md) — compliance checklist template for adding new adapters.
- [CHANGELOG.md](CHANGELOG.md) — version history and notable changes.
- [CONTRIBUTING.md](CONTRIBUTING.md) — adapter rules, fixture guidelines, and test workflow.
- [Troubleshooting](#troubleshooting) — common runtime and PyTorch CUDA setup fixes.

---

## Troubleshooting

- **`CUDA error: no kernel image is available for execution on the device`**: Your installed PyTorch CUDA build does not include kernels for your GPU's compute capability. Set `embeddings.device: cpu` in `config.yaml` (default in new configs) or install CPU-only PyTorch (`pip install torch --index-url https://download.pytorch.org/whl/cpu`).

---

## Development & Testing

```bash
pip install -e ".[dev]"
mamba run -n jobmatcher env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest
```

Tests run fully offline using fake embeddings and fake LLM/HTTP transports. Released under the MIT License ([LICENSE](LICENSE)).
