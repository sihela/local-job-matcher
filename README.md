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
    L --> V["Skill verification<br/>checked against the job text"]
    V --> C["Final score and sorting<br/>computed in code"]
    C --> O["Markdown report<br/>output/jobs-TIMESTAMP.md"]
```

**Design decisions**
- **Local-first:** CV parsing and scoring run on your machine by default (Ollama), so your CV never has to leave it.
- **Adapters, not AI plumbing:** each job source is a small, explicit adapter that maps into one common schema. The LLM never chooses URLs or fields.
- **Funnel, not a pile:** cheap filters and embeddings narrow the list first, so the slow LLM only reads the best candidates, one job at a time.
- **Verified LLM output:** matched and missing skills are checked against the actual job text, and the final score and sorting are computed in code, not by the model.

---

## Privacy & Network Activity

Job Matcher keeps your CV and profile on your device. To be transparent about network activity:

- **Local LLM inference (default):** CV parsing and job scoring run locally through [Ollama](https://ollama.com) (e.g. `qwen2.5:3b`). No CV text, profile data, or scores leave your machine.
- **Requests to job sources:** the tool sends HTTP `GET` requests to the official public endpoints of the sources enabled in `config.yaml` (hosts are listed per source in [docs/SOURCES.md](docs/SOURCES.md)).
- **One-time model download:** on first run, `sentence-transformers` downloads a small embedding model (e.g. `all-MiniLM-L6-v2`, ~80 MB) from Hugging Face Hub and caches it locally. Later runs do not contact Hugging Face.
- **OpenRouter (optional):** if you configure the OpenRouter backend, your CV text (during `extract-cv`) and your profile plus job descriptions (during `run`) are sent to third-party model providers.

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
3. Pull the default model (~1.9 GB):
   ```bash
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
# then set OPENROUTER_API_KEY in .env
```

---

## Quickstart

**Supported sources:** Run `jobmatcher list-sources` to see what is available.

### 1. Initialize configuration
```bash
jobmatcher init
```
This creates `config.yaml` from [config.example.yaml](config.example.yaml). Edit it to set your target companies, filters, and model. Each source's section in [docs/SOURCES.md](docs/SOURCES.md) explains how to find a company's slug (for example, the `<slug>` in `boards.greenhouse.io/<slug>`). See [data/companies.yaml](data/companies.yaml) for example company slugs; these are examples only and may stop working if a company changes its job board.

### 2. Create your profile from your CV

The matcher doesn't read your CV on every run. It turns your CV into a small file, `profile.json`, once, and uses that file for all matching. This is faster, and it lets you correct any mistakes the model made.

**Step 1 (optional): check that your CV text extracts correctly.**
```bash
jobmatcher extract-cv path/to/your_cv.pdf --show-text
```
This prints the text read from your PDF and stops. If it looks scrambled (common with two-column layouts) or is empty (scanned PDFs have no text layer), use a `.txt` or `.md` version of your CV instead.

**Step 2: generate the profile.**
```bash
jobmatcher extract-cv path/to/your_cv.pdf
```
This sends your CV text to the configured model (local Ollama by default) and writes `profile.json`. It won't overwrite an existing file unless you add `--force`. If you use OpenRouter, your CV text is sent to a third party at this step.

**Step 3: review and edit `profile.json`.** Fix anything wrong or missing:

| Field | What it's for |
|---|---|
| `target_titles` | Job titles you want; used for ranking and scoring. |
| `skills` | Skills used for matching jobs and verifying requirements. |
| `years_experience` | Total years of relevant experience; used to judge level fit. |
| `seniority` | Target seniority level; used to judge fit with a job's level. |
| `locations` | Preferred work locations (cities, regions, or countries). |
| `remote_preference` | Preferred work mode (`remote`, `hybrid`, `onsite`, or `flexible`). |
| `deal_breakers` | Things to avoid when scoring jobs. |
| `summary` | Short professional summary used for semantic ranking and scoring. |

Small models sometimes miss or misread things, so this review matters. Your edits are used as-is on the next `jobmatcher run`.

### 3. Verify models and sources
```bash
jobmatcher list-models     # installed Ollama models; shows the configured one
jobmatcher list-sources    # supported adapters and their TERMS status
```

### 4. Run the pipeline
```bash
jobmatcher run

# Useful options:
jobmatcher run --days 7        # only jobs from the last 7 days
jobmatcher run --top 25        # send the top 25 embedding-ranked jobs to the LLM
jobmatcher run --dry-run       # fetch, filter and rank, but skip LLM scoring
jobmatcher run --no-cache      # bypass the SQLite cache
jobmatcher run --verbose       # detailed logging
```

Results are saved as a Markdown report in `output/jobs-<timestamp>.md`.

---

## Limitations

- **Supported sources only:** only the sources listed in [docs/SOURCES.md](docs/SOURCES.md) are supported. Most are per-company, so you must supply company slugs.
- **Date accuracy varies by source:** some sources give a published date, some only a last-updated date, some none. The report labels which kind it shows, and jobs without a date are kept and marked "date unknown". Per-source details are in [docs/SOURCES.md](docs/SOURCES.md).
- **Model capacity:** 3B models fit in 8 GB RAM, but small models can misjudge nuanced requirements. Treat scores as a rough guide, not a verdict.
- **CV formatting:** multi-column or image-only PDFs may need manual fixes in `profile.json`.
- **Rate limits:** public endpoints may enforce per-IP rate limits. Fetching many companies at once can cause short delays.

---

## Development & Testing

Run the full offline test suite:
```bash
mamba run -n jobmatcher env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest
```
The tests use a fake embedder and need no model download.

To add a new ATS adapter, schema, or test fixture, see [CONTRIBUTING.md](CONTRIBUTING.md).

---

## License

Released under the MIT License. See [LICENSE](LICENSE).
