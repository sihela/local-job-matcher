# Local Job Matcher

A local-only, privacy-first CLI tool for fetching public job listings from official ATS endpoints (Greenhouse, Lever), filtering them, semantically ranking them using local embeddings, and scoring matches against your CV with a local LLM (Ollama).

---

## Important Notices

### Compliance & Terms of Service
> [!IMPORTANT]
> This tool accesses only official, public job board APIs and RSS endpoints. It **does not** scrape sites that forbid automated access (e.g. LinkedIn, Indeed).
> **Users are solely responsible for complying with each source's terms of service and acceptable use policies.** Please review the terms documentation located in each adapter folder (`src/adapters/<source>/TERMS.md`).

### Data Privacy & Local-First Design
- **Local LLM (Default)**: By default, Job Matcher runs completely on your machine using [Ollama](https://ollama.ai) (`qwen2.5:3b`) and `sentence-transformers` (`all-MiniLM-L6-v2`). No CV data or job listings leave your device.
- **OpenRouter (Optional)**: If you explicitly configure the OpenRouter backend in `config.yaml`, **your CV text and job descriptions will be sent over the internet to third-party model providers**.

---

## Installation

Ensure you have [Mamba / Conda](https://github.com/conda-forge/miniforge) installed and activate the `jobmatcher` environment:

```bash
# If running commands inside the jobmatcher environment:
pip install -e .

# Or run directly via mamba:
mamba run -n jobmatcher jobmatcher --help
```

---

## Quickstart Guide

### 1. Initialize Configuration
Generate a starter `config.yaml`:
```bash
jobmatcher init
```
Edit `config.yaml` to configure target companies (Greenhouse tokens, Lever slugs), filter rules, and your preferred model.

### 2. Extract Your Profile from CV
Extract your skills, experience, and target roles from your CV (`.pdf`, `.txt`, or `.md`):
```bash
# Preview extracted raw text:
jobmatcher extract-cv path/to/your_cv.pdf --show-text

# Generate editable profile.json:
jobmatcher extract-cv path/to/your_cv.pdf
```
Review and customize `profile.json` as needed. The matcher evaluates against this JSON profile, never the raw PDF.

### 3. Check Models and Sources
```bash
# Verify available ATS sources and documentation:
jobmatcher list-sources

# List installed Ollama models and verify the configured model:
jobmatcher list-models
```

### 4. Run the Job Matcher Pipeline
```bash
# Run full pipeline:
jobmatcher run

# Options:
jobmatcher run --days 7              # Only jobs from the last 7 days
jobmatcher run --top 25              # Score top 25 embedding-ranked jobs
jobmatcher run --dry-run             # Fetch, filter & rank without LLM scoring
jobmatcher run --no-cache            # Bypass SQLite cache
jobmatcher run --verbose             # Enable detailed logging
```

The tool writes a formatted Markdown report to `output/jobs-<timestamp>.md` with matched skills, missing skills, and detailed scoring reasons.

---

## Architecture & Pipeline

```text
[Adapters: Greenhouse, Lever]
            ↓
  [Common Schema Normalization]
            ↓
    [Hard Filters & Dedupe]       (Age <= N days, Remote/Location, Negative Keywords)
            ↓
   [Embedding Ranker (Local)]      (sentence-transformers all-MiniLM-L6-v2, top 20-50)
            ↓
    [LLM Scorer (Ollama)]         (Strict JSON schema, skill verification against text)
            ↓
   [Deterministic Scoring]        (Computed in code, sorted descending)
            ↓
     [Markdown Report]            (output/jobs-<timestamp>.md)
```

---

## Running Tests

Run the full offline test suite:
```bash
mamba run -n jobmatcher pytest
```
