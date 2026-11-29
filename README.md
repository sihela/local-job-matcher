# Local Job Matcher

A local-only, privacy-oriented CLI tool for fetching public job listings from official ATS endpoints (Greenhouse, Lever), filtering them, semantically ranking them using local embeddings, and scoring matches against your CV with a local LLM (Ollama).

---

## Privacy & Network Activity Notice

Job Matcher is designed to keep your personal data and resume on your local device. To be completely transparent about network activity:

- **Local LLM Inference (Default)**: By default, CV parsing and job match scoring execute entirely locally through [Ollama](https://ollama.ai) (e.g. `qwen2.5:3b`). No CV text, candidate profile data, or evaluation scores leave your machine.
- **Outbound HTTP Requests to Job Sources**: When fetching postings, the tool sends direct HTTP `GET` requests to official, publicly accessible ATS endpoints (e.g., `boards-api.greenhouse.io`, `api.lever.co`) for companies configured in your `config.yaml`.
- **One-Time Hugging Face Model Download**: On the first run, `sentence-transformers` automatically downloads the small embedding model (such as `all-MiniLM-L6-v2`, ~80 MB) from Hugging Face Hub. Once downloaded, the model is cached locally on disk; all future embedding ranking passes run completely offline without contacting Hugging Face.
- **OpenRouter (Optional)**: If you explicitly configure the cloud-based OpenRouter backend in `config.yaml`, **your structured CV profile and job descriptions are transmitted over the internet to third-party model providers**.

---

## Important Notices & Compliance

### Terms of Service Compliance
> [!IMPORTANT]
> This tool accesses **only** official, public job board APIs and RSS endpoints. It **does not** scrape sites that forbid automated access (e.g., LinkedIn, Indeed).
> **Users are solely responsible for complying with each source's terms of service and acceptable use policies.** Please review the terms documentation located in each adapter folder (`src/adapters/<source>/TERMS.md`).

### Non-Affiliation & No-Warranty Disclaimer
- **Non-Affiliation**: Local Job Matcher is an independent open-source project. It is not affiliated with, endorsed by, sponsored by, or associated with Greenhouse Software, Inc., Lever, Inc., Ollama, Hugging Face, or any company whose public job board is accessed. All company names and trademarks are the property of their respective owners.
- **No Warranty**: This software is provided "as is", without warranty of any kind, express or implied, including but not limited to fitness for a particular purpose or non-infringement. In no event shall the authors or contributors be held liable for any claim, damages, or other liability arising from the use of this software.

---

## Prerequisites

Before running Job Matcher, ensure you have the following prerequisites installed:

### 1. Ollama (Local LLM Daemon)
1. Install Ollama by following instructions at [ollama.ai](https://ollama.ai):
   ```bash
   # Linux / macOS
   curl -fsSL https://ollama.com/install.sh | sh
   ```
2. Start the Ollama server:
   ```bash
   ollama serve
   ```
3. Pull the recommended default model (quantized `qwen2.5:3b`, ~1.9 GB):
   ```bash
   ollama pull qwen2.5:3b
   ```

### 2. Python Environment Setup
We recommend using [Mamba / Conda](https://github.com/conda-forge/miniforge) or Python 3.10+:

```bash
# Clone the repository
git clone https://github.com/your-username/jobmatcher.git
cd jobmatcher

# Using the recommended mamba environment:
mamba env create -f environment.yml || conda env create -f environment.yml  # if available
# Or activate your jobmatcher environment:
# mamba activate jobmatcher

# Install package in editable mode:
pip install -e .
```

### 3. Environment Variables (Optional)
If using optional external providers like OpenRouter, copy `.env.example` to `.env` and set your credentials:
```bash
cp .env.example .env
```

---

## Quickstart Guide

### 1. Initialize Configuration
Generate your initial `config.yaml`:
```bash
jobmatcher init
```
This creates `config.yaml` based on [config.example.yaml](config.example.yaml). Customize target company tokens, filters, and roles. You can also refer to [data/companies.yaml](data/companies.yaml) for example company slugs.

### 2. Extract Candidate Profile from CV
Extract your skills, experience, and target roles from your CV (`.pdf`, `.txt`, or `.md`):
```bash
# Preview extracted raw text:
jobmatcher extract-cv path/to/your_cv.pdf --show-text

# Generate editable profile.json:
jobmatcher extract-cv path/to/your_cv.pdf
```
Review and refine `profile.json`. The matching pipeline evaluates candidate alignment against this JSON profile, never the raw PDF.

### 3. Verify Models and Sources
```bash
# Check installed Ollama models and verify configuration:
jobmatcher list-models

# List supported ATS adapters and check TERMS status:
jobmatcher list-sources
```

### 4. Run the Job Matcher Pipeline
```bash
# Run full pipeline:
jobmatcher run

# Useful options:
jobmatcher run --days 7              # Only evaluate jobs posted in the last 7 days
jobmatcher run --top 25              # Rank top 25 semantic matches with the LLM
jobmatcher run --dry-run             # Fetch, filter & rank without running LLM scoring
jobmatcher run --no-cache            # Bypass SQLite cache for HTTP & scores
jobmatcher run --verbose             # Enable detailed debug logging
```

Results are saved to a formatted Markdown report in `output/jobs-<timestamp>.md`.

---

## Architecture & Pipeline

```text
[Adapters: Greenhouse, Lever]
            ↓
  [Common Schema Normalization]
            ↓
    [Hard Filters & Dedupe]       (Age <= N days, Remote/Location, Negative Keywords)
            ↓
    [Semantic Ranker]             (sentence-transformers all-MiniLM-L6-v2, top 20-50)
            ↓
     [Local LLM Scorer]           (Ollama JSON schema, strict skill text verification)
            ↓
    [Deterministic Scoring]       (Computed in code, sorted descending)
            ↓
      [Markdown Report]           (output/jobs-<timestamp>.md)
```

---

## Limitations

- **Public ATS Boards Only**: Does not search or scrape closed sites or platforms prohibiting automated bots (e.g. LinkedIn, Indeed). Only organizations using public Greenhouse or Lever boards are currently supported.
- **Model Capacity & Quantization**: Recommended 3B models (`qwen2.5:3b`) operate within 8 GB RAM constraints. While accurate for structured extraction and skill verification, small models may occasionally misinterpret highly nuanced domain-specific job requirements compared to larger foundation models.
- **CV Formatting**: Complex multi-column or image-heavy PDFs may require manual adjustments in `profile.json` after running `extract-cv`.
- **ATS Rate Limits**: Public endpoints enforce per-IP rate limits (e.g., Lever allows ~10 requests/minute). Fetching from dozens of companies simultaneously may cause brief pacing delays.

---

## Development & Testing

Run the full offline test suite:
```bash
mamba run -n jobmatcher env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest
```

For guidelines on adding new ATS adapters, schemas, and test fixtures, see [CONTRIBUTING.md](CONTRIBUTING.md).

---

## License

This project is licensed under the terms described in [LICENSE](LICENSE).
