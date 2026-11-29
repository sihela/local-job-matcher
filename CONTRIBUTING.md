# Contributing to Job Matcher

Thank you for your interest in improving Job Matcher! This guide explains how to add new job source adapters, adhere to coding standards, and run tests.

---

## Architecture Overview

Job Matcher processes job postings through a deterministic pipeline:
1. **Adapters (`src/adapters/<source>/`)**: Fetch public job listings and normalize them to a common dictionary schema.
2. **Hard Filters (`src/pipeline/filters.py`)**: Apply age, location/remote, keyword, and deduplication filters.
3. **Semantic Ranker (`src/pipeline/ranker.py`)**: Rank filtered listings locally using sentence embeddings (`sentence-transformers`).
4. **LLM Scorer (`src/llm/`)**: Evaluate top candidate matches against structured profile JSON using Ollama (or optionally OpenRouter).
5. **Report (`src/report/`)**: Render results into a Markdown report.

---

## How to Add a New Job Source Adapter

Each job source has its own self-contained subpackage under `src/adapters/<source_name>/`.

### 1. Requirements & Rules
- **Official Public Sources Only**: Only use official public APIs or RSS feeds. Never add scrapers for services that prohibit automated access (e.g., LinkedIn, Indeed).
- **No LLM Decision-Making**: Adapters must be coded explicitly in Python. Never rely on an LLM to guess endpoints, fields, or URLs.
- **Polite Crawling**: Respect rate limits, include delays between requests, set a descriptive `User-Agent`, and utilize the SQLite cache to prevent redundant HTTP requests.

### 2. File Structure

When adding an adapter for a source named `example_source`, create the following files:
```text
src/adapters/example_source/
├── __init__.py
├── adapter.py
└── TERMS.md

tests/sample_data/
└── example_source_sample.json
```

### 3. Implement the Adapter Interface

Subclass [`BaseAdapter`](file:///home/sihela/Documents/Personal%20Projects/Job%20Matcher/src/adapters/base.py) or implement the interface:
- `fetch(config: AppConfig) -> List[Dict[str, Any]]`: Fetches raw listings from the source endpoint.
- `normalize(raw: Dict[str, Any]) -> Dict[str, Any]`: Maps raw listing data to the common job schema.

#### Common Job Schema
Your `normalize()` method must return a dictionary matching this schema:
```python
{
    "id": str,               # Unique ID within the source (e.g. "lever-12345")
    "title": str,            # Job title (e.g. "Senior Python Engineer")
    "company": str,          # Company name
    "location": str,         # Location string or "Unknown" / "Remote"
    "remote": bool | None,   # True if remote, False if on-site, None if unknown
    "description": str,      # Job description text or HTML
    "url": str,              # Direct URL to the job listing
    "posted_at": str | None, # ISO 8601 formatted datetime string (e.g. "2026-03-01T12:00:00Z")
    "source": str,           # Adapter source identifier (e.g. "example_source")
}
```

### 4. Document Terms of Service (`TERMS.md`)

Copy [docs/TERMS_TEMPLATE.md](file:///home/sihela/Documents/Personal%20Projects/Job%20Matcher/docs/TERMS_TEMPLATE.md) into `src/adapters/<source_name>/TERMS.md` and complete all sections:
- Link to official documentation and terms of service.
- Document known rate limits and headers.
- Any unverified or unconfirmed detail must be explicitly marked as `"unclear"`.
- Include a `"Last checked: YYYY-MM-DD"` timestamp.

### 5. Add Sample Fixtures and Tests

1. Save a sample API or RSS response in `tests/sample_data/<source_name>_sample.json`.
2. Add unit tests in `tests/test_adapters.py`:
   - Test normalization with the fixture data to verify all schema fields are mapped properly.
   - Test date parsing, remote status detection, and edge cases.
   - Mock HTTP requests to ensure tests run offline without network access.

---

## Running Tests

Tests are run using `pytest` inside the `jobmatcher` environment. All tests must pass completely offline:

```bash
# Run pytest via mamba
mamba run -n jobmatcher pytest

# Or verify offline execution
mamba run -n jobmatcher env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest
```
