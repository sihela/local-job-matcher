# Contributing to Local Job Matcher

Thanks for your interest in improving Local Job Matcher! This guide explains how to add a job source adapter, the rules adapters must follow, and how to run the tests.

By contributing, you agree that your contribution is released under the project's MIT License.

---

## Documentation

Before making changes, review the relevant documentation in `docs/`:

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — pipeline stages, schemas, score computation, and SQLite tables.
- [docs/CONFIGURATION.md](docs/CONFIGURATION.md) — every `config.yaml` key, defaults, and cache-key behavior.
- [docs/MODELS.md](docs/MODELS.md) — per-step model selection, hardware notes, OpenRouter setup, and benchmark log.
- [docs/BENCHMARK.md](docs/BENCHMARK.md) — synthetic benchmark usage, report structure, warnings, and sidecar schema.
- [docs/SOURCES.md](docs/SOURCES.md) — supported job sources and normalization details.
- [docs/TERMS_TEMPLATE.md](docs/TERMS_TEMPLATE.md) — template for documenting a new job source's terms of service.

If you change a config key, CLI command, or the score computation, update the matching file in docs/ in the same pull request.

---

## Architecture Overview

1. **Adapters (`src/adapters/<source>/`)**: fetch public job listings and normalize them to a common schema.
2. **Hard filters (`src/pipeline/filters.py`)**: age, location/remote, keywords, dedupe.
3. **Semantic ranker (`src/pipeline/ranker.py`)**: local sentence embeddings (`sentence-transformers`).
4. **LLM scorer (`src/llm/`)**: scores top candidates against `profile.json` using Ollama (or optionally OpenRouter), with per-step config inheritance, streaming timeouts, and model lifecycle management.
5. **Report (`src/report/`)**: Markdown output.

When the profile schema (`CVProfile`) changes, `examples/profile.example.json` must be updated in the same pull request. For full architecture details, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Adding a Job Source Adapter

### Rules
- **Official public sources only.** Use official public APIs or feeds meant for third-party reading. Never add scrapers for sites that prohibit automated access (for example LinkedIn, Indeed).
- **No LLM decision-making.** Adapters are plain Python. The model never picks endpoints, fields or URLs.
- **Be polite.** Use the shared helpers in `src/adapters/http.py` (retries with backoff, slug validation, caching, throttling) instead of writing your own HTTP loop. Never use random or guessed slugs, and never brute-force them.
- **Never hardcode personal data** or API keys.

### File structure
```text
src/adapters/example_source/
├── __init__.py
├── adapter.py
└── TERMS.md

tests/fixtures/
└── example_source_sample.json     # synthetic data only
```

### Interface
Subclass [`BaseAdapter`](src/adapters/base.py) and implement:
- `fetch(config) -> List[Dict[str, Any]]`: returns raw items.
- `normalize(raw) -> Dict[str, Any]`: maps one raw item to the common schema.

Wire the new adapter in the same way the Greenhouse and Lever adapters are wired (config section, `run`, `list-sources`).

### Common job schema
```python
{
    "id": str,                 # "<source>:<slug>:<raw_id>", unique across sources, e.g. "lever:examplecorp:abc-123"
    "title": str,
    "company": str,            # display name if the source provides one, else the slug
    "location": str | None,    # None if unknown
    "remote": bool | None,     # True remote, False on-site, None unknown or hybrid
    "description": str,        # plain text (strip HTML with clean_html)
    "url": str,                # link to the original posting
    "posted_at": str | None,   # ISO 8601, UTC, or None
    "source": str,             # adapter name
    # optional:
    "date_kind": str | None,   # "published", "created" or "updated"; None if unknown
    "department": str | None,
}
```
Notes:
- Use `clean_html(text, escaped=...)`. Some sources return entity-escaped HTML (Greenhouse), others return real HTML (Lever). Check a real response and test it.
- If the source has no reliable posting date, return `posted_at=None` rather than guessing.

### Document terms (`TERMS.md`)
Copy [docs/TERMS_TEMPLATE.md](docs/TERMS_TEMPLATE.md) to `src/adapters/<source>/TERMS.md` and fill it in **only from the source's actual current documentation and terms**:
- Link the docs and terms you read, and the date you read them ("Last checked").
- If you can't verify something (rate limits, automated access, redistribution), write `unclear`. Never invent numbers or permissions.
- Make sure the file matches what the code does (throttle, retries, caching, User-Agent).
- Don't enable a new adapter by default until its TERMS.md is complete.

### Document the source in `docs/SOURCES.md`
Add a section for the new source to [docs/SOURCES.md](docs/SOURCES.md) using the same fields as the existing sources (`How to find a company's slug`, `Endpoint host`, `Dates`, `Location and remote`, `Descriptions`, `Known limitations`, `Terms notes`).

### Fixtures and tests
- **Fixtures must be synthetic.** Don't commit real job postings or real company text. Use an invented company (for example "Example Corp") and mirror the real response *structure*, including its quirks (escaped HTML, missing dates, empty locations). If you keep a real sample for yourself, put it in `tests/fixtures/local/`, which is git-ignored, and never depend on it in tests.
- Tests run **offline**. Use `httpx.MockTransport` and a fake `sleep`. Never call real servers.
- Cover: normalization of every field, date handling (including missing), remote detection, retries (429/5xx), 404 handling, malformed JSON (not cached), cache hit and `use_cache=False`, invalid slugs, and pagination if the source has it.

### Before Opening a Pull Request
- [ ] Adapter subclasses `BaseAdapter`, uses `src/adapters/http.py`, and is wired into config, `run`, and `list-sources`.
- [ ] `src/adapters/<source>/TERMS.md` is complete and includes a `Last checked` date.
- [ ] The source has a section in [docs/SOURCES.md](docs/SOURCES.md).
- [ ] Config key, CLI command, or score computation updates include matching edits in `docs/`.
- [ ] Synthetic fixture and offline tests are added, and the full offline test suite passes.

---

## Synthetic Benchmark Cases

Rules for adding or editing cases in [benchmarks/](benchmarks/README.md):
- **Synthetic only:** Invent fictional company names (e.g., `Example Labs`, `Sample Systems`) and use `https://example.com/jobs/<n>` URLs. Never copy real postings, emails, phone numbers, real company names, or any slug listed in `data/companies.yaml`.
- **Paired ground truth:** Every posting in `benchmarks/jobs.yaml` must have a matching entry in `benchmarks/expected.yaml` (`label`, `traits`, `must_not_match_skills`, `split`, `notes`).
- **Keep splits balanced:** Maintain a similar `good` / `maybe` / `bad` mix across both `dev` and `final`. Treat `final` as held out.
- **Pinned benchmark profile:** Keep `benchmarks/profile.benchmark.json` pinned independently from later edits to `examples/profile.example.json` so historical benchmark runs remain comparable.

---

## Running Tests

```bash
pip install -e ".[dev]"
mamba run -n jobmatcher pytest
# strict offline check:
mamba run -n jobmatcher env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest
```
