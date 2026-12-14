# Changelog

All notable changes to Local Job Matcher are summarized from repository tags and commit history. Where a commit subject did not detail exact file scope, the entry is marked `unverified`.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [Unreleased]

---

## [0.2.0] - 2026-12-14

### Added
- Blind human job labeling (`jobmatcher label`) and side-by-side real-job model comparison (`jobmatcher compare-models`).
- Synthetic offline model benchmark (`jobmatcher benchmark`) with pinned fictional profile, `dev`/`final` splits, `clean`/`messy`/`:buried` variants, `code only (no model)` baseline, deterministic warnings, collapsible diagnostics, and JSON sidecar (`schema_version: 1`).
- Three-stage deal-breaker quote verification (`scoring.deal_breaker_checks`: `verbatim`, anchor-scoped same-clause `negation`, and `profile_overlap` with `coverage >= 0.5` and `scoring.generic_terms`), `Deal-breaker flag audit` report section, and `Flag legit` column.
- Calibration thresholds on `model_score` (`benchmark.good_jobs_min_average`, `benchmark.good_job_floor`), calibration warnings, and per-variant label averages in the benchmark summary table.
- Pre-run static-prefix warm-up (`llm.warmup_timeout_seconds`, `num_predict=1`), warm-up token/cold-rate/prefix-reuse/variant timing diagnostics, safety-limit field counts, and `--evidence-first` / `--no-evidence-first` benchmark toggle.
- Benchmark and speed diagnostics including integrated prompt prefix-reuse probing in `jobmatcher check-speed`, time split breakdowns, steady-state seconds per job, and `--experiment explanations-off`.
- Restructured documentation (`docs/ARCHITECTURE.md`, `docs/CONFIGURATION.md`, `docs/MODELS.md`, `docs/BENCHMARK.md`, `CHANGELOG.md`) and offline documentation check tests (`tests/test_docs_checks.py`).

### Changed
- Consolidated benchmark diagnostics into the standard report and simplified the `jobmatcher benchmark` CLI flags (`--models`, `--split`, `--variants`, `--timeout`, `--no-cache`, `--yes`, `--experiment`, `--evidence-first`).
- Judged non-`deal_breaker` trap cases using `uncapped_score` (without `deal_breaker_cap`) and reported both `model_score` and `Without Deal-Breaker Cap` in `Trap Cases`.
- Clarified deal-breaker wording convention across schemas, prompt instructions, and examples (thing to avoid rather than negative rule).
- Synced `__version__` and `DEFAULT_USER_AGENT` from package metadata (`pyproject.toml`).

---

## [0.1.2] - 2026-12-06

### Fixed
- CI workflow fix (`unverified`: details not expanded in commit subject `fix CI`).

---

## [0.1.1] - 2026-12-06

### Added
- Conda/Mamba environment specification in [environment.yml](environment.yml).

---

## [0.1.0] - 2026-12-06

### Added
- Initial multi-phase implementation (`unverified`: commits `Complete phase 1 and 2` through `Complete Phase 5`, plus `Analyze Publishing Readiness`), including CV extraction, Greenhouse and Lever adapters, hard filters, local embedding ranker, Ollama/OpenRouter LLM scoring, SQLite caching, and Markdown reporting.
- Per-step LLM configuration inheritance (`llm.default` and `llm.steps`), streaming idle/total timeouts, model lifecycle unloading, and `compare-models` initial support.
- Supported sources guide ([docs/SOURCES.md](docs/SOURCES.md)), adapter `TERMS.md` updates (Greenhouse and Lever), contribution guidelines ([CONTRIBUTING.md](CONTRIBUTING.md)), and MIT License ([LICENSE](LICENSE)).

### Changed
- Renamed legacy `ats` configuration naming to `sources`.
- Updated repository README, publishing configuration, and adapter hardening for Greenhouse and Lever.
- Updated repository owner and project name metadata (`unverified`: commit subject `update username and name`).

### Fixed
- Configuration settings propagation and cache key behavior (`settings_hash` / `prompt_version` / `job_text_hash`).

### Removed
- Duplicate configuration template file.
