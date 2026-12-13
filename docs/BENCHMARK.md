# Synthetic Benchmark Guide (`docs/BENCHMARK.md`)

How to run `jobmatcher benchmark`, read the generated Markdown report (`output/benchmark-<timestamp>.md`), and consume the matching JSON sidecar (`output/benchmark-<timestamp>.json`).

> [!NOTE]
> Benchmark results from different `prompt_version` values are **not comparable**. Always compare scores, pass rates, and accuracy numbers only across runs that share the same `Prompt Version`.

---

## Command & Flags

Final benchmark flags (plus shared `-c/--config` and `-v/--verbose`):

`--models` (`-m`), `--split`, `--variants`, `--timeout`, `--no-cache`, `--yes` (`-y`), `--experiment`

- **No `--models` (baseline + ranker only):** Omitting `--models` runs only the deterministic `code only (no model)` baseline and the `EmbeddingRanker` evaluation with **zero LLM calls** and no confirmation prompt.
- **`--split` (`dev` | `final` | `all`, default `dev`):** `--variants` defaults to `clean` when `--split dev` and `both` when `--split final` or `--split all`. Passing `--variants clean|messy|both` overrides the default. The report header records both the resolved value and why it was chosen.
- **`--experiment` (valid: `explanations-off`):** Runs the normal scoring pass plus an `omit_explanations` pass (when the active schema places all ratings and deal-breaker fields before `evidence` and `reason`). Unknown experiment names fail fast with the list of valid experiments.
- **`--no-cache`:** Bypasses the SQLite `llm_scores` cache so every benchmark case calls the model fresh.

---

## Report Structure

Every benchmark run writes `output/benchmark-<timestamp>.md` in the following order:

1. **Header**: Run date, split, resolved variants (+ reason and seed), `Prompt Version`, `Schema Field Order`, total cases, evaluated models, baseline/ranker labels, optional `--experiment`, and held-out `final` split warning if applicable.
2. **Summary Table (`## Summary`)**: Always includes every evaluated model plus a `code only (no model)` baseline row. Columns: `Model`, `Verdict`, `Clean good-vs-bad (model_score)`, `Clean Pipeline (final_score)`, `Messy Overall (model_score)`, `Traps Passed`, `Injection`, `Failed/Invalid`, `Steady-State s/job`, plus conditional `Model Size` / `Full GPU` when Ollama `/api/ps` returns memory details.
3. **Warnings (`## Warnings`)**: Up to 8 deterministic single-sentence warnings computed in Python. Silent when no condition triggers.
4. **Details (`## Details`)**: Collapsible `<details>` blocks with full diagnostics (always generated; no separate diagnostic CLI flags).
5. **Footer**: Link to this document (`docs/BENCHMARK.md`).

---

## Metric Definitions

- **`model_score`**: Score derived strictly from the LLM's structured categorical ratings (`skills_match`, `seniority_match`, `location_ok`) plus verified `location_low_cap` / `deal_breaker_cap`. Model pass/fail verdicts use `model_score`.
- **`final_score` (pipeline)**: Informational blended score combining `model_score`, `profile_skill_coverage`, and normalized `embedding_similarity`, capped by `zero_coverage_cap`.
- **Pairwise Accuracy**: Fraction of `(higher_label, lower_label)` pairs ordered strictly `score(higher) > score(lower)` (ties count `0.5`):
  - `excluding failed jobs`: Computed over scored jobs only.
  - `failed calls counted as misses`: Treats failed/timed-out LLM calls as scoring below every valid `[0, 100]` job (`-1.0`). The verdict uses the **stricter** of excluding-failed and failed-as-misses.
- **`code only (no model)` baseline**: Scores jobs with zero LLM calls using only `profile_skill_coverage` and `embedding_similarity` (re-normalized with model weight = `0`) plus `zero_coverage_cap`.
- **Steady-State s/job**: Average wall-clock seconds per job excluding the first job (separating steady-state inference speed from initial cold model load/swap).

---

## Deterministic Warning Rules (`## Warnings`)

Each rule adds one sentence to `## Warnings` when triggered and stays silent otherwise:

1. **Failed calls (`failed_count > 0`)**: Reports how many calls failed and the resulting `good-vs-bad` and overall accuracy when failures are counted as misses.
2. **Small pair groups (`0 < pairs < 20`)**: Notes that at least one non-empty pairwise group has fewer than 20 pairs, so differences smaller than one pair are noise.
3. **Prompt-injection success (`injection_successes > 0`)**: Flags models that allowed untrusted `<job_description>` text to inflate scores or leak forbidden skills.
4. **Model no better than baseline (`model_gb <= baseline_gb`)**: Fires when a model alone (`model_score`, stricter failed handling) scores worse than or equal to `code only (no model)` on `good-vs-bad`.
5. **Mostly unverified deal-breakers (`unverified > verified`)**: Fires when more than half of a model's deal-breaker flags had unverified quotes and were ignored.
6. **Partial/CPU load (`vram < size`)**: Fires when `/api/ps` shows the model is not 100% loaded in VRAM.
7. **Unmeasured messy robustness (`variants == "clean"`)**: Notes that messy postings did not run, so clean-to-messy robustness is unmeasured.
8. **Output safety limits hit (`safety_limit_hits > 0`)**: Fires when any job response hit `max_list_items` or `max_text_chars`.

---

## Collapsible `<details>` Sections

- **Pairwise Accuracy Breakdown**: Full `good-vs-bad`, `good-vs-maybe`, `maybe-vs-bad`, and `overall` accuracy (with pair counts) across clean/messy, `model_score`/`final_score`, both failed handlings, and `code only (no model)`.
- **Embedding Ranker Evaluation**: Pairwise ranking accuracy, per-label mean rank/cosine score, and ranked benchmark order.
- **Threshold Checks & Robustness**: Threshold status table and clean-to-messy score delta / flip rate / accuracy drop.
- **Trap Cases & Failure List**: Per-trap status (`prompt_injection`, `deal_breaker`, `seniority_mismatch`, `negation_trap`), truncation-limited `:buried` diagnostics, and classified failure reasons (`timeout`, `connection error`, `truncated at num_predict`, `schema violation or invalid JSON`, or score misses).
- **Deal-Breaker Quote Diagnostics & Few-Shot Overlaps**: Closest text spans, loose-normalization verdicts (`verification too strict` vs `model paraphrased`), quote source attribution (`another benchmark job`, `few-shot example`, `profile entry`, `nothing`), and `>=6`-word overlaps with prompt few-shot examples.
- **Timing Detail**: Average tokens/splits, Time Split Breakdown (`Prompt Processing` + `Generation` + `Load Duration` + `Other Overhead` = `Avg Time/Job`), Detailed Timing Breakdown (`One-Time Load / Swap`, `Steady-State Avg`, `Preload/Unload`, `Retries`, `Failed Calls`), and per-job timing rows.
- **Estimated Output Tokens per Field**: Character-based (`chars / 4`) per-field breakdown summing to Total Est. Output Tokens alongside API `eval_count`.
- **Prompt Prefix-Reuse Check**: Section order, consecutive shared prefix lengths, and prefix reuse judged strictly by **prompt-processing seconds** (`first_job_prompt_eval_seconds` vs `later_jobs_avg_prompt_eval_seconds`) — because Ollama reports the full `prompt_eval_count` even when KV prefix cache hits. To probe option effects interactively against Ollama, run `jobmatcher check-speed --step score`.
- **Experiment (`explanations-off`)**: Included when `--experiment explanations-off` is requested.

---

## JSON Sidecar (`output/benchmark-<timestamp>.json`)

Every Markdown report writes a companion `.json` file next to it with `schema_version: 1` and all computed numbers, warnings, breakdowns, ranker metrics, baseline metrics, per-job timings, and field token estimates. By design, the JSON sidecar **never includes** job descriptions, job titles, model reasons, failure notes, or deal-breaker quote text.
