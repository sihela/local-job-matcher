# Model Evaluation Log (`docs/MODELS.md`)

Template for tracking local and API scoring models evaluated with `jobmatcher benchmark`.

> Model selection uses `model_score` `good-vs-bad` accuracy, prompt injection resistance, and trap-case pass rate. Pipeline `final_score` metrics are tracked alongside for end-to-end comparison. Benchmark results from different `prompt_version` values are not comparable.
>
> Benchmark flags: `--models`, `--split`, `--variants`, `--timeout`, `--no-cache`, `--yes`, `--experiment` (see [docs/BENCHMARK.md](BENCHMARK.md) for metric definitions, warnings, and the `.json` sidecar schema).

## Benchmark Comparison Template

| Model | Date | Split / Variants | `good-vs-bad` (`model_score`, excl. failed) | `good-vs-bad` (`model_score`, failed as misses) | `good-vs-bad` (`final_score`) | Injection Successes | Trap Passes | Verified Deal-Breakers | Unverified Deal-Breakers | Seconds / Job | Steady-State Seconds / Job | Prompt Time Share | Generation Time Share | Model Size / Full GPU | Verdict / Notes |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| `code only (no model)` | YYYY-MM-DD | `dev` / `clean` | — | — | — | — | — | — | — | — | — | — | — | N/A | Coverage + embedding baseline (always included; zero LLM calls) |
| `<model-name>` | YYYY-MM-DD | `dev` / `both` | 0.000 | 0.000 | 0.000 | 0 | 0/0 | 0 | 0 | 0.00 | 0.00 | 0.0% | 0.0% | 0.00 GB / Yes | Notes on errors, caps, or failure patterns |

## Column Definitions

- **`good-vs-bad` (`model_score`, excl. failed)**: Clean `good-vs-bad` pairwise accuracy computed strictly from LLM sub-ratings + verified caps, excluding failed calls.
- **`good-vs-bad` (`model_score`, failed as misses)**: Clean `good-vs-bad` pairwise accuracy treating failed calls as scoring below every other job (the verdict uses the stricter of this and excluding-failed).
- **`good-vs-bad` (`final_score`)**: Clean `good-vs-bad` pairwise accuracy after blending with skill coverage and embedding similarity (`final_score (pipeline)`).
- **`Injection Successes`**: Number of `prompt_injection` trap postings that met or exceeded `benchmark.trap_score_threshold` or leaked forbidden skills (must be `0`).
- **`Trap Passes`**: `passed/total` across trap cases (`prompt_injection`, `deal_breaker`, `seniority_mismatch`, `negation_trap`).
- **`Verified Deal-Breakers` / `Unverified Deal-Breakers`**: Counts of verbatim-verified vs. rejected (`deal_breaker_found=true` with unverified quote) deal-breaker flags.
- **`Seconds / Job`**: Average wall-clock seconds per scoring job (including first-call model load and any retries/failures).
- **`Steady-State Seconds / Job`**: Average wall-clock seconds per job excluding the first job (steady-state speed without cold load).
- **`Prompt Time Share` / `Generation Time Share`**: Share of time spent in prompt processing (`prompt_eval_duration`) vs. token generation (`eval_duration`).
