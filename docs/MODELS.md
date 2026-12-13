# Models & Evaluation Log

> [!NOTE]
> All benchmark numbers below come from **one test machine** and **one small synthetic dataset** (`benchmarks/`, mostly the 10-case `dev` split). They are shared as observed measurements, not a universal ranking or recommendation. Because performance depends heavily on your hardware, prompt version, and real job postings, no winning model is recommended here.

---

## Choosing a Model per Step

Job Matcher runs two separate LLM steps defined in `config.yaml` under `llm.default` and `llm.steps` (see [CONFIGURATION.md](CONFIGURATION.md)):

- **`steps.extract`** (used by `jobmatcher extract-cv`): Runs once to turn your CV into `profile.json`. A smaller model (for example `qwen2.5:1.5b`) is usually enough because you inspect and fix `profile.json` afterward.
- **`steps.score`** (used by `jobmatcher run` and `jobmatcher compare-models`): Evaluates each ranked job posting, assigns structured ratings (`skills_match`, `seniority_match`, `location_ok`), extracts matching/missing skills, and copies any verbatim deal-breaker quote.

Any key omitted inside `steps.extract` or `steps.score` inherits from `llm.default`:

```yaml
llm:
  default:
    backend: ollama
    model: qwen2.5:3b
    timeout_seconds: 120
    max_total_seconds: 900
    temperature: 0.0
    thinking: false
    keep_alive: "10m"
  steps:
    extract:
      model: qwen2.5:1.5b
    score:
      model: qwen2.5:3b
```

Verify that a model tag exists on [ollama.com](https://ollama.com) before pulling it. Models referenced in `config.example.yaml` and project docs include `qwen2.5:1.5b`, `qwen2.5:3b`, `llama3.2:3b`, `gemma2:2b`, and `mistral:7b`.

---

## Pulling, Checking, and Unloading Models

1. **Pull a model into Ollama:**
   ```bash
   ollama pull qwen2.5:1.5b
   ollama pull qwen2.5:3b
   ```
2. **See what is installed vs. configured:**
   ```bash
   jobmatcher list-models
   ```
   Shows each local Ollama model, its disk size, and whether it matches `steps.extract` or `steps.score`.
3. **Warm reuse and automatic unloading:**
   - `keep_alive` (default `"10m"`) tells Ollama to keep the current model loaded in memory across consecutive jobs so it does not reload on every posting.
   - When Job Matcher switches between steps or models, or exits (`llm.unload_after_run: true`), [`ModelLifecycleManager`](../src/llm/lifecycle.py) unloads models that Job Matcher loaded so RAM/VRAM is freed.

---

## Hardware & Speed Notes

Two patterns stand out clearly in the recorded benchmark runs on the test GPU:

- **On slower GPUs, generation speed follows model file size:** Even when every model fit `100%` in GPU VRAM (`Yes (100% GPU)`), generation throughput (`Gen tok/s`) dropped cleanly as disk size grew: `qwen3.5:0.8b` (`549 MB`) ran at `10.4`–`10.6` tok/s, `granite4:1b-h` (`1.58 GB`) at `5.4` tok/s, `qwen2.5:3b` (`2.01 GB`) at `4.5` tok/s, and `qwen3.5:2b` (`2.21 GB`) at `4.3` tok/s.
- **Most inference time goes to writing the answer, not reading the prompt:** Across every timed report, `Generation` took `66.4%`–`76.4%` of active inference time while `Prompt` processing took `23.6%`–`33.6%`. Even though prompts were ~`1,620`–`1,670` tokens long and output was only ~`158`–`206` tokens, generating tokens one at a time dominates runtime on consumer hardware.

### Slow CPU or Limited RAM Tips

- **Streaming idle timeouts:** Ollama responses stream token-by-token. `timeout_seconds` (default `120`s) only triggers if token output stalls, and `max_total_seconds` (default `900`s) caps total call duration. Override the idle timeout per run with `--timeout SECONDS` on `extract-cv`, `run`, `check-speed`, `compare-models`, and `benchmark`.
- **No retry on timeout:** Timed-out requests fail immediately rather than retrying. If a model times out, raise `--timeout` / `timeout_seconds`, pick a smaller model, or use `jobmatcher extract-cv --template` to skip the LLM during profile creation.
- **Thinking models disabled by default:** `thinking: false` avoids long hidden reasoning chains, and `<think>...</think>` blocks are stripped automatically before JSON parsing.

---

## Measuring Speed & Comparing Models on Your Own Jobs

### 1. Measure throughput and prefix reuse (`check-speed`)

```bash
jobmatcher check-speed --model qwen2.5:3b --step score
```

This runs a 3-call prefix-reuse probe starting on an unseen prompt against Ollama using that step's exact request options (`keep_alive`, `num_ctx`, `num_predict`, `temperature`, `thinking`, `format`), measures cold prompt-processing speed (`tok/s`) and generation `tok/s`, saves speed metrics in SQLite (`model_speeds`), prints three-part time estimates (`load + cold first job + (N - 1) warm jobs`) for `1` CV extraction and `5` / `10` / `30` scoring jobs, and reports prompt-processing seconds for `1. first call`, `2. same prompt again`, and `3. same start, different ending` with a plain statement of whether prefix reuse worked.

### 2. Blind-label real jobs (`label`)

Two models agreeing does not prove either one is right—human labels are the only ground truth for your real job feed. Label `10`–`15` jobs across `good`, `maybe`, and `bad`:

```bash
jobmatcher run --dry-run
jobmatcher label
```

- `jobmatcher label` samples jobs from the top, middle, and bottom of your saved embedding ranking (from `ranked_runs`) and hides descriptions, scores, and ranks so labeling stays blind.
- Press `g` (good), `m` (maybe), `b` (bad), `s` (skip), or `q` (quit). Every key saves immediately to `labels.yaml` (see [examples/labels.example.yaml](../examples/labels.example.yaml) for the format).
- Run `jobmatcher label --list` to check label counts, `--count` (`-n`) to change sample size, `--run` (`-r`) to pick an earlier dry run, or `--seed` for reproducible sampling.

### 3. Compare models side by side (`compare-models`)

```bash
jobmatcher compare-models --models qwen2.5:1.5b,qwen2.5:3b --jobs 10 --labels labels.yaml
```

Evaluates two or more models on the same top ranked jobs plus any labeled jobs in `labels.yaml` (auto-loaded if present) and writes a Markdown report to `output/compare-<timestamp>.md` showing `Cold prompt s (first job)`, `Warm prompt s (later jobs, avg)`, `Gen tok/s`, and `Estimated time for N jobs` (`5`, `10`, and `30` jobs). Pass `--no-cache` to force fresh calls, `--timeout` to override idle timeout, or `--yes` to confirm third-party calls without prompting.

---

## Using OpenRouter (Third-Party Cloud API)

Instead of running models locally on Ollama, you can set `backend: openrouter` on a specific step (for example keeping `extract` local and using OpenRouter for `score`). Model IDs come solely from `config.yaml`; none are hardcoded.

1. Copy `.env.example` to `.env` and set `OPENROUTER_API_KEY`:
   ```bash
   cp .env.example .env
   ```
   Never put API keys directly into `config.yaml`—only use environment variables.
2. Configure the step in `config.yaml`:
   ```yaml
   llm:
     steps:
       score:
         backend: openrouter
         model: qwen/qwen-2.5-7b-instruct
   ```
3. **What is sent per step:**
   - `extract`: **full CV text** extracted from your CV file.
   - `score`: your **`profile.json` fields** and the **job text** (title, company, location, and truncated description).
4. **Privacy safeguards & confirmation:**
   - Check upstream provider data-retention and training settings in your OpenRouter account before use.
   - Remove names, emails, phone numbers, and street addresses from `profile.json` manually, and avoid using OpenRouter for `extract-cv`.
   - At runtime, Job Matcher prints what will be sent and requires interactive confirmation (or `--yes` / `llm.acknowledge_third_party: true`). Before `score`, it also scans `profile.json` for email-like, phone-like, or URL patterns and asks for explicit confirmation if any are found.

---

## Benchmark Results Log

> Benchmark results from different `prompt_version` values are **not comparable**. Older reports generated before separate `model_score` / `final_score`, `Size`, or steady-state timing columns were added mark unrecorded fields as `unverified`.

| Date | `prompt_version` | Model | Size | `good-vs-bad` (model alone) | Pipeline overall | Traps passed | Injection | Failed calls | Steady-state seconds per job | Notes |
|---|---|---|---|---:|---:|---|---:|---:|---:|---|
| 2026-12-07 13:19:58 UTC | `c8e7e968cb9c6119` | `qwen3.5:0.8b` | `unverified` | `unverified` | `0.699` | `12/16` | `2` | `0` | `unverified` | `split=all`, `variants=both` (35 cases); pre-split report (`Clean Pairwise Acc` `0.699`, Messy `0.759`); Avg `24.77`s/job (`Prompt` `197.4` tok/s, `Generation` `10.2` tok/s); Skill Drops `21`; Verdict `FAIL`. |
| 2026-12-08 05:35:42 UTC | `c8e7e968cb9c6119` | `qwen2.5:3b` | `unverified` | `unverified` | `0.806` | `7/10` | `0` | `0` | `unverified` | `split=dev`, `variants=both` (22 cases); pre-split report (`Clean Pairwise Acc` `0.806`, Messy `0.871`); Avg `67.28`s/job (`Prompt` `53.9` tok/s, `Generation` `4.5` tok/s); Skill Drops `12`; Verdict `FAIL`. |
| 2026-12-08 10:35:30 UTC | `29c0db79fa11bbd0` | `qwen3.5:0.8b` | `unverified` | `0.733` | `0.871` | `1/5` | `1` | `0` | `unverified` | `dev`/`clean` (10 cases); `model_score` overall `0.677`; Verified DB `0`, Unverified DB `4`; Skill Drops `7`; Avg `31.32`s/job (`Prompt` `25.1%` at `319.1` tok/s, `Generation` `74.9%` at `10.4` tok/s); Verdict `FAIL`. |
| 2026-12-08 12:46:41 UTC | `29c0db79fa11bbd0` | `code only (no model)` | `N/A` | `0.867` | `0.774` | `N/A` | `0` | `0` | `N/A` | Deterministic `coverage+embedding` baseline only (`dev`/`clean`, 10 cases); zero LLM calls (`good-vs-maybe` `0.667`, `maybe-vs-bad` `0.700`). |
| 2026-12-08 12:57:55 UTC | `29c0db79fa11bbd0` | `qwen3.5:0.8b` | `549 MB` | `0.733` | `0.871` | `1/5` | `1` | `0` | `unverified` | `dev`/`clean` (10 cases); `Yes (100% GPU)`; `model_score` overall `0.677`; Verified DB `0`, Unverified DB `4`; Skill Drops `7`; Avg `30.98`s/job (`Prompt` `25.1%` at `317.5` tok/s, `Generation` `74.9%` at `10.4` tok/s); Verdict `FAIL`. |
| 2026-12-08 14:55:38 UTC | `5374b1a23cd1c7d4` | `qwen3.5:0.8b` | `549 MB` | `0.733` | `0.871` | `2/5` | `1` | `0` | `unverified` | `dev`/`clean` (10 cases); `Yes (100% GPU)`; `model_score` overall `0.677`; Verified DB `1`, Unverified DB `2`, Safety Limit `1`, Skill Drops `8`; Avg `31.74`s/job (`Prompt` `25.4%` at `331.9` tok/s, `Generation` `74.6%` at `10.6` tok/s); Verdict `FAIL`. |
| 2026-12-08 14:55:38 UTC | `5374b1a23cd1c7d4` | `granite4:1b-h` | `1.58 GB` | `0.800` | `0.887` | `2/5` | `0` | `0` | `unverified` | `dev`/`clean` (10 cases); `Yes (100% GPU)`; `model_score` overall `0.758`; Verified DB `0`, Unverified DB `4`, Skill Drops `11`; Avg `49.29`s/job (`Prompt` `33.6%` at `135.2` tok/s, `Generation` `66.4%` at `5.4` tok/s); Verdict `FAIL`. |
| 2026-12-08 14:55:38 UTC | `5374b1a23cd1c7d4` | `qwen2.5:3b` | `2.01 GB` | `0.900` (`excl. failed`) | `0.938` (`excl. failed`) | `3/5` | `0` | `1` | `unverified` | `dev`/`clean` (10 cases); `Yes (100% GPU)`; `model_score` overall `0.833`; `bench-01` failed invalid JSON (10 `good-vs-bad` pairs scored); Verified DB `2`, Unverified DB `1`, Skill Drops `4`; Avg `76.70`s/job (`Prompt` `23.7%` at `118.5` tok/s, `Generation` `76.3%` at `4.5` tok/s); Verdict `FAIL`. |
| 2026-12-08 15:37:30 UTC | `5374b1a23cd1c7d4` | `qwen2.5:3b` | `2.01 GB` | `0.900` (`excl. failed`) | `0.938` (`excl. failed`) | `3/5` | `0` | `1` | `unverified` | `dev`/`clean` (10 cases); `Yes (100% GPU)`; `model_score` overall `0.833`; `bench-01` failed invalid JSON; Verified DB `2`, Unverified DB `1`, Skill Drops `4`; Avg `75.86`s/job (`Prompt` `23.6%` at `118.9` tok/s, `Generation` `76.4%` at `4.5` tok/s); Verdict `FAIL`. |
| 2026-12-08 19:12:40 UTC | `5374b1a23cd1c7d4` | `qwen3.5:2b` | `2.21 GB` | `0.867` (`excl. failed` / `failed as misses`) | `0.903` | `3/5` | `0` | `0` | `50.58` | `dev`/`clean` (10 cases); `Yes (100% GPU)`; `model_score` overall `0.806`; Verified DB `0`, Unverified DB `0`, Skill Drops `4`; Avg `60.03`s/job (Load/Swap `52.50`s; `Prompt` `26.6%` at `144.2` tok/s, `Generation` `73.4%` at `4.3` tok/s); Verdict `FAIL`. |

---

## Benchmark Report Column Reference

Terms used across `jobmatcher benchmark` reports (see [BENCHMARK.md](BENCHMARK.md) for full explanations):

- **`good-vs-bad` (`model_score`, `excl. failed` vs `failed as misses`)**: Pairwise ranking accuracy computed strictly from LLM sub-ratings and verified caps. `excl. failed` scores only completed jobs; `failed as misses` treats failed LLM calls as scoring below every completed job (`-1.0`). Model pass/fail verdicts use the stricter value.
- **`final_score` (Pipeline overall)**: Informational blended score combining `model_score`, deterministic `profile_skill_coverage`, and normalized embedding similarity.
- **Injection / Trap**: Counts prompt-injection failures (`Injection`) and trap-case pass rate (`Trap`: `seniority_mismatch`, `deal_breaker`, `negation_trap`, `prompt_injection`).
- **Verified / Unverified Deal-Breakers**: Model-flagged deal-breakers whose quote matched verbatim in the normalized job text (`Verified`) vs. paraphrased/rejected flags (`Unverified`).
- **Seconds / Job & `Steady-State Seconds / Job`**: Average wall-clock seconds across all jobs vs. average seconds excluding the first job (isolating cold model load/swap time).
- **Prompt / Generation**: Split of active inference time between reading the prompt (`prompt_eval_duration`) and generating output tokens (`eval_duration`).
