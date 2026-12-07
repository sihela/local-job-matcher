"""Track held-out `--split final` evaluations across prompt versions."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_FINAL_STATE_PATH = Path(".cache/benchmark_final_state.json")


def load_final_split_state(state_path: Path = DEFAULT_FINAL_STATE_PATH) -> Dict[str, Any]:
    """Load recorded `--split final` prompt_version history if present."""
    if not state_path.exists():
        return {"prompt_versions": [], "runs": []}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            versions = [str(v) for v in data.get("prompt_versions", []) if v]
            runs = list(data.get("runs", [])) if isinstance(data.get("runs"), list) else []
            return {"prompt_versions": versions, "runs": runs}
    except Exception:
        pass
    return {"prompt_versions": [], "runs": []}


def check_and_record_final_split(
    prompt_version: str,
    models: List[str],
    *,
    state_path: Path = DEFAULT_FINAL_STATE_PATH,
    now: Optional[datetime] = None,
) -> Optional[str]:
    """
    Check if `--split final` was previously evaluated under a different `prompt_version`,
    record the current evaluation locally in git-ignored `.cache/`, and return a warning
    string if a different prompt_version was seen earlier.
    """
    state = load_final_split_state(state_path)
    prior_versions: List[str] = state["prompt_versions"]
    different_prior = [v for v in prior_versions if v != prompt_version]

    warning_msg: Optional[str] = None
    if different_prior:
        prev_str = ", ".join(different_prior)
        warning_msg = (
            f"Warning: --split final was previously evaluated under prompt_version {prev_str} "
            f"(current: {prompt_version}). The final split is no longer strictly held out."
        )

    if prompt_version not in prior_versions:
        prior_versions.append(prompt_version)

    ts = (now or datetime.now(timezone.utc)).isoformat()
    runs: List[Dict[str, Any]] = state["runs"]
    runs.append(
        {
            "timestamp": ts,
            "prompt_version": prompt_version,
            "models": list(models),
        }
    )

    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(
        json.dumps({"prompt_versions": prior_versions, "runs": runs}, indent=2),
        encoding="utf-8",
    )
    return warning_msg
