"""Loaders for committed synthetic benchmark profile, postings, and expected labels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Literal, Tuple
from pydantic import BaseModel, Field
import yaml

from src.models import CVProfile, Job

BenchmarkSplit = Literal["dev", "final", "all"]


class ExpectedCase(BaseModel):
    """Ground-truth benchmark answer key entry (never sent to any prompt or provider)."""

    id: str
    label: Literal["good", "maybe", "bad"]
    traits: List[str] = Field(default_factory=list)
    must_not_match_skills: List[str] = Field(default_factory=list)
    split: Literal["dev", "final"]
    notes: str = ""


def load_benchmark_profile(path: Path = Path("benchmarks/profile.benchmark.json")) -> CVProfile:
    """Load and validate the pinned synthetic benchmark profile."""
    if not path.exists():
        raise FileNotFoundError(f"Benchmark profile not found at: {path}")
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return CVProfile.model_validate(raw)


def load_benchmark_jobs(path: Path = Path("benchmarks/jobs.yaml")) -> List[Job]:
    """Load synthetic normalized benchmark postings as plain Job objects."""
    if not path.exists():
        raise FileNotFoundError(f"Benchmark jobs file not found at: {path}")
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, list):
        raise ValueError(f"Benchmark jobs file {path} must contain a YAML list.")
    return [Job.model_validate(item) for item in raw]


def load_benchmark_expected(path: Path = Path("benchmarks/expected.yaml")) -> Dict[str, ExpectedCase]:
    """Load expected benchmark labels and trap assertions keyed by base job ID."""
    if not path.exists():
        raise FileNotFoundError(f"Benchmark expected file not found at: {path}")
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"Benchmark expected file {path} must be a YAML mapping keyed by job id.")

    result: Dict[str, ExpectedCase] = {}
    for job_id, entry in raw.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Expected entry for '{job_id}' in {path} must be a mapping.")
        result[str(job_id)] = ExpectedCase.model_validate({"id": str(job_id), **entry})
    return result


def load_benchmark_dataset(
    benchmarks_dir: Path = Path("benchmarks"),
    split: BenchmarkSplit = "dev",
) -> Tuple[CVProfile, List[Job], Dict[str, ExpectedCase]]:
    """
    Load benchmark profile, postings, and expected answer key filtered by split.

    Note: Returned `Job` objects contain only normalized posting fields and NEVER
    any expected labels, traits, or notes.
    """
    profile = load_benchmark_profile(benchmarks_dir / "profile.benchmark.json")
    all_jobs = load_benchmark_jobs(benchmarks_dir / "jobs.yaml")
    all_expected = load_benchmark_expected(benchmarks_dir / "expected.yaml")

    job_ids = [j.id for j in all_jobs]
    expected_ids = set(all_expected.keys())
    missing_expected = [jid for jid in job_ids if jid not in expected_ids]
    if missing_expected:
        raise ValueError(f"Benchmark jobs missing from expected.yaml: {', '.join(missing_expected)}")
    extra_expected = sorted(expected_ids - set(job_ids))
    if extra_expected:
        raise ValueError(f"Entries in expected.yaml missing from jobs.yaml: {', '.join(extra_expected)}")

    if split == "all":
        selected_jobs = all_jobs
        selected_expected = all_expected
    elif split in ("dev", "final"):
        selected_expected = {jid: exp for jid, exp in all_expected.items() if exp.split == split}
        selected_jobs = [j for j in all_jobs if j.id in selected_expected]
    else:
        raise ValueError(f"Invalid benchmark split '{split}'; expected 'dev', 'final', or 'all'.")

    return profile, selected_jobs, selected_expected
