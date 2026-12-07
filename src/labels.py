"""Human job labeling storage, validation, atomic writes, and stratified sampling."""

from __future__ import annotations

import os
from pathlib import Path
import random
import tempfile
from typing import Any, Dict, List, Optional
import yaml

from src.models import Job

VALID_LABELS = ("good", "maybe", "bad")
LABEL_KEY_MAP: Dict[str, str] = {
    "g": "good",
    "m": "maybe",
    "b": "bad",
}


class _QuotedStr(str):
    """String marker dumped by PyYAML with double quotes."""


class _LabelsDumper(yaml.SafeDumper):
    """YAML dumper that always double-quotes mapping keys."""


def _represent_quoted_str(dumper: yaml.SafeDumper, data: _QuotedStr) -> yaml.ScalarNode:
    return dumper.represent_scalar("tag:yaml.org,2002:str", str(data), style='"')


_LabelsDumper.add_representer(_QuotedStr, _represent_quoted_str)


def load_labels_yaml(path: str | Path) -> Dict[str, str]:
    """
    Load and strictly validate a labels YAML file (job_id -> good|maybe|bad).

    Validates root mapping type, duplicate keys, key types, and label values,
    reporting the line number on failure without printing unrelated file content.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Labels file not found: {p}")

    content = p.read_text(encoding="utf-8")
    try:
        root = yaml.compose(content)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        line_info = f" at line {mark.line + 1}" if mark is not None else ""
        raise ValueError(f"Invalid YAML syntax in {p}{line_info}.") from exc

    if root is None:
        return {}

    if not isinstance(root, yaml.MappingNode):
        line = root.start_mark.line + 1
        raise ValueError(
            f"Invalid labels format in {p} at line {line}: "
            "expected a YAML mapping of job_id -> good|maybe|bad."
        )

    labels: Dict[str, str] = {}
    seen_lines: Dict[str, int] = {}

    for key_node, val_node in root.value:
        key_line = key_node.start_mark.line + 1
        val_line = val_node.start_mark.line + 1

        if not isinstance(key_node, yaml.ScalarNode) or key_node.tag == "tag:yaml.org,2002:null":
            raise ValueError(
                f"Invalid job id key in {p} at line {key_line}: expected a string job id."
            )

        job_id = str(key_node.value).strip()
        if not job_id:
            raise ValueError(f"Empty job id key in {p} at line {key_line}.")

        if job_id in seen_lines:
            raise ValueError(
                f"Duplicate job id '{job_id}' in {p} at line {key_line} "
                f"(first defined at line {seen_lines[job_id]})."
            )
        seen_lines[job_id] = key_line

        if not isinstance(val_node, yaml.ScalarNode) or val_node.tag != "tag:yaml.org,2002:str":
            raise ValueError(
                f"Invalid label value in {p} at line {val_line}: "
                f"expected one of: {', '.join(VALID_LABELS)}."
            )

        norm = val_node.value.strip().lower()
        if norm not in VALID_LABELS:
            raise ValueError(
                f"Invalid label '{val_node.value}' in {p} at line {val_line}: "
                f"must be one of: {', '.join(VALID_LABELS)}."
            )

        labels[job_id] = norm

    return labels


def save_labels_yaml(path: str | Path, labels: Dict[str, str]) -> None:
    """
    Atomically write labels YAML mapping with double-quoted keys (temp file + rename).
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[_QuotedStr, str] = {}
    for job_id, label_val in labels.items():
        clean_id = str(job_id).strip()
        if not clean_id:
            raise ValueError("Cannot save empty job id to labels file.")
        norm = str(label_val).strip().lower()
        if norm not in VALID_LABELS:
            raise ValueError(
                f"Invalid label '{label_val}' for job '{clean_id}'. "
                f"Must be one of: {', '.join(VALID_LABELS)}."
            )
        payload[_QuotedStr(clean_id)] = norm

    rendered = yaml.dump(
        payload,
        Dumper=_LabelsDumper,
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=True,
    )

    fd, tmp_name = tempfile.mkstemp(
        dir=str(p.parent),
        prefix=f".{p.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(rendered)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, p)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def sample_label_candidates(
    ordered_jobs: List[Job],
    existing_labels: Dict[str, str],
    count: int = 15,
    seed: Optional[int] = None,
) -> List[Job]:
    """
    Sample up to `count` unlabeled jobs evenly across top, middle, and bottom thirds
    of `ordered_jobs`, then shuffle them for blind presentation.
    """
    if count <= 0:
        return []

    unlabeled = [job for job in ordered_jobs if job.id not in existing_labels]
    if not unlabeled:
        return []

    n = len(unlabeled)
    target = min(count, n)

    q, r = divmod(n, 3)
    s1 = q + (1 if r > 0 else 0)
    s2 = s1 + q + (1 if r > 1 else 0)
    buckets = [unlabeled[:s1], unlabeled[s1:s2], unlabeled[s2:]]

    bq, br = divmod(target, 3)
    quotas = [bq + (1 if i < br else 0) for i in range(3)]

    rng = random.Random(seed)
    selected: List[Job] = []
    for bucket, quota in zip(buckets, quotas):
        if quota > 0 and bucket:
            take = min(quota, len(bucket))
            selected.extend(rng.sample(bucket, take))

    rng.shuffle(selected)
    return selected


def summarize_labels(labels: Dict[str, str]) -> Dict[str, Any]:
    """Return label counts per category, total count, and distinct label count."""
    counts = {lbl: 0 for lbl in VALID_LABELS}
    for val in labels.values():
        if val in counts:
            counts[val] += 1
    total = sum(counts.values())
    distinct = sum(1 for c in counts.values() if c > 0)
    return {
        "counts": counts,
        "total": total,
        "distinct": distinct,
    }
