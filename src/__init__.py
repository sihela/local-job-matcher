"""Local Job Matcher package."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as _pkg_version
from pathlib import Path
import re


def _load_package_version() -> str:
    """Resolve version from pyproject.toml in a source checkout, else installed metadata."""
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    if pyproject.is_file():
        try:
            text = pyproject.read_text(encoding="utf-8")
            try:
                import tomllib  # Python 3.11+

                data = tomllib.loads(text)
                ver = str((data.get("project") or {}).get("version") or "").strip()
                if ver:
                    return ver
            except ModuleNotFoundError:
                m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
                if m:
                    return m.group(1).strip()
        except Exception:
            pass
    try:
        return _pkg_version("jobmatcher")
    except PackageNotFoundError:
        return "0.0.0"


__version__: str = _load_package_version()
