"""Offline documentation consistency and link integrity checks."""

from __future__ import annotations

import inspect
from pathlib import Path
import re
from typing import Set

from pydantic import BaseModel
import typer

from src import config as config_mod
from src.cli import app


def _project_markdown_files() -> list[Path]:
    files: list[Path] = []
    files.extend(sorted(Path(".").glob("*.md")))
    files.extend(sorted(Path("docs").glob("*.md")))
    files.extend(sorted(Path("benchmarks").rglob("*.md")))
    files.extend(sorted(Path("src").rglob("*.md")))
    # Deduplicate preserving order
    seen: set[Path] = set()
    unique: list[Path] = []
    for f in files:
        if f not in seen and f.is_file():
            seen.add(f)
            unique.append(f)
    return unique


def test_all_cli_commands_documented_in_markdown() -> None:
    """Every top-level CLI command in src/cli.py appears in at least one Markdown file."""
    root_cmd = typer.main.get_command(app)
    command_names = sorted(root_cmd.commands.keys())
    assert command_names, "Expected registered CLI commands in src.cli.app"

    all_doc_text = "\n".join(
        p.read_text(encoding="utf-8") for p in _project_markdown_files()
    )
    missing = [
        name
        for name in command_names
        if not re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", all_doc_text)
    ]
    assert not missing, f"CLI commands missing from Markdown documentation: {missing}"


def test_all_config_keys_documented_in_configuration_md() -> None:
    """Every field in every Pydantic config model in src/config.py appears in docs/CONFIGURATION.md."""
    config_doc = Path("docs/CONFIGURATION.md")
    assert config_doc.exists(), "docs/CONFIGURATION.md is missing"
    content = config_doc.read_text(encoding="utf-8")

    config_models = [
        obj
        for _, obj in inspect.getmembers(config_mod, inspect.isclass)
        if issubclass(obj, BaseModel) and obj.__module__ == config_mod.__name__
    ]
    assert config_models, "Expected Pydantic config models in src/config.py"

    all_keys: Set[str] = set()
    for model_cls in config_models:
        all_keys.update(model_cls.model_fields.keys())

    missing = sorted(
        key for key in all_keys if not re.search(rf"\b{re.escape(key)}\b", content)
    )
    assert not missing, f"Config keys missing from docs/CONFIGURATION.md: {missing}"


def test_relative_markdown_links_resolve() -> None:
    """Every relative Markdown link in README.md, CONTRIBUTING.md, CHANGELOG.md, and docs/*.md resolves."""
    files_to_check = [
        Path("README.md"),
        Path("CONTRIBUTING.md"),
        Path("CHANGELOG.md"),
        *sorted(Path("docs").glob("*.md")),
    ]
    link_pattern = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    fence_pattern = re.compile(r"```.*?```", re.DOTALL)

    broken: list[str] = []
    for md_path in files_to_check:
        assert md_path.exists(), f"Missing expected doc file: {md_path}"
        raw_text = md_path.read_text(encoding="utf-8")
        # Ignore links inside fenced code blocks (such as Mermaid or template examples)
        text_no_code = fence_pattern.sub("", raw_text)

        for match in link_pattern.finditer(text_no_code):
            target = match.group(1).strip()
            # Strip optional markdown link title (e.g. 'path/to/file "Title"')
            if " " in target and not target.startswith("<"):
                target = target.split(" ", 1)[0]
            if target.startswith("<") and target.endswith(">"):
                target = target[1:-1]

            if not target or target.startswith(("#", "http://", "https://", "mailto:")):
                continue

            rel_part = target.split("#", 1)[0]
            if not rel_part:
                continue

            resolved = (md_path.parent / rel_part).resolve()
            if not resolved.exists():
                broken.append(f"{md_path}: broken link '{target}' -> {resolved}")

    assert not broken, "Broken relative Markdown links:\n" + "\n".join(broken)


def test_every_docs_file_linked_from_readme() -> None:
    """Every Markdown file in docs/ is linked from README.md."""
    readme_text = Path("README.md").read_text(encoding="utf-8")
    docs_files = sorted(Path("docs").glob("*.md"))
    assert docs_files, "Expected Markdown files inside docs/"

    unlinked = [
        f"docs/{doc.name}"
        for doc in docs_files
        if f"docs/{doc.name}" not in readme_text
    ]
    assert not unlinked, f"docs/ files not linked from README.md: {unlinked}"


def test_markdown_files_have_no_personal_paths_emails_or_placeholders() -> None:
    """No project Markdown file contains /home/, an email-like string, or your-username."""
    email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    violations: list[str] = []

    for md_path in _project_markdown_files():
        text = md_path.read_text(encoding="utf-8")
        if "/home/" in text:
            violations.append(f"{md_path}: contains '/home/'")
        if "your-username" in text:
            violations.append(f"{md_path}: contains 'your-username'")
        for m in email_re.finditer(text):
            violations.append(f"{md_path}: contains email-like string '{m.group(0)}'")

    assert not violations, "Sensitive or placeholder strings found:\n" + "\n".join(violations)
