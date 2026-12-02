"""Drift-guard tests ensuring registered adapters are documented in TERMS.md and docs/SOURCES.md."""

from pathlib import Path
import re
from typer.testing import CliRunner

from src.cli import REGISTERED_SOURCES, app


def test_registered_adapters_have_terms_and_sources_docs():
    sources_doc = Path("docs/SOURCES.md")
    assert sources_doc.exists(), "docs/SOURCES.md is missing"
    sources_text = sources_doc.read_text(encoding="utf-8")

    assert REGISTERED_SOURCES, "REGISTERED_SOURCES in src/cli.py must not be empty"

    runner = CliRunner()
    cli_res = runner.invoke(app, ["list-sources"])
    assert cli_res.exit_code == 0, f"list-sources CLI failed: {cli_res.output}"

    for source in REGISTERED_SOURCES:
        name = source["name"]
        adapter_slug = source.get("slug") or name.lower()
        terms_path = Path("src/adapters") / adapter_slug / "TERMS.md"

        assert name in cli_res.output, f"list-sources CLI output is missing registered adapter '{name}'"
        assert terms_path.exists(), f"{terms_path} is missing for registered adapter '{name}'"

        terms_text = terms_path.read_text(encoding="utf-8")
        assert "Last checked" in terms_text, f"{terms_path} is missing 'Last checked' text"

        heading_pattern = re.compile(rf"^#{{1,6}}\s+.*\b{re.escape(name)}\b", re.IGNORECASE | re.MULTILINE)
        assert heading_pattern.search(sources_text), (
            f"docs/SOURCES.md is missing a heading for registered adapter '{name}'"
        )
