"""Report generation package."""

from src.report.generator import (
    FunnelStats,
    escape_markdown,
    generate_markdown_report,
    sort_jobs,
)

__all__ = [
    "FunnelStats",
    "escape_markdown",
    "generate_markdown_report",
    "sort_jobs",
]
