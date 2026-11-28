"""Base adapter interface and text normalization utilities."""

from __future__ import annotations

import abc
import html
import re
from typing import Any, Dict, List, Optional
from src.models import Job

DEFAULT_USER_AGENT = (
    "LocalJobMatcher/1.0 (+https://github.com/local-job-matcher; personal-use-tool)"
)


def clean_html(raw_html: Optional[str]) -> str:
    """Strip HTML tags and convert formatting into clean readable plaintext."""
    if not raw_html:
        return ""

    text = raw_html
    # Replace block level tags with newlines
    text = re.sub(r"(?i)<br\s*/?>", "\n", text)
    text = re.sub(r"(?i)</?p\s*>", "\n\n", text)
    text = re.sub(r"(?i)</?div\s*>", "\n", text)
    text = re.sub(r"(?i)<li\s*>", "\n- ", text)
    text = re.sub(r"(?i)</li>", "", text)
    text = re.sub(r"(?i)</?ul\s*>", "\n", text)
    text = re.sub(r"(?i)</?ol\s*>", "\n", text)

    # Strip remaining HTML tags
    text = re.sub(r"<[^>]+>", "", text)

    # Unescape HTML entities (e.g. &amp;, &quot;, &nbsp;)
    text = html.unescape(text)

    # Collapse excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


class BaseAdapter(abc.ABC):
    """Abstract base class for all ATS and RSS adapters."""

    @abc.abstractmethod
    def fetch(self, config: Any) -> List[Dict[str, Any]]:
        """
        Fetch raw job items from the source.

        Must respect rate limits, set custom User-Agent, and return list of raw dicts.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def normalize(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize a raw job item into the common schema dict.

        Keys returned must match the Job model:
        id, title, company, location, remote, description, url, posted_at, source
        """
        raise NotImplementedError

    def normalize_to_job(self, raw: Dict[str, Any]) -> Job:
        """Helper that normalizes raw data and validates against the Job model."""
        norm_dict = self.normalize(raw)
        return Job.model_validate(norm_dict)
