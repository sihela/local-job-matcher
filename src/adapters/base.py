"""Base adapter interface and text normalization utilities."""

from __future__ import annotations

import abc
import html
import html.parser
import re
from typing import Any, Dict, List, Optional
from src import __version__
from src.models import Job

DEFAULT_USER_AGENT = f"JobMatcher/{__version__} (+https://github.com/sihela/local-job-matcher)"


class _HTMLToTextParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.pieces: List[str] = []

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        tag_lower = tag.lower()
        if tag_lower in ("p", "div", "h1", "h2", "h3", "h4", "h5", "h6"):
            self.pieces.append("\n\n")
        elif tag_lower == "br":
            self.pieces.append("\n")
        elif tag_lower == "li":
            self.pieces.append("\n- ")
        elif tag_lower in ("ul", "ol", "tr"):
            self.pieces.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag_lower = tag.lower()
        if tag_lower in ("p", "div", "h1", "h2", "h3", "h4", "h5", "h6"):
            self.pieces.append("\n\n")
        elif tag_lower in ("ul", "ol", "tr"):
            self.pieces.append("\n")

    def handle_data(self, data: str) -> None:
        self.pieces.append(data)

    def get_text(self) -> str:
        return "".join(self.pieces)


def clean_html(raw_html: Optional[str], escaped: bool = True) -> str:
    """
    Strip HTML tags and convert formatting into clean readable plaintext.

    Args:
        raw_html: Input HTML string.
        escaped: If True (default, e.g. Greenhouse), call html.unescape() before
            parsing tags. If False (e.g. Lever), strip real HTML tags first so
            literal entities like ``&lt;`` survive as text.
    """
    if not raw_html:
        return ""

    # 1. Unescape first only when HTML itself is entity-escaped
    text = html.unescape(raw_html) if escaped else raw_html

    # 2. Strip tags with HTML parser
    parser = _HTMLToTextParser()
    try:
        parser.feed(text)
        parser.close()
        text = parser.get_text()
    except Exception:
        text = re.sub(r"<[^>]+>", " ", text)

    # 3. Make sure remaining text entities (&amp; etc.) are decoded
    text = html.unescape(text)

    # 4. Normalize whitespace
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


class BaseAdapter(abc.ABC):
    """Abstract base class for all job source adapters."""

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
        id, title, company, location, remote, description, url, posted_at, source,
        and optional date_kind, department
        """
        raise NotImplementedError

    def normalize_to_job(self, raw: Dict[str, Any]) -> Job:
        """Helper that normalizes raw data and validates against the Job model."""
        norm_dict = self.normalize(raw)
        return Job.model_validate(norm_dict)
