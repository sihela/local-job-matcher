"""Lever Postings API adapter."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import time
from typing import Any, Dict, List, Optional
import httpx

from src.adapters.base import BaseAdapter, DEFAULT_USER_AGENT, clean_html
from src.db import Database

logger = logging.getLogger("jobmatcher.adapters.lever")

LEVER_API_BASE = "https://api.lever.co/v0/postings"


class LeverAdapter(BaseAdapter):
    """Adapter for Lever public job postings."""

    def __init__(
        self,
        db: Optional[Database] = None,
        user_agent: str = DEFAULT_USER_AGENT,
        rate_limit_delay: float = 1.0,  # Lever has stricter rate limits (~10 req/min)
        cache_ttl_seconds: int = 3600,
    ):
        self.db = db
        self.user_agent = user_agent
        self.rate_limit_delay = rate_limit_delay
        self.cache_ttl_seconds = cache_ttl_seconds

    def fetch(self, config: Any) -> List[Dict[str, Any]]:
        """
        Fetch raw postings from Lever for configured company slugs.

        config can be an AppConfig, LeverConfig, or list of company slugs.
        """
        companies: List[str] = []
        if hasattr(config, "ats") and hasattr(config.ats, "lever"):
            companies = config.ats.lever.companies
        elif hasattr(config, "companies"):
            companies = config.companies
        elif isinstance(config, list):
            companies = config
        elif isinstance(config, dict):
            companies = config.get("companies", [])

        if not companies:
            logger.info("No Lever companies configured to fetch.")
            return []

        all_raw_jobs: List[Dict[str, Any]] = []

        headers = {
            "User-Agent": self.user_agent,
            "Accept": "application/json",
        }

        with httpx.Client(headers=headers, timeout=15.0) as client:
            for idx, company in enumerate(companies):
                slug = company.strip().lower()
                if not slug:
                    continue

                url = f"{LEVER_API_BASE}/{slug}?mode=json"
                logger.info("Fetching Lever jobs for %s from %s", slug, url)

                cached_data: Optional[str] = None
                if self.db:
                    cached_data = self.db.get_http_cache(
                        url, max_age_seconds=self.cache_ttl_seconds
                    )

                raw_json: Optional[Any] = None
                if cached_data:
                    logger.debug("Cache hit for %s", url)
                    try:
                        raw_json = json.loads(cached_data)
                    except Exception as err:
                        logger.warning("Failed to decode cached data for %s: %s", url, err)

                if raw_json is None:
                    try:
                        resp = client.get(url)
                        if resp.status_code == 200:
                            raw_json = resp.json()
                            if self.db:
                                self.db.set_http_cache(url, resp.status_code, resp.text)
                        elif resp.status_code == 404:
                            logger.warning("Lever site not found for '%s' (404)", slug)
                            continue
                        elif resp.status_code == 429:
                            logger.warning("Rate limit hit (429) on Lever for '%s'", slug)
                            continue
                        else:
                            logger.warning(
                                "Lever returned HTTP %d for '%s'", resp.status_code, slug
                            )
                            continue
                    except httpx.HTTPError as exc:
                        logger.error("HTTP error fetching Lever postings for '%s': %s", slug, exc)
                        continue

                postings = raw_json if isinstance(raw_json, list) else []
                for item in postings:
                    item["_company"] = slug
                    all_raw_jobs.append(item)

                if idx < len(companies) - 1:
                    time.sleep(self.rate_limit_delay)

        return all_raw_jobs

    def normalize(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize a raw Lever posting item to common schema.

        Schema: id, title, company, location, remote, description, url, posted_at, source
        """
        raw_id = raw.get("id")
        job_id = f"lever:{raw_id}" if raw_id is not None else ""

        title = str(raw.get("text", "")).strip()
        company = raw.get("_company", "lever")

        categories = raw.get("categories") or {}
        location_str = categories.get("location")

        # Remote detection: check workplaceType, location, or title
        workplace_type = (categories.get("workplaceType") or "").lower()
        is_remote: Optional[bool] = None
        if workplace_type == "remote":
            is_remote = True
        elif workplace_type in ("onsite", "hybrid"):
            is_remote = False
        else:
            check_text = f"{title} {location_str or ''}".lower()
            if "remote" in check_text:
                is_remote = True
            elif location_str and ("onsite" in check_text or "on-site" in check_text):
                is_remote = False

        # Description extraction: prefer plain text fields
        parts: List[str] = []
        if raw.get("descriptionPlain"):
            parts.append(raw["descriptionPlain"])
        elif raw.get("description"):
            parts.append(clean_html(raw["description"]))

        # Lever lists (e.g. requirements, responsibilities)
        for lst in raw.get("lists", []):
            if isinstance(lst, dict):
                header = lst.get("text")
                content = clean_html(lst.get("content"))
                if header and content:
                    parts.append(f"\n{header}:\n{content}")
                elif content:
                    parts.append(content)

        if raw.get("additionalPlain"):
            parts.append(raw["additionalPlain"])
        elif raw.get("additional"):
            parts.append(clean_html(raw["additional"]))

        description = "\n\n".join(part.strip() for part in parts if part and part.strip())

        url = raw.get("hostedUrl") or raw.get("applyUrl") or ""

        # Timestamp: Lever returns createdAt in epoch milliseconds
        posted_at_iso: Optional[str] = None
        created_at_ms = raw.get("createdAt")
        if created_at_ms and isinstance(created_at_ms, (int, float)):
            try:
                dt = datetime.fromtimestamp(created_at_ms / 1000.0, tz=timezone.utc)
                posted_at_iso = dt.isoformat()
            except (ValueError, OSError, OverflowError):
                posted_at_iso = None

        return {
            "id": job_id,
            "title": title,
            "company": company,
            "location": location_str,
            "remote": is_remote,
            "description": description,
            "url": url,
            "posted_at": posted_at_iso,
            "source": "lever",
        }


_default_instance = LeverAdapter()


def fetch(config: Any) -> List[Dict[str, Any]]:
    return _default_instance.fetch(config)


def normalize(raw: Dict[str, Any]) -> Dict[str, Any]:
    return _default_instance.normalize(raw)
