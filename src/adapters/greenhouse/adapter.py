"""Greenhouse public job board API adapter."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional
import httpx

from src.adapters.base import BaseAdapter, DEFAULT_USER_AGENT, clean_html
from src.db import Database

logger = logging.getLogger("jobmatcher.adapters.greenhouse")

GREENHOUSE_API_BASE = "https://boards-api.greenhouse.io/v1/boards"


class GreenhouseAdapter(BaseAdapter):
    """Adapter for Greenhouse public job boards."""

    def __init__(
        self,
        db: Optional[Database] = None,
        user_agent: str = DEFAULT_USER_AGENT,
        rate_limit_delay: float = 0.5,
        cache_ttl_seconds: int = 3600,
    ):
        self.db = db
        self.user_agent = user_agent
        self.rate_limit_delay = rate_limit_delay
        self.cache_ttl_seconds = cache_ttl_seconds

    def fetch(self, config: Any) -> List[Dict[str, Any]]:
        """
        Fetch raw jobs from Greenhouse boards for specified companies.

        config can be an AppConfig, GreenhouseConfig, or list of company slugs.
        """
        companies: List[str] = []
        if hasattr(config, "ats") and hasattr(config.ats, "greenhouse"):
            companies = config.ats.greenhouse.companies
        elif hasattr(config, "companies"):
            companies = config.companies
        elif isinstance(config, list):
            companies = config
        elif isinstance(config, dict):
            companies = config.get("companies", [])

        if not companies:
            logger.info("No Greenhouse companies configured to fetch.")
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

                url = f"{GREENHOUSE_API_BASE}/{slug}/jobs?content=true"
                logger.info("Fetching Greenhouse jobs for %s from %s", slug, url)

                # Check cache
                cached_data: Optional[str] = None
                if self.db:
                    cached_data = self.db.get_http_cache(
                        url, max_age_seconds=self.cache_ttl_seconds
                    )

                raw_json: Optional[Dict[str, Any]] = None
                if cached_data:
                    logger.debug("Cache hit for %s", url)
                    try:
                        import json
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
                            logger.warning("Greenhouse board not found for '%s' (404)", slug)
                            continue
                        else:
                            logger.warning(
                                "Greenhouse returned HTTP %d for '%s'", resp.status_code, slug
                            )
                            continue
                    except httpx.HTTPError as exc:
                        logger.error("HTTP error fetching Greenhouse jobs for '%s': %s", slug, exc)
                        continue

                jobs_list = raw_json.get("jobs", []) if isinstance(raw_json, dict) else []
                for item in jobs_list:
                    # Attach metadata for normalization
                    item["_company"] = slug
                    all_raw_jobs.append(item)

                if idx < len(companies) - 1:
                    time.sleep(self.rate_limit_delay)

        return all_raw_jobs

    def normalize(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize a raw Greenhouse job item to common schema.

        Schema: id, title, company, location, remote, description, url, posted_at, source
        """
        raw_id = raw.get("id")
        job_id = f"greenhouse:{raw_id}" if raw_id is not None else ""

        title = str(raw.get("title", "")).strip()
        company = raw.get("_company", "greenhouse")

        # Location extraction
        location_field = raw.get("location")
        location_str: Optional[str] = None
        if isinstance(location_field, dict):
            location_str = location_field.get("name")
        elif isinstance(location_field, str):
            location_str = location_field

        # Remote detection
        is_remote: Optional[bool] = None
        check_text = f"{title} {location_str or ''}".lower()
        if "remote" in check_text:
            is_remote = True
        elif location_str and ("onsite" in check_text or "on-site" in check_text):
            is_remote = False

        # Description conversion from HTML to clean plaintext
        raw_content = raw.get("content")
        description = clean_html(raw_content)

        url = raw.get("absolute_url", "")
        posted_at = raw.get("updated_at")

        return {
            "id": job_id,
            "title": title,
            "company": company,
            "location": location_str,
            "remote": is_remote,
            "description": description,
            "url": url,
            "posted_at": posted_at,
            "source": "greenhouse",
        }


# Module-level convenience functions per skill guidelines:
# "exposing fetch(config) -> list[dict] and a normalize(raw) -> dict function"
_default_instance = GreenhouseAdapter()


def fetch(config: Any) -> List[Dict[str, Any]]:
    return _default_instance.fetch(config)


def normalize(raw: Dict[str, Any]) -> Dict[str, Any]:
    return _default_instance.normalize(raw)
