"""Greenhouse public job board API adapter."""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Callable, Dict, List, Optional
import httpx

from src.adapters.base import BaseAdapter, DEFAULT_USER_AGENT, clean_html
from src.adapters.http import (
    extract_companies,
    fetch_json_with_cache,
    get_with_retry,
    make_http_client,
    quote_slug,
    validate_slugs,
)
from src.db import Database

logger = logging.getLogger("jobmatcher.adapters.greenhouse")

GREENHOUSE_API_BASE = "https://boards-api.greenhouse.io/v1/boards"


def _is_valid_greenhouse_payload(parsed: Any) -> bool:
    return isinstance(parsed, dict) and isinstance(parsed.get("jobs"), list)


class GreenhouseAdapter(BaseAdapter):
    """Adapter for Greenhouse public job boards."""

    def __init__(
        self,
        db: Optional[Database] = None,
        user_agent: str = DEFAULT_USER_AGENT,
        rate_limit_delay: float = 0.5,
        cache_ttl_seconds: int = 3600,
        use_cache: bool = True,
        transport: Optional[httpx.BaseTransport] = None,
        sleep: Optional[Callable[[float], None]] = None,
    ):
        self.db = db
        self.user_agent = user_agent
        self.rate_limit_delay = rate_limit_delay
        self.cache_ttl_seconds = cache_ttl_seconds
        self.use_cache = use_cache and (db is not None)
        self.transport = transport
        self.sleep = sleep or time.sleep

    def _get_with_retry(self, client: httpx.Client, url: str) -> Optional[httpx.Response]:
        """Delegate to shared retry helper."""
        return get_with_retry(
            client=client,
            url=url,
            sleep=self.sleep,
            logger=logger,
            source_name="Greenhouse",
        )

    def fetch(self, config: Any) -> List[Dict[str, Any]]:
        """
        Fetch raw jobs from Greenhouse boards for specified companies.

        config can be an AppConfig, GreenhouseConfig, or list of company slugs.
        """
        raw_companies = extract_companies(config, "greenhouse")
        if not raw_companies:
            logger.info("No Greenhouse companies configured to fetch.")
            return []

        valid_slugs = validate_slugs(raw_companies, logger=logger, source_name="Greenhouse")
        if not valid_slugs:
            logger.info("No valid Greenhouse company slugs to fetch.")
            return []

        all_raw_jobs: List[Dict[str, Any]] = []
        network_requests_made = 0

        with make_http_client(self.user_agent, transport=self.transport) as client:
            for slug in valid_slugs:
                quoted_slug = quote_slug(slug)
                url = f"{GREENHOUSE_API_BASE}/{quoted_slug}/jobs?content=true"
                logger.info("Fetching Greenhouse jobs for %s from %s", slug, url)

                raw_json, network_requests_made = fetch_json_with_cache(
                    client,
                    url,
                    db=self.db,
                    use_cache=self.use_cache,
                    cache_ttl_seconds=self.cache_ttl_seconds,
                    rate_limit_delay=self.rate_limit_delay,
                    sleep=self.sleep,
                    network_requests_made=network_requests_made,
                    validator=_is_valid_greenhouse_payload,
                    logger=logger,
                    source_name="Greenhouse",
                    invalid_message="Malformed JSON response: missing 'jobs' list",
                )

                if raw_json is None:
                    continue

                jobs_list = raw_json.get("jobs", []) if isinstance(raw_json, dict) else []
                for item in jobs_list:
                    if not isinstance(item, dict):
                        continue
                    item["_company"] = slug
                    item["_slug"] = slug
                    all_raw_jobs.append(item)

        return all_raw_jobs

    def normalize(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize a raw Greenhouse job item to common schema.

        Schema: id, title, company, location, remote, description, url, posted_at, source,
                date_kind, department
        """
        raw_id = raw.get("id")
        slug = raw.get("_slug") or raw.get("_company", "greenhouse")
        job_id = f"greenhouse:{slug}:{raw_id}" if raw_id is not None else ""

        title = str(raw.get("title", "")).strip()

        # Company name fallback
        company_name = raw.get("company_name")
        if isinstance(company_name, str) and company_name.strip():
            company = company_name.strip()
        else:
            company = slug

        # Location extraction with fallback to offices
        location_field = raw.get("location")
        location_str: Optional[str] = None
        if isinstance(location_field, dict):
            loc_name = location_field.get("name")
            if isinstance(loc_name, str) and loc_name.strip():
                location_str = loc_name.strip()
        elif isinstance(location_field, str) and location_field.strip():
            location_str = location_field.strip()

        if not location_str:
            offices = raw.get("offices", [])
            if isinstance(offices, list):
                for office in offices:
                    if isinstance(office, dict):
                        off_loc = office.get("location")
                        if isinstance(off_loc, str) and off_loc.strip():
                            location_str = off_loc.strip()
                            break
                if not location_str:
                    for office in offices:
                        if isinstance(office, dict):
                            off_name = office.get("name")
                            if isinstance(off_name, str) and off_name.strip():
                                location_str = off_name.strip()
                                break

        # Remote detection:
        # \bhybrid\b -> remote=None
        # \bremote\b -> remote=True
        # explicit on-site wording -> remote=False
        # otherwise None. "Remotely"-style words must not match.
        check_text = f"{title} {location_str or ''}"
        is_remote: Optional[bool] = None
        if re.search(r"\bhybrid\b", check_text, re.IGNORECASE):
            is_remote = None
        elif re.search(r"\bremote\b", check_text, re.IGNORECASE):
            is_remote = True
        elif re.search(r"\b(?:on-?site|in-?office|in-?person)\b", check_text, re.IGNORECASE):
            is_remote = False
        else:
            is_remote = None

        # Clean HTML description
        raw_content = raw.get("content")
        description = clean_html(raw_content)

        url = raw.get("absolute_url", "")

        # Dates: first_published (published) -> updated_at (updated) -> None
        posted_at: Optional[str] = None
        date_kind: Optional[str] = None
        first_pub = raw.get("first_published")
        if first_pub and str(first_pub).strip():
            posted_at = str(first_pub).strip()
            date_kind = "published"
        else:
            updated = raw.get("updated_at")
            if updated and str(updated).strip():
                posted_at = str(updated).strip()
                date_kind = "updated"

        # Department extraction
        departments_field = raw.get("departments", [])
        dept_str: Optional[str] = None
        if isinstance(departments_field, list):
            dept_names = [
                d.get("name").strip()
                for d in departments_field
                if isinstance(d, dict) and isinstance(d.get("name"), str) and d.get("name").strip()
            ]
            if dept_names:
                dept_str = ", ".join(dept_names)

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
            "date_kind": date_kind,
            "department": dept_str,
        }


def fetch(config: Any) -> List[Dict[str, Any]]:
    return GreenhouseAdapter().fetch(config)


def normalize(raw: Dict[str, Any]) -> Dict[str, Any]:
    return GreenhouseAdapter().normalize(raw)
