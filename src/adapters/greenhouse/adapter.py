"""Greenhouse public job board API adapter."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import quote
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
        """
        Execute HTTP GET with max 3 retries on retryable errors.

        Retries on HTTP 429, 500, 502, 503, 504 and httpx.TransportError.
        Exponential backoff starting at 1.0s, honoring numeric Retry-After, capped at 30s.
        """
        max_retries = 3
        backoff = 1.0

        for attempt in range(max_retries + 1):
            try:
                resp = client.get(url)
                if resp.status_code == 200:
                    return resp
                elif resp.status_code in (429, 500, 502, 503, 504):
                    if attempt < max_retries:
                        wait_time = backoff
                        retry_after = resp.headers.get("Retry-After")
                        if retry_after:
                            try:
                                wait_time = float(retry_after)
                            except (ValueError, TypeError):
                                pass
                        wait_time = min(wait_time, 30.0)
                        logger.warning(
                            "Greenhouse HTTP %d for %s. Retrying in %.1fs (attempt %d/%d)...",
                            resp.status_code,
                            url,
                            wait_time,
                            attempt + 1,
                            max_retries,
                        )
                        self.sleep(wait_time)
                        backoff = min(backoff * 2, 30.0)
                        continue
                    else:
                        logger.warning(
                            "Greenhouse request to %s failed with status %d after %d retries.",
                            url,
                            resp.status_code,
                            max_retries,
                        )
                        return None
                elif resp.status_code == 404:
                    logger.warning("Greenhouse board not found for %s (404)", url)
                    return None
                else:
                    logger.warning("Greenhouse returned HTTP %d for %s", resp.status_code, url)
                    return None
            except httpx.TransportError as exc:
                if attempt < max_retries:
                    wait_time = min(backoff, 30.0)
                    logger.warning(
                        "Transport error fetching %s: %s. Retrying in %.1fs (attempt %d/%d)...",
                        url,
                        exc,
                        wait_time,
                        attempt + 1,
                        max_retries,
                    )
                    self.sleep(wait_time)
                    backoff = min(backoff * 2, 30.0)
                    continue
                else:
                    logger.warning(
                        "Greenhouse request to %s failed with transport error after %d retries: %s",
                        url,
                        max_retries,
                        exc,
                    )
                    return None
            except Exception as exc:
                logger.warning("Unexpected error fetching %s: %s", url, exc)
                return None
        return None

    def fetch(self, config: Any) -> List[Dict[str, Any]]:
        """
        Fetch raw jobs from Greenhouse boards for specified companies.

        config can be an AppConfig, GreenhouseConfig, or list of company slugs.
        """
        raw_companies: List[str] = []
        if hasattr(config, "ats") and hasattr(config.ats, "greenhouse"):
            raw_companies = config.ats.greenhouse.companies
        elif hasattr(config, "companies"):
            raw_companies = config.companies
        elif isinstance(config, list):
            raw_companies = config
        elif isinstance(config, dict):
            raw_companies = config.get("companies", [])

        if not raw_companies:
            logger.info("No Greenhouse companies configured to fetch.")
            return []

        # Validate slugs: strip whitespace only (do NOT lowercase), skip empty, dedupe in order
        valid_slugs: List[str] = []
        seen_slugs = set()
        for c in raw_companies:
            if not isinstance(c, str):
                continue
            s = c.strip()
            if not s or s in seen_slugs:
                continue
            seen_slugs.add(s)
            if not re.match(r"^[A-Za-z0-9_-]+$", s):
                logger.warning("Invalid Greenhouse slug '%s', skipping without request", s)
                continue
            valid_slugs.append(s)

        if not valid_slugs:
            logger.info("No valid Greenhouse company slugs to fetch.")
            return []

        all_raw_jobs: List[Dict[str, Any]] = []

        headers = {
            "User-Agent": self.user_agent,
            "Accept": "application/json",
        }

        client_kwargs: Dict[str, Any] = {
            "headers": headers,
            "timeout": 15.0,
        }
        if self.transport is not None:
            client_kwargs["transport"] = self.transport

        network_requests_made = 0

        with httpx.Client(**client_kwargs) as client:
            for slug in valid_slugs:
                quoted_slug = quote(slug, safe="")
                url = f"{GREENHOUSE_API_BASE}/{quoted_slug}/jobs?content=true"
                logger.info("Fetching Greenhouse jobs for %s from %s", slug, url)

                raw_json: Optional[Dict[str, Any]] = None

                # 1. Check HTTP cache
                if self.use_cache and self.db:
                    cached_data = self.db.get_http_cache(
                        url, max_age_seconds=self.cache_ttl_seconds
                    )
                    if cached_data:
                        try:
                            parsed_cache = json.loads(cached_data)
                            if (
                                isinstance(parsed_cache, dict)
                                and isinstance(parsed_cache.get("jobs"), list)
                            ):
                                raw_json = parsed_cache
                                logger.debug("Cache hit for %s", url)
                        except Exception as err:
                            logger.warning("Failed to decode cached data for %s: %s", url, err)

                # 2. Network request if cache miss
                if raw_json is None:
                    # Sleep rate_limit_delay only before real network requests (never after cache hits),
                    # including after failed requests.
                    if network_requests_made > 0 and self.rate_limit_delay > 0:
                        self.sleep(self.rate_limit_delay)
                    network_requests_made += 1

                    resp = self._get_with_retry(client, url)
                    if resp is None or resp.status_code != 200:
                        continue

                    try:
                        parsed = resp.json()
                    except ValueError as err:
                        logger.warning("Failed to parse JSON response for %s: %s", url, err)
                        continue

                    if not isinstance(parsed, dict) or not isinstance(parsed.get("jobs"), list):
                        logger.warning("Malformed JSON response for %s: missing 'jobs' list", url)
                        continue

                    raw_json = parsed
                    if self.use_cache and self.db:
                        self.db.set_http_cache(url, resp.status_code, resp.text)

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
