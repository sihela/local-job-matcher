"""Lever Postings API adapter."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import math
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

logger = logging.getLogger("jobmatcher.adapters.lever")

LEVER_API_BASE = "https://api.lever.co/v0/postings"
LEVER_PAGE_LIMIT = 100
LEVER_MAX_PAGES = 50


def _is_valid_lever_payload(parsed: Any) -> bool:
    return isinstance(parsed, list)


class LeverAdapter(BaseAdapter):
    """Adapter for Lever public job postings (global instance)."""

    def __init__(
        self,
        db: Optional[Database] = None,
        user_agent: str = DEFAULT_USER_AGENT,
        rate_limit_delay: float = 1.0,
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
            source_name="Lever",
        )

    def fetch(self, config: Any) -> List[Dict[str, Any]]:
        """
        Fetch raw postings from Lever for configured company slugs.

        config can be an AppConfig, LeverConfig, or list of company slugs.
        """
        raw_companies = extract_companies(config, "lever")
        if not raw_companies:
            logger.info("No Lever companies configured to fetch.")
            return []

        valid_slugs = validate_slugs(raw_companies, logger=logger, source_name="Lever")
        if not valid_slugs:
            logger.info("No valid Lever company slugs to fetch.")
            return []

        all_raw_jobs: List[Dict[str, Any]] = []
        network_requests_made = 0

        with make_http_client(self.user_agent, transport=self.transport) as client:
            for slug in valid_slugs:
                quoted_slug = quote_slug(slug)
                skip = 0
                seen_ids: set[str] = set()
                company_jobs: List[Dict[str, Any]] = []

                for page_num in range(LEVER_MAX_PAGES):
                    url = (
                        f"{LEVER_API_BASE}/{quoted_slug}"
                        f"?mode=json&skip={skip}&limit={LEVER_PAGE_LIMIT}"
                    )
                    logger.info("Fetching Lever jobs for %s from %s", slug, url)

                    raw_page, network_requests_made = fetch_json_with_cache(
                        client,
                        url,
                        db=self.db,
                        use_cache=self.use_cache,
                        cache_ttl_seconds=self.cache_ttl_seconds,
                        rate_limit_delay=self.rate_limit_delay,
                        sleep=self.sleep,
                        network_requests_made=network_requests_made,
                        validator=_is_valid_lever_payload,
                        logger=logger,
                        source_name="Lever",
                        invalid_message="Malformed JSON response: expected JSON list",
                    )

                    if raw_page is None:
                        if page_num > 0:
                            logger.warning(
                                "Lever failed fetching page %d (skip=%d) for '%s'; "
                                "keeping %d already fetched postings.",
                                page_num + 1,
                                skip,
                                slug,
                                len(company_jobs),
                            )
                        break

                    dict_items = [item for item in raw_page if isinstance(item, dict)]
                    new_items: List[Dict[str, Any]] = []
                    added_new_id = False
                    has_any_id = False

                    for item in dict_items:
                        raw_id = item.get("id")
                        if raw_id is not None:
                            has_any_id = True
                            id_key = str(raw_id)
                            if id_key in seen_ids:
                                continue
                            seen_ids.add(id_key)
                            added_new_id = True
                        item["_company"] = slug
                        item["_slug"] = slug
                        new_items.append(item)

                    if dict_items and has_any_id and not added_new_id:
                        logger.warning(
                            "Lever page at skip=%d for '%s' added no new posting IDs; stopping pagination.",
                            skip,
                            slug,
                        )
                        break

                    company_jobs.extend(new_items)

                    if len(raw_page) != LEVER_PAGE_LIMIT:
                        break

                    if page_num == LEVER_MAX_PAGES - 1:
                        logger.warning(
                            "Lever pagination hit %d-page cap for '%s'; stopping.",
                            LEVER_MAX_PAGES,
                            slug,
                        )
                        break

                    skip += LEVER_PAGE_LIMIT

                all_raw_jobs.extend(company_jobs)

        return all_raw_jobs

    def normalize(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize a raw Lever posting item to common schema.

        Schema: id, title, company, location, remote, description, url, posted_at, source,
                date_kind, department
        """
        raw_id = raw.get("id")
        slug = raw.get("_slug") or raw.get("_company") or "lever"
        job_id = f"lever:{slug}:{raw_id}" if raw_id is not None else ""

        title = str(raw.get("text") or "").strip()
        company = str(slug)

        categories = raw.get("categories")
        if not isinstance(categories, dict):
            categories = {}

        # Location: categories.location, else first non-empty categories.allLocations
        location_str: Optional[str] = None
        raw_loc = categories.get("location")
        if isinstance(raw_loc, str) and raw_loc.strip():
            location_str = raw_loc.strip()
        else:
            all_locs = categories.get("allLocations")
            if isinstance(all_locs, list):
                for loc in all_locs:
                    if isinstance(loc, str) and loc.strip():
                        location_str = loc.strip()
                        break

        # Remote: top-level workplaceType (remote -> True, on-site -> False, hybrid/unspecified -> None)
        # Only fall back to title/location regex when workplaceType is missing or unspecified.
        wt_raw = raw.get("workplaceType")
        wt = wt_raw.strip().lower() if isinstance(wt_raw, str) else ""
        is_remote: Optional[bool] = None
        if wt == "remote":
            is_remote = True
        elif wt in ("on-site", "onsite"):
            is_remote = False
        elif wt == "hybrid":
            is_remote = None
        else:
            # Missing or unspecified -> fallback regex on title and location
            check_text = f"{title} {location_str or ''}"
            if re.search(r"\bhybrid\b", check_text, re.IGNORECASE):
                is_remote = None
            elif re.search(r"\bremote\b", check_text, re.IGNORECASE):
                is_remote = True
            elif re.search(r"\b(?:on-?site|in-?office|in-?person)\b", check_text, re.IGNORECASE):
                is_remote = False
            else:
                is_remote = None

        # Department: categories.department, else categories.team
        dept_str: Optional[str] = None
        raw_dept = categories.get("department")
        if isinstance(raw_dept, str) and raw_dept.strip():
            dept_str = raw_dept.strip()
        else:
            raw_team = categories.get("team")
            if isinstance(raw_team, str) and raw_team.strip():
                dept_str = raw_team.strip()

        # Description extraction: prefer descriptionPlain, fallback to cleaned description (unescaped HTML).
        # Append lists and additionalPlain, deduplicating parts already present.
        parts: List[str] = []

        def _append_unique(text: str) -> None:
            cleaned_part = text.strip()
            if not cleaned_part:
                return
            current_desc = "\n\n".join(parts)
            if cleaned_part in current_desc:
                return
            parts.append(cleaned_part)

        desc_plain = raw.get("descriptionPlain")
        if isinstance(desc_plain, str) and desc_plain.strip():
            _append_unique(desc_plain)
        elif raw.get("description"):
            _append_unique(clean_html(raw.get("description"), escaped=False))

        raw_lists = raw.get("lists")
        if isinstance(raw_lists, list):
            for lst in raw_lists:
                if not isinstance(lst, dict):
                    continue
                header = lst.get("text")
                header_str = header.strip() if isinstance(header, str) else ""
                content_str = clean_html(lst.get("content"), escaped=False)
                if header_str and content_str:
                    section = f"{header_str}:\n{content_str}"
                    current_desc = "\n\n".join(parts)
                    if section not in current_desc and content_str not in current_desc:
                        parts.append(section)
                elif content_str:
                    _append_unique(content_str)

        add_plain = raw.get("additionalPlain")
        if isinstance(add_plain, str) and add_plain.strip():
            _append_unique(add_plain)
        elif raw.get("additional"):
            _append_unique(clean_html(raw.get("additional"), escaped=False))

        description = "\n\n".join(parts)

        url = str(raw.get("hostedUrl") or raw.get("applyUrl") or "").strip()

        # Timestamp: createdAt in epoch milliseconds (undocumented; must be real int/float, not bool)
        posted_at_iso: Optional[str] = None
        date_kind: Optional[str] = None
        created_at_ms = raw.get("createdAt")
        if (
            not isinstance(created_at_ms, bool)
            and isinstance(created_at_ms, (int, float))
            and math.isfinite(created_at_ms)
        ):
            try:
                dt = datetime.fromtimestamp(created_at_ms / 1000.0, tz=timezone.utc)
                posted_at_iso = dt.isoformat()
                date_kind = "created"
            except (ValueError, OSError, OverflowError):
                posted_at_iso = None
                date_kind = None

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
            "date_kind": date_kind,
            "department": dept_str,
        }


def fetch(config: Any) -> List[Dict[str, Any]]:
    return LeverAdapter().fetch(config)


def normalize(raw: Dict[str, Any]) -> Dict[str, Any]:
    return LeverAdapter().normalize(raw)
