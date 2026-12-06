"""Shared HTTP retry, caching, throttling, and slug validation helpers for job source adapters."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
from urllib.parse import quote
import httpx

from src.db import Database

SLUG_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
RETRYABLE_STATUS_CODES = (429, 500, 502, 503, 504)


def extract_companies(config: Any, source_key: str) -> List[Any]:
    """Extract configured company slugs from AppConfig, sub-config, list, or dict."""
    if hasattr(config, "sources") and hasattr(config.sources, source_key):
        return list(getattr(config.sources, source_key).companies)
    if hasattr(config, "companies"):
        return list(config.companies)
    if isinstance(config, list):
        return list(config)
    if isinstance(config, dict):
        return list(config.get("companies", []))
    return []


def validate_slugs(
    raw_companies: Iterable[Any],
    logger: logging.Logger,
    source_name: str,
) -> List[str]:
    """
    Validate and deduplicate company slugs preserving order and case.

    - Strips whitespace only (never lowercases).
    - Skips non-strings, empty strings, and duplicates.
    - Rejects slugs not matching ^[A-Za-z0-9_-]+$ with a warning.
    """
    valid_slugs: List[str] = []
    seen_slugs: set[str] = set()
    for c in raw_companies:
        if not isinstance(c, str):
            continue
        s = c.strip()
        if not s or s in seen_slugs:
            continue
        seen_slugs.add(s)
        if not SLUG_PATTERN.match(s):
            logger.warning("Invalid %s slug '%s', skipping without request", source_name, s)
            continue
        valid_slugs.append(s)
    return valid_slugs


def quote_slug(slug: str) -> str:
    """URL-quote a validated slug."""
    return quote(slug, safe="")


def make_http_client(
    user_agent: str,
    transport: Optional[httpx.BaseTransport] = None,
    timeout: float = 15.0,
) -> httpx.Client:
    """Construct a configured httpx.Client with standard headers and optional transport."""
    headers = {
        "User-Agent": user_agent,
        "Accept": "application/json",
    }
    client_kwargs: Dict[str, Any] = {
        "headers": headers,
        "timeout": timeout,
    }
    if transport is not None:
        client_kwargs["transport"] = transport
    return httpx.Client(**client_kwargs)


def get_with_retry(
    client: httpx.Client,
    url: str,
    sleep: Callable[[float], None],
    logger: logging.Logger,
    source_name: str = "job source",
    max_retries: int = 3,
) -> Optional[httpx.Response]:
    """
    Execute HTTP GET with max 3 retries on retryable errors.

    Retries on HTTP 429, 500, 502, 503, 504 and httpx.TransportError.
    Exponential backoff starting at 1.0s, honoring numeric Retry-After, capped at 30s.
    """
    backoff = 1.0

    for attempt in range(max_retries + 1):
        try:
            resp = client.get(url)
            if resp.status_code == 200:
                return resp
            elif resp.status_code in RETRYABLE_STATUS_CODES:
                if attempt < max_retries:
                    wait_time = backoff
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after:
                        try:
                            wait_time = float(retry_after)
                        except (ValueError, TypeError):
                            pass
                    wait_time = max(0.0, min(wait_time, 30.0))
                    logger.warning(
                        "%s HTTP %d for %s. Retrying in %.1fs (attempt %d/%d)...",
                        source_name,
                        resp.status_code,
                        url,
                        wait_time,
                        attempt + 1,
                        max_retries,
                    )
                    sleep(wait_time)
                    backoff = min(backoff * 2, 30.0)
                    continue
                else:
                    logger.warning(
                        "%s request to %s failed with status %d after %d retries.",
                        source_name,
                        url,
                        resp.status_code,
                        max_retries,
                    )
                    return None
            elif resp.status_code == 404:
                logger.warning("%s board not found for %s (404)", source_name, url)
                return None
            else:
                logger.warning("%s returned HTTP %d for %s", source_name, resp.status_code, url)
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
                sleep(wait_time)
                backoff = min(backoff * 2, 30.0)
                continue
            else:
                logger.warning(
                    "%s request to %s failed with transport error after %d retries: %s",
                    source_name,
                    url,
                    max_retries,
                    exc,
                )
                return None
        except Exception as exc:
            logger.warning("Unexpected error fetching %s: %s", url, exc)
            return None
    return None


def fetch_json_with_cache(
    client: httpx.Client,
    url: str,
    *,
    db: Optional[Database],
    use_cache: bool,
    cache_ttl_seconds: int,
    rate_limit_delay: float,
    sleep: Callable[[float], None],
    network_requests_made: int,
    validator: Callable[[Any], bool],
    logger: logging.Logger,
    source_name: str,
    invalid_message: str = "Malformed JSON response",
) -> Tuple[Optional[Any], int]:
    """
    Fetch JSON from cache or network with throttling, retries, validation, and cache write.

    Returns (parsed_json_or_none, updated_network_requests_made).
    """
    raw_json: Optional[Any] = None

    # 1. Check HTTP cache
    if use_cache and db is not None:
        cached_data = db.get_http_cache(url, max_age_seconds=cache_ttl_seconds)
        if cached_data:
            try:
                parsed_cache = json.loads(cached_data)
                if validator(parsed_cache):
                    raw_json = parsed_cache
                    logger.debug("Cache hit for %s", url)
            except Exception as err:
                logger.warning("Failed to decode cached data for %s: %s", url, err)

    if raw_json is not None:
        return raw_json, network_requests_made

    # 2. Network request if cache miss
    # Sleep rate_limit_delay only before real network requests (never after cache hits).
    if network_requests_made > 0 and rate_limit_delay > 0:
        sleep(rate_limit_delay)
    network_requests_made += 1

    resp = get_with_retry(
        client=client,
        url=url,
        sleep=sleep,
        logger=logger,
        source_name=source_name,
    )
    if resp is None or resp.status_code != 200:
        return None, network_requests_made

    try:
        parsed = resp.json()
    except ValueError as err:
        logger.warning("Failed to parse JSON response for %s: %s", url, err)
        return None, network_requests_made

    if not validator(parsed):
        logger.warning("%s for %s", invalid_message, url)
        return None, network_requests_made

    if use_cache and db is not None:
        db.set_http_cache(url, resp.status_code, resp.text)

    return parsed, network_requests_made
