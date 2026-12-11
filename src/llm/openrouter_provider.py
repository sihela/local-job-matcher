"""OpenRouter backend provider implementation with privacy safeguards and PII scanning."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional
import httpx
from src.config import AppConfig, LLMStepConfig
from src.db import Database
from src.llm.base import (
    BaseLLMProvider,
    LLMCallMetrics,
    LLMResponseError,
    LLMTimeoutError,
    strip_think_blocks,
)
from src.models import CVProfile

logger = logging.getLogger("jobmatcher.llm.openrouter")

_WARNED_PRIVACY = False

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(
    r"(?<!\w)("
    r"\+\d{1,3}[\s.-]?(?:\(?\d{1,4}\)?[\s.-]?){1,3}\d{3,4}"
    r"|\(\d{2,4}\)[\s.-]?\d{3,4}[\s.-]?\d{3,4}"
    r"|\d{3,4}[\s.-]\d{3,4}[\s.-]\d{2,4}"
    r"|\b\d{10,15}\b"
    r")(?!\w)"
)
_URL_RE = re.compile(
    r"(?:https?://[^\s]+|"
    r"\b(?:www\.|linkedin\.com/in/|github\.com/|gitlab\.com/|x\.com/|twitter\.com/)[^\s]+)",
    re.IGNORECASE,
)


class OpenRouterConfirmationError(RuntimeError):
    """Raised when required user confirmation for OpenRouter third-party data transfer is missing or declined."""


def _text_has_pii_pattern(text: str) -> bool:
    if not text:
        return False
    return bool(_EMAIL_RE.search(text) or _PHONE_RE.search(text) or _URL_RE.search(text))


def scan_profile_for_pii(profile: CVProfile | Dict[str, Any]) -> List[str]:
    """
    Scan profile fields for email-like, phone-like, or URL-like patterns.

    Returns a list of offending field names (never returns the matched values).
    """
    data = profile.model_dump() if isinstance(profile, CVProfile) else dict(profile)
    flagged_fields: List[str] = []

    for field_name, value in data.items():
        if isinstance(value, str):
            if _text_has_pii_pattern(value):
                flagged_fields.append(field_name)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, str) and _text_has_pii_pattern(item):
                    flagged_fields.append(field_name)
                    break

    return flagged_fields


def warn_openrouter_privacy(step: Optional[str] = None) -> None:
    """Print privacy warning to stderr naming what will be sent to OpenRouter."""
    global _WARNED_PRIVACY
    if not _WARNED_PRIVACY or step:
        if step == "extract":
            data_desc = "full CV text extracted from your CV file"
        elif step == "score":
            data_desc = "your profile.json fields and job descriptions"
        else:
            data_desc = "CV text (extract) or profile.json fields and job descriptions (score)"

        msg = (
            "\n"
            "========================================================================\n"
            "[PRIVACY WARNING] You are using the OpenRouter third-party backend.\n"
            f"Data sent in this step: {data_desc}.\n"
            "Provider data-retention and training policies vary by model and provider\n"
            "and must be checked in your OpenRouter settings.\n"
            "Recommendation: remove name, email, phone, and address from profile.json\n"
            "first, and avoid using OpenRouter for CV extraction.\n"
            "========================================================================\n"
        )
        sys.stderr.write(msg)
        logger.warning("OpenRouter privacy warning issued for step=%s.", step or "general")
        _WARNED_PRIVACY = True


def confirm_openrouter_usage(
    step: str,
    config: AppConfig,
    *,
    profile: Optional[CVProfile] = None,
    yes: bool = False,
    interactive: Optional[bool] = None,
    prompt_fn: Optional[Callable[[str], str]] = None,
) -> None:
    """
    Enforce OpenRouter third-party safeguards before any OpenRouter API call:
    1. Print warning naming what will be sent.
    2. Require confirmation unless `--yes` or `llm.acknowledge_third_party: true`.
    3. If `profile` is provided, scan it for email/phone/URL patterns; if found,
       display ONLY the field names and require explicit confirmation.
    """
    warn_openrouter_privacy(step=step)
    is_interactive = interactive if interactive is not None else bool(sys.stdin.isatty())
    ask = prompt_fn or input

    acknowledged = bool(yes or config.llm.acknowledge_third_party)
    if not acknowledged:
        if not is_interactive:
            raise OpenRouterConfirmationError(
                "OpenRouter requires confirmation before sending data to third-party servers. "
                "Re-run with `--yes` or set `llm.acknowledge_third_party: true` in config.yaml."
            )
        answer = ask("Proceed with sending this data to OpenRouter? [y/N]: ").strip().lower()
        if answer not in ("y", "yes"):
            raise OpenRouterConfirmationError("Aborted by user before sending data to OpenRouter.")

    if profile is not None:
        flagged = scan_profile_for_pii(profile)
        if flagged:
            fields_list = ", ".join(flagged)
            sys.stderr.write(
                f"\n[PRIVACY ALERT] Potential email, phone, or profile URL pattern detected in "
                f"profile.json fields: {fields_list}\n"
                "Please remove personal contact details before sending to OpenRouter.\n"
            )
            logger.warning("PII-pattern scan flagged %d profile field(s).", len(flagged))
            if not yes:
                if not is_interactive:
                    raise OpenRouterConfirmationError(
                        f"Refusing to send profile.json with potential PII patterns in fields "
                        f"({fields_list}) in non-interactive mode. Remove them or pass `--yes`."
                    )
                answer = ask(
                    f"Fields ({fields_list}) may contain contact details or URLs. "
                    "Send anyway? [y/N]: "
                ).strip().lower()
                if answer not in ("y", "yes"):
                    raise OpenRouterConfirmationError(
                        "Aborted by user due to potential PII patterns in profile.json."
                    )


class OpenRouterProvider(BaseLLMProvider):
    """Optional external LLM provider using OpenRouter API."""

    def __init__(
        self,
        config: AppConfig,
        db: Optional[Database] = None,
        step: str = "score",
        step_config: Optional[LLMStepConfig] = None,
        transport: Optional[httpx.BaseTransport] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        super().__init__(config, db, step=step, step_config=step_config)
        # Key MUST come from OPENROUTER_API_KEY env var only (never config or logs)
        self.api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        self.base_url = self.step_config.base_url.rstrip("/")
        self._model_name = self.step_config.model
        self.temperature = float(self.step_config.temperature)
        self.num_predict = int(self.step_config.num_predict)
        self.timeout_seconds = float(self.step_config.timeout_seconds)
        self.max_total_seconds = float(self.step_config.max_total_seconds)
        self.transport = transport
        self.clock = clock
        self._confirmed = False

    @property
    def model_name(self) -> str:
        return self._model_name

    def check_model_available(self) -> bool:
        """Verify OPENROUTER_API_KEY environment variable is present."""
        warn_openrouter_privacy(step=self.step)
        if not self.api_key:
            msg = (
                "\n[ERROR] OpenRouter API key is missing.\n"
                "Please set the OPENROUTER_API_KEY environment variable.\n"
            )
            sys.stderr.write(msg)
            logger.error("OpenRouter API key missing from environment.")
            return False
        return True

    def _call_openrouter_api(
        self,
        prompt: str,
        system: str,
        schema: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Send chat completion to OpenRouter (never logging API key or request bodies)."""
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY environment variable is required for OpenRouter.")

        self.last_call_truncated = False
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "HTTP-Referer": "https://github.com/sihela/local-job-matcher",
            "X-Title": "Local Job Matcher",
            "Content-Type": "application/json",
        }

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]

        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.num_predict,
            "response_format": {"type": "json_object"},
        }

        timeout_cfg = httpx.Timeout(
            connect=10.0,
            read=self.timeout_seconds,
            write=30.0,
            pool=10.0,
        )
        client_kwargs: Dict[str, Any] = {"timeout": timeout_cfg}
        if self.transport is not None:
            client_kwargs["transport"] = self.transport

        call_start = self.clock()
        try:
            with httpx.Client(**client_kwargs) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                "OpenRouter request timed out",
                timeout_seconds=self.timeout_seconds,
                kind="idle",
            ) from exc

        elapsed = max(1e-6, self.clock() - call_start)
        if elapsed > self.max_total_seconds:
            raise LLMTimeoutError(
                "OpenRouter request exceeded total timeout",
                timeout_seconds=self.max_total_seconds,
                kind="total",
            )

        choices = data.get("choices", [])
        if not choices:
            raise ValueError("OpenRouter returned empty choices list.")

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        gen_tokens = int(usage.get("completion_tokens", 0) or 0)
        finish_reason = str(choices[0].get("finish_reason") or "").strip().lower()
        is_truncated = (finish_reason == "length") or (
            self.num_predict > 0 and gen_tokens >= self.num_predict
        )
        self.last_call_truncated = is_truncated

        prompt_tok_s = prompt_tokens / elapsed if prompt_tokens > 0 else 0.0
        gen_tok_s = gen_tokens / elapsed if gen_tokens > 0 else 0.0
        self.last_metrics = LLMCallMetrics(
            prompt_tokens=prompt_tokens,
            gen_tokens=gen_tokens,
            prompt_tok_s=prompt_tok_s,
            gen_tok_s=gen_tok_s,
            elapsed_seconds=elapsed,
        )
        logger.info(
            "OpenRouter generation (%s): prompt=%d tok, gen=%d tok, elapsed=%.2fs",
            self.model_name,
            prompt_tokens,
            gen_tokens,
            elapsed,
        )

        content = choices[0].get("message", {}).get("content", "")
        cleaned = strip_think_blocks(content)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as exc:
            if is_truncated:
                raise LLMResponseError(
                    f"OpenRouter output truncated at num_predict ({gen_tokens}/{self.num_predict})",
                    reason="truncated at num_predict",
                ) from exc
            raise

    def call_json_with_retry(
        self,
        prompt: str,
        system: str,
        schema: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Call OpenRouter with retry and exponential backoff (never retries on timeout)."""
        max_attempts = 3
        delay = 1.0
        last_exc: Optional[Exception] = None
        self.last_retry_seconds = 0.0

        for attempt in range(1, max_attempts + 1):
            attempt_start = self.clock()
            try:
                return self._call_openrouter_api(prompt, system, schema)
            except LLMTimeoutError:
                raise
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "OpenRouter attempt %d/%d failed (%s). Backing off for %.1fs...",
                    attempt,
                    max_attempts,
                    type(exc).__name__,
                    delay,
                )
                if attempt < max_attempts:
                    time.sleep(delay)
                    delay *= 2
                    self.last_retry_seconds += max(0.0, self.clock() - attempt_start)

        raise RuntimeError(f"OpenRouter call failed after retries: {type(last_exc).__name__}") from last_exc
