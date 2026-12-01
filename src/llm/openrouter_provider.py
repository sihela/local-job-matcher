"""OpenRouter backend provider implementation."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from typing import Any, Dict, Optional
import httpx
from src.config import AppConfig
from src.db import Database
from src.llm.base import BaseLLMProvider

logger = logging.getLogger("jobmatcher.llm.openrouter")

_WARNED_PRIVACY = False


def warn_openrouter_privacy() -> None:
    """Print privacy warning to user before sending data to OpenRouter."""
    global _WARNED_PRIVACY
    if not _WARNED_PRIVACY:
        msg = (
            "\n"
            "========================================================================\n"
            "[PRIVACY WARNING] You are using the OpenRouter backend.\n"
            "Your CV and job listing information will be transmitted over the network\n"
            "to external third-party servers. If you require local privacy, switch to\n"
            "Ollama in config.yaml.\n"
            "========================================================================\n"
        )
        sys.stderr.write(msg)
        logger.warning("OpenRouter privacy warning issued: CV data leaves local machine.")
        _WARNED_PRIVACY = True


class OpenRouterProvider(BaseLLMProvider):
    """Optional external LLM provider using OpenRouter API."""

    def __init__(self, config: AppConfig, db: Optional[Database] = None):
        super().__init__(config, db)
        self.api_key = (
            os.environ.get("OPENROUTER_API_KEY") or config.llm.openrouter.api_key
        ).strip()
        self.base_url = config.llm.openrouter.base_url.rstrip("/")
        self._model_name = config.llm.openrouter.model

    @property
    def model_name(self) -> str:
        return self._model_name

    def check_model_available(self) -> bool:
        """Verify API key is present."""
        warn_openrouter_privacy()
        if not self.api_key:
            msg = (
                "\n[ERROR] OpenRouter API key is missing.\n"
                "Please set OPENROUTER_API_KEY environment variable or specify it in config.yaml.\n"
            )
            sys.stderr.write(msg)
            logger.error("OpenRouter API key missing.")
            return False
        return True

    def _call_openrouter_api(
        self,
        prompt: str,
        system: str,
        schema: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Send chat completion to OpenRouter."""
        warn_openrouter_privacy()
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
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }

        with httpx.Client(timeout=45.0) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices", [])
            if not choices:
                raise ValueError("OpenRouter returned empty choices list.")

            content = choices[0].get("message", {}).get("content", "")
            return json.loads(content)

    def call_json_with_retry(
        self,
        prompt: str,
        system: str,
        schema: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Call OpenRouter with retry and exponential backoff."""
        max_attempts = 3
        delay = 1.0
        last_exc: Optional[Exception] = None

        for attempt in range(1, max_attempts + 1):
            try:
                return self._call_openrouter_api(prompt, system, schema)
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "OpenRouter attempt %d/%d failed: %s. Backing off for %.1fs...",
                    attempt,
                    max_attempts,
                    exc,
                    delay,
                )
                if attempt < max_attempts:
                    time.sleep(delay)
                    delay *= 2

        raise RuntimeError(f"OpenRouter call failed after retries: {last_exc}") from last_exc
