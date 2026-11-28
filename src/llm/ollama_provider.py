"""Ollama backend provider implementation."""

from __future__ import annotations

import json
import logging
import sys
from typing import Any, Dict, Optional
import httpx
from src.config import AppConfig
from src.db import Database
from src.llm.base import BaseLLMProvider

logger = logging.getLogger("jobmatcher.llm.ollama")


class OllamaProvider(BaseLLMProvider):
    """Local LLM provider using Ollama API."""

    def __init__(self, config: AppConfig, db: Optional[Database] = None):
        super().__init__(config, db)
        self.host = config.llm.ollama.host.rstrip("/")
        self._model_name = config.llm.ollama.model
        self.num_ctx = config.llm.ollama.num_ctx
        self.num_predict = config.llm.ollama.num_predict
        self.temperature = config.llm.ollama.temperature

    @property
    def model_name(self) -> str:
        return self._model_name

    def check_model_available(self) -> bool:
        """
        Verify that configured model is installed in Ollama.

        Prints 'ollama pull <model>' if missing and returns False.
        """
        url = f"{self.host}/api/tags"
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(url)
                if resp.status_code != 200:
                    logger.error("Failed to connect to Ollama at %s (HTTP %d)", self.host, resp.status_code)
                    return False

                data = resp.json()
                models = [m.get("name", "") for m in data.get("models", [])]
                # Match name or name:latest
                configured = self.model_name
                configured_alt = f"{configured}:latest" if ":" not in configured else configured

                is_present = any(
                    m == configured or m == configured_alt or m.startswith(f"{configured}:")
                    for m in models
                )
                if not is_present:
                    msg = (
                        f"\n[ERROR] Configured Ollama model '{configured}' is not installed.\n"
                        f"Please run the following command to pull it:\n\n"
                        f"    ollama pull {configured}\n"
                    )
                    sys.stderr.write(msg)
                    logger.error("Ollama model '%s' not installed.", configured)
                    return False

                logger.info("Ollama model '%s' is verified and ready.", configured)
                return True
        except Exception as exc:
            msg = (
                f"\n[ERROR] Could not connect to Ollama daemon at {self.host}: {exc}\n"
                f"Ensure Ollama is running (`ollama serve`).\n"
            )
            sys.stderr.write(msg)
            logger.error("Ollama connection failed: %s", exc)
            return False

    def _call_ollama_generate(
        self,
        prompt: str,
        system: str,
        schema: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Send generation request to Ollama /api/generate endpoint."""
        url = f"{self.host}/api/generate"
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "prompt": prompt,
            "system": system,
            "stream": False,
            "options": {
                "temperature": 0.0,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
            },
        }
        if schema:
            payload["format"] = schema

        with httpx.Client(timeout=60.0) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()

            # Context budget check: warn if prompt_eval_count is within 10% of num_ctx
            prompt_eval_count = data.get("prompt_eval_count", 0)
            self.config.llm.ollama.verify_context_budget(prompt_eval_count)

            raw_response = data.get("response", "")
            return json.loads(raw_response)

    def call_json_with_retry(
        self,
        prompt: str,
        system: str,
        schema: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Execute request and retry once on JSON parsing or validation error."""
        last_err: Optional[Exception] = None
        for attempt in (1, 2):
            try:
                result = self._call_ollama_generate(prompt, system, schema)
                if isinstance(result, dict):
                    return result
                raise ValueError(f"Expected dict response from Ollama, got {type(result)}")
            except Exception as exc:
                last_err = exc
                logger.warning(
                    "Ollama call attempt %d failed: %s. %s",
                    attempt,
                    exc,
                    "Retrying..." if attempt == 1 else "No more retries.",
                )

        raise RuntimeError(f"Ollama generation failed after retry: {last_err}") from last_err
