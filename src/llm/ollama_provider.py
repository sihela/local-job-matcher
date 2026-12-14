"""Ollama backend provider implementation with streaming, timeouts, think handling, and lifecycle."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable, Dict, Optional
import httpx
from src.config import AppConfig, LLMStepConfig, check_ollama_context_limit
from src.db import Database
from src.llm.base import (
    BaseLLMProvider,
    LLMCallMetrics,
    LLMResponseError,
    LLMTimeoutError,
    WarmupMetrics,
    strip_think_blocks,
)
from src.llm.lifecycle import ModelLifecycleManager, check_ollama_models_available

logger = logging.getLogger("jobmatcher.llm.ollama")


class OllamaProvider(BaseLLMProvider):
    """Local LLM provider using Ollama streaming API."""

    supports_warmup: bool = True

    def __init__(
        self,
        config: AppConfig,
        db: Optional[Database] = None,
        step: str = "score",
        step_config: Optional[LLMStepConfig] = None,
        lifecycle: Optional[ModelLifecycleManager] = None,
        transport: Optional[httpx.BaseTransport] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        super().__init__(config, db, step=step, step_config=step_config)
        self.host = self.step_config.host.rstrip("/")
        self._model_name = self.step_config.model
        self.num_ctx = self.step_config.num_ctx
        self.num_predict = self.step_config.num_predict
        self.temperature = float(self.step_config.temperature)
        self.timeout_seconds = float(self.step_config.timeout_seconds)
        self.max_total_seconds = float(self.step_config.max_total_seconds)
        self.thinking = bool(self.step_config.thinking)
        self.keep_alive = self.step_config.keep_alive
        self.transport = transport
        self.lifecycle = lifecycle or ModelLifecycleManager(transport=transport, clock=clock)
        self.clock = clock
        self._supports_think = True
        self._last_attempt_elapsed = 0.0

    @property
    def model_name(self) -> str:
        return self._model_name

    def check_model_available(self) -> bool:
        """
        Verify that configured model is installed in Ollama.

        Prints 'ollama pull <model>' if missing and returns False.
        """
        ok, _ = check_ollama_models_available(
            self.host,
            [self.model_name],
            transport=self.transport,
        )
        if ok:
            logger.info("Ollama model '%s' is verified and ready.", self.model_name)
        return ok

    def _stream_generate_once(
        self,
        url: str,
        payload: Dict[str, Any],
        include_think: bool,
    ) -> tuple[Optional[Dict[str, Any]], bool]:
        """
        Execute a single streaming /api/generate call.

        Returns (parsed_json_or_none, think_rejected).
        Raises LLMTimeoutError on idle or total timeout.
        """
        self.last_call_truncated = False
        req_payload = dict(payload)
        if include_think and self._supports_think:
            req_payload["think"] = bool(self.thinking)
        else:
            req_payload.pop("think", None)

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
        last_token_time = call_start
        tokens_generated = 0
        response_parts = []
        final_data: Dict[str, Any] = {}
        stream_finished = False

        try:
            with httpx.Client(**client_kwargs) as client:
                with client.stream("POST", url, json=req_payload) as resp:
                    if resp.status_code in (400, 422) and "think" in req_payload:
                        return None, True
                    resp.raise_for_status()

                    # Model is now loaded by this tool
                    self.lifecycle.mark_loaded(self.host, self.model_name, self.keep_alive)

                    for line in resp.iter_lines():
                        now = self.clock()
                        if now - call_start > self.max_total_seconds:
                            raise LLMTimeoutError(
                                "Ollama generation exceeded total timeout",
                                timeout_seconds=self.max_total_seconds,
                                kind="total",
                            )
                        if now - last_token_time > self.timeout_seconds:
                            raise LLMTimeoutError(
                                "Ollama stream stalled with no new tokens",
                                timeout_seconds=self.timeout_seconds,
                                kind="idle",
                            )

                        if not line:
                            continue
                        stripped = line.strip()
                        if not stripped:
                            continue

                        chunk = json.loads(stripped)
                        if chunk.get("error"):
                            raise RuntimeError(f"Ollama API error: {chunk['error']}")

                        piece = chunk.get("response", "")
                        thinking_piece = chunk.get("thinking", "")

                        if piece:
                            response_parts.append(piece)

                        if piece or thinking_piece:
                            tokens_generated += 1
                            last_token_time = self.clock()
                            if self.progress_tracker is not None:
                                self.progress_tracker.on_token(tokens_generated)

                        if chunk.get("done"):
                            final_data = chunk
                            last_token_time = self.clock()
        except httpx.TimeoutException as exc:
            self._last_attempt_elapsed += max(0.0, self.clock() - call_start)
            raise LLMTimeoutError(
                "Ollama request timed out waiting for tokens",
                timeout_seconds=self.timeout_seconds,
                kind="idle",
            ) from exc
        except LLMTimeoutError:
            raise
        except Exception:
            self._last_attempt_elapsed += max(0.0, self.clock() - call_start)
            raise

        raw_elapsed = max(0.0, self.clock() - call_start)
        self._last_attempt_elapsed += raw_elapsed
        stream_finished = True
        elapsed = max(1e-6, raw_elapsed)
        prompt_eval_count = int(final_data.get("prompt_eval_count", 0) or 0)
        eval_count = int(final_data.get("eval_count", tokens_generated) or tokens_generated)
        done_reason = str(final_data.get("done_reason") or "").strip().lower()
        is_truncated = (done_reason == "length") or (
            self.num_predict > 0 and eval_count >= self.num_predict
        )
        self.last_call_truncated = is_truncated

        prompt_eval_dur_ns = float(final_data.get("prompt_eval_duration", 0) or 0)
        eval_dur_ns = float(final_data.get("eval_duration", 0) or 0)
        load_dur_ns = float(final_data.get("load_duration", 0) or 0)
        prompt_eval_seconds = prompt_eval_dur_ns / 1e9 if prompt_eval_dur_ns > 0 else 0.0
        gen_eval_seconds = eval_dur_ns / 1e9 if eval_dur_ns > 0 else 0.0
        load_seconds = load_dur_ns / 1e9 if load_dur_ns > 0 else 0.0

        prompt_tok_s = (
            prompt_eval_count / prompt_eval_seconds
            if prompt_eval_seconds > 0
            else (prompt_eval_count / elapsed if prompt_eval_count > 0 else 0.0)
        )
        gen_tok_s = (
            eval_count / gen_eval_seconds
            if gen_eval_seconds > 0
            else (eval_count / elapsed if eval_count > 0 else 0.0)
        )

        self.last_metrics = LLMCallMetrics(
            prompt_tokens=prompt_eval_count,
            gen_tokens=eval_count,
            prompt_tok_s=prompt_tok_s,
            gen_tok_s=gen_tok_s,
            elapsed_seconds=elapsed,
            prompt_eval_seconds=prompt_eval_seconds,
            gen_eval_seconds=gen_eval_seconds,
            load_seconds=load_seconds,
        )
        logger.info(
            "Ollama generation (%s): prompt=%d tok (prompt_eval_count=%d, %.1f tok/s, %.2fs), gen=%d tok (%.1f tok/s, %.2fs), load=%.2fs, elapsed=%.2fs",
            self.model_name,
            prompt_eval_count,
            prompt_eval_count,
            prompt_tok_s,
            prompt_eval_seconds,
            eval_count,
            gen_tok_s,
            gen_eval_seconds,
            load_seconds,
            elapsed,
        )

        check_ollama_context_limit(prompt_eval_count, self.num_ctx)

        raw_response = "".join(response_parts)
        cleaned = strip_think_blocks(raw_response)
        try:
            return json.loads(cleaned), False
        except json.JSONDecodeError as exc:
            if is_truncated:
                raise LLMResponseError(
                    f"Ollama output truncated at num_predict ({eval_count}/{self.num_predict})",
                    reason="truncated at num_predict",
                ) from exc
            raise

    def _call_ollama_generate(
        self,
        prompt: str,
        system: str,
        schema: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Send streaming generation request to Ollama /api/generate endpoint."""
        self._last_attempt_elapsed = 0.0
        self.lifecycle.before_model_use(self.host, self.model_name)

        url = f"{self.host}/api/generate"
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "prompt": prompt,
            "system": system,
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
            },
        }
        if schema:
            payload["format"] = schema

        parsed, think_rejected = self._stream_generate_once(
            url, payload, include_think=self._supports_think
        )
        if think_rejected:
            logger.warning(
                "Ollama server rejected 'think' parameter; retrying without it."
            )
            self._supports_think = False
            parsed, _ = self._stream_generate_once(url, payload, include_think=False)

        if not isinstance(parsed, dict):
            if self.last_call_truncated:
                raise LLMResponseError(
                    "Ollama output truncated at num_predict before returning dict JSON",
                    reason="truncated at num_predict",
                )
            raise ValueError(f"Expected dict JSON response from Ollama, got {type(parsed)}")
        return parsed

    def _stream_warmup_once(
        self,
        url: str,
        payload: Dict[str, Any],
        include_think: bool,
    ) -> tuple[float, bool]:
        """Execute a single streaming warm-up call with `warmup_timeout_seconds` and `num_predict=1`."""
        req_payload = dict(payload)
        if include_think and self._supports_think:
            req_payload["think"] = bool(self.thinking)
        else:
            req_payload.pop("think", None)

        timeout_cfg = httpx.Timeout(
            connect=10.0,
            read=self.warmup_timeout_seconds,
            write=30.0,
            pool=10.0,
        )
        client_kwargs: Dict[str, Any] = {"timeout": timeout_cfg}
        if self.transport is not None:
            client_kwargs["transport"] = self.transport

        call_start = self.clock()
        last_token_time = call_start
        tokens_generated = 0
        final_data: Dict[str, Any] = {}

        try:
            with httpx.Client(**client_kwargs) as client:
                with client.stream("POST", url, json=req_payload) as resp:
                    if resp.status_code in (400, 422) and "think" in req_payload:
                        return 0.0, True
                    resp.raise_for_status()

                    self.lifecycle.mark_loaded(self.host, self.model_name, self.keep_alive)

                    for line in resp.iter_lines():
                        now = self.clock()
                        if (
                            now - call_start > self.warmup_timeout_seconds
                            or now - last_token_time > self.warmup_timeout_seconds
                        ):
                            raise LLMTimeoutError(
                                "Ollama warm-up timed out while loading model and reading shared prompt",
                                timeout_seconds=self.warmup_timeout_seconds,
                                kind="warmup",
                            )
                        if not line:
                            continue
                        stripped = line.strip()
                        if not stripped:
                            continue
                        chunk = json.loads(stripped)
                        if chunk.get("error"):
                            raise RuntimeError(f"Ollama API error: {chunk['error']}")
                        if chunk.get("response", "") or chunk.get("thinking", ""):
                            tokens_generated += 1
                            last_token_time = self.clock()
                            if self.progress_tracker is not None:
                                self.progress_tracker.on_token(tokens_generated)
                        if chunk.get("done"):
                            final_data = chunk
                            last_token_time = self.clock()
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                "Ollama warm-up timed out while loading model and reading shared prompt",
                timeout_seconds=self.warmup_timeout_seconds,
                kind="warmup",
            ) from exc

        elapsed = max(0.0, self.clock() - call_start)
        prompt_tokens = int(final_data.get("prompt_eval_count", 0) or 0)
        prompt_dur_ns = float(final_data.get("prompt_eval_duration", 0) or 0)
        load_dur_ns = float(final_data.get("load_duration", 0) or 0)
        prompt_eval_s = prompt_dur_ns / 1e9 if prompt_dur_ns > 0 else 0.0
        load_s = load_dur_ns / 1e9 if load_dur_ns > 0 else 0.0
        self.last_warmup_metrics = WarmupMetrics(
            prompt_tokens=prompt_tokens,
            prompt_eval_seconds=prompt_eval_s,
            load_seconds=load_s,
            elapsed_seconds=elapsed,
        )
        return elapsed, False

    def warmup(
        self,
        prompt: str,
        system: str,
        schema: Optional[Dict[str, Any]] = None,
    ) -> float:
        """
        Send one pre-run warm-up request with the static prompt prefix and `num_predict=1`
        under `llm.warmup_timeout_seconds` so model loading and prefix ingestion do not
        trigger the per-job idle timeout. Does not populate per-job `last_metrics`.
        """
        self.lifecycle.before_model_use(self.host, self.model_name)

        url = f"{self.host}/api/generate"
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "prompt": prompt,
            "system": system,
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": 1,
            },
        }
        if schema:
            payload["format"] = schema

        elapsed, think_rejected = self._stream_warmup_once(
            url, payload, include_think=self._supports_think
        )
        if think_rejected:
            logger.warning(
                "Ollama server rejected 'think' parameter during warm-up; retrying without it."
            )
            self._supports_think = False
            elapsed, _ = self._stream_warmup_once(url, payload, include_think=False)

        self._warmed_up = True
        logger.info("Ollama warm-up (%s): elapsed=%.2fs", self.model_name, elapsed)
        return elapsed

    def call_json_with_retry(
        self,
        prompt: str,
        system: str,
        schema: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Execute request and retry once on JSON parsing/validation error (never on timeout)."""
        last_err: Optional[Exception] = None
        self.last_retry_seconds = 0.0
        self.last_swap_unload_seconds = 0.0
        self.lifecycle.consume_unload_seconds()

        for attempt in (1, 2):
            try:
                result = self._call_ollama_generate(prompt, system, schema)
                self.last_swap_unload_seconds += self.lifecycle.consume_unload_seconds()
                if isinstance(result, dict):
                    return result
                raise ValueError(f"Expected dict response from Ollama, got {type(result)}")
            except LLMTimeoutError:
                self.last_swap_unload_seconds += self.lifecycle.consume_unload_seconds()
                raise
            except Exception as exc:
                self.last_swap_unload_seconds += self.lifecycle.consume_unload_seconds()
                if attempt == 1:
                    self.last_retry_seconds += self._last_attempt_elapsed
                last_err = exc
                logger.warning(
                    "Ollama call attempt %d failed (%s). %s",
                    attempt,
                    type(exc).__name__,
                    "Retrying..." if attempt == 1 else "No more retries.",
                )

        raise RuntimeError(f"Ollama generation failed after retry: {type(last_err).__name__}: {last_err}") from last_err
