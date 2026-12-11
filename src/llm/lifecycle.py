"""Ollama model lifecycle manager (ensures at most one loaded model at a time)."""

from __future__ import annotations

import logging
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import httpx

logger = logging.getLogger("jobmatcher.llm.lifecycle")


def _is_zero_keep_alive(keep_alive: str | int) -> bool:
    if isinstance(keep_alive, (int, float)):
        return keep_alive == 0
    s = str(keep_alive).strip().lower()
    return s in ("0", "0s", "0m", "0h")


def _model_matches_tag(configured: str, installed_models: List[str]) -> bool:
    configured_alt = f"{configured}:latest" if ":" not in configured else configured
    return any(
        m == configured or m == configured_alt or m.startswith(f"{configured}:")
        for m in installed_models
    )


def query_ollama_ps(
    host: str,
    transport: Optional[httpx.BaseTransport] = None,
) -> List[Dict[str, Any]]:
    """Query Ollama /api/ps for currently loaded models and VRAM usage (returns [] on error)."""
    base_host = host.rstrip("/")
    url = f"{base_host}/api/ps"
    client_kwargs: Dict[str, object] = {"timeout": 3.0}
    if transport is not None:
        client_kwargs["transport"] = transport

    try:
        with httpx.Client(**client_kwargs) as client:  # type: ignore[arg-type]
            resp = client.get(url)
            if resp.status_code != 200:
                return []
            data = resp.json()
            models = data.get("models", [])
            return models if isinstance(models, list) else []
    except Exception:
        return []


def get_ollama_running_model_info(
    host: str,
    model_name: str,
    transport: Optional[httpx.BaseTransport] = None,
) -> Optional[Tuple[int, int]]:
    """
    Return `(size_bytes, size_vram_bytes)` for `model_name` from Ollama `/api/ps`,
    or `None` if not provided by the API.
    """
    ps_models = query_ollama_ps(host, transport=transport)
    if not ps_models:
        return None

    alt = f"{model_name}:latest" if ":" not in model_name else model_name
    matched_entry: Optional[Dict[str, Any]] = None
    for entry in ps_models:
        if not isinstance(entry, dict):
            continue
        names = [str(entry.get("name") or ""), str(entry.get("model") or "")]
        if model_name in names or alt in names:
            matched_entry = entry
            break
    if matched_entry is None:
        for entry in ps_models:
            if not isinstance(entry, dict):
                continue
            names = [n for n in (str(entry.get("name") or ""), str(entry.get("model") or "")) if n]
            if _model_matches_tag(model_name, names):
                matched_entry = entry
                break

    if matched_entry is None:
        return None

    try:
        size = int(matched_entry.get("size") or 0)
        size_vram = int(matched_entry.get("size_vram") or 0)
    except (TypeError, ValueError):
        return None

    if size <= 0:
        return None
    return size, max(0, size_vram)


def check_ollama_models_available(
    host: str,
    model_names: List[str],
    transport: Optional[httpx.BaseTransport] = None,
) -> Tuple[bool, List[str]]:
    """
    Check Ollama /api/tags for all required models.

    Prints `ollama pull <name>` to stderr for each missing model.
    Returns (all_available, missing_models).
    """
    base_host = host.rstrip("/")
    url = f"{base_host}/api/tags"
    client_kwargs: Dict[str, object] = {"timeout": 5.0}
    if transport is not None:
        client_kwargs["transport"] = transport

    try:
        with httpx.Client(**client_kwargs) as client:  # type: ignore[arg-type]
            resp = client.get(url)
            if resp.status_code != 200:
                logger.error("Failed to connect to Ollama at %s (HTTP %d)", base_host, resp.status_code)
                return False, list(model_names)
            data = resp.json()
    except Exception as exc:
        msg = (
            f"\n[ERROR] Could not connect to Ollama daemon at {base_host}: {exc}\n"
            f"Ensure Ollama is running (`ollama serve`).\n"
        )
        sys.stderr.write(msg)
        logger.error("Ollama connection failed: %s", exc)
        return False, list(model_names)

    installed = [m.get("name", "") for m in data.get("models", [])]
    missing: List[str] = []
    for name in model_names:
        if not _model_matches_tag(name, installed):
            missing.append(name)
            msg = (
                f"\n[ERROR] Configured Ollama model '{name}' is not installed.\n"
                f"Please run the following command to pull it:\n\n"
                f"    ollama pull {name}\n"
            )
            sys.stderr.write(msg)
            logger.error("Ollama model '%s' not installed.", name)

    return len(missing) == 0, missing


class ModelLifecycleManager:
    """
    Tracks Ollama models loaded by this tool so that:
    - Only one model is kept loaded at a time across steps/comparisons.
    - Consecutive calls to the same model keep it loaded via config keep_alive.
    - On switching to a different model, the previous tool-loaded model is unloaded.
    - At the end of a command (when unload_after_run is True), only models loaded by
      this tool are unloaded.
    """

    def __init__(
        self,
        transport: Optional[httpx.BaseTransport] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.transport = transport
        self.clock = clock
        self.loaded_models: List[Tuple[str, str]] = []
        self.active_model: Optional[Tuple[str, str]] = None
        self._pending_unload_seconds: float = 0.0

    def consume_unload_seconds(self) -> float:
        """Return and reset accumulated wall time from explicit unload/preload requests."""
        val = self._pending_unload_seconds
        self._pending_unload_seconds = 0.0
        return val

    def before_model_use(self, host: str, model: str) -> None:
        """If a different tool-loaded model is currently active, unload it first."""
        norm_host = host.rstrip("/")
        target = (norm_host, model)
        if self.active_model is not None and self.active_model != target:
            prev_host, prev_model = self.active_model
            self.unload_model(prev_host, prev_model)

    def mark_loaded(self, host: str, model: str, keep_alive: str | int = "10m") -> None:
        """Record that this tool sent a generation request loading (host, model)."""
        norm_host = host.rstrip("/")
        target = (norm_host, model)
        if _is_zero_keep_alive(keep_alive):
            if target in self.loaded_models:
                self.loaded_models.remove(target)
            if self.active_model == target:
                self.active_model = None
            return

        if target not in self.loaded_models:
            self.loaded_models.append(target)
        self.active_model = target

    def unload_model(self, host: str, model: str) -> bool:
        """Send Ollama unload request (keep_alive=0, no prompt) for a tool-loaded model."""
        norm_host = host.rstrip("/")
        target = (norm_host, model)
        url = f"{norm_host}/api/generate"
        payload = {"model": model, "keep_alive": 0}
        client_kwargs: Dict[str, object] = {"timeout": 10.0}
        if self.transport is not None:
            client_kwargs["transport"] = self.transport

        ok = False
        t0 = self.clock()
        try:
            with httpx.Client(**client_kwargs) as client:  # type: ignore[arg-type]
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                ok = True
                logger.info("Unloaded Ollama model '%s'", model)
        except Exception as exc:
            logger.warning("Failed to unload Ollama model '%s': %s", model, exc)
        finally:
            self._pending_unload_seconds += max(0.0, self.clock() - t0)
            if target in self.loaded_models:
                self.loaded_models.remove(target)
            if self.active_model == target:
                self.active_model = None
        return ok

    def unload_all(self) -> int:
        """Unload all models currently tracked as loaded by this tool."""
        unloaded = 0
        for host, model in list(self.loaded_models):
            if self.unload_model(host, model):
                unloaded += 1
        return unloaded
