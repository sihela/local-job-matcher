"""Progress indicators for LLM calls (Rich spinner in TTY, 15s status lines in non-TTY)."""

from __future__ import annotations

import sys
import time
from typing import Callable, Optional, TextIO
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
)


def _format_eta(seconds: Optional[float]) -> str:
    if seconds is None or seconds < 0:
        return "--"
    secs = int(round(seconds))
    if secs < 60:
        return f"{secs}s"
    mins, rem = divmod(secs, 60)
    if mins < 60:
        return f"{mins}m {rem:02d}s"
    hours, mins = divmod(mins, 60)
    return f"{hours}h {mins:02d}m"


class LLMProgressTracker:
    """
    Tracks progress for single or batch LLM calls.

    - In TTY mode: displays Rich spinner, model name, elapsed seconds,
      tokens generated so far, and for batches the job counter + ETA.
    - In non-TTY mode: prints a single status line every `status_interval` seconds (default 15s).
    - Never prints prompt or response text.
    """

    def __init__(
        self,
        model_name: str,
        total_jobs: Optional[int] = None,
        description: str = "Generating",
        is_tty: Optional[bool] = None,
        status_interval: float = 15.0,
        clock: Callable[[], float] = time.monotonic,
        output_stream: Optional[TextIO] = None,
    ):
        self.model_name = model_name
        self.total_jobs = total_jobs
        self.description = description
        self.output_stream = output_stream or sys.stdout
        self.is_tty = is_tty if is_tty is not None else bool(getattr(self.output_stream, "isatty", lambda: False)())
        self.status_interval = status_interval
        self.clock = clock

        self._start_time: float = 0.0
        self._last_status_time: float = 0.0
        self._tokens: int = 0
        self._completed_jobs: int = 0
        self._current_job: int = 0
        self._batch_start_time: float = 0.0

        self._progress: Optional[Progress] = None
        self._task_id: Optional[TaskID] = None

    def __enter__(self) -> "LLMProgressTracker":
        now = self.clock()
        self._start_time = now
        self._batch_start_time = now
        self._last_status_time = now

        if self.is_tty:
            console = Console(file=self.output_stream)
            columns = [
                SpinnerColumn(),
                TextColumn("[bold cyan]{task.fields[model_name]}[/bold cyan]"),
                TextColumn("{task.description}"),
            ]
            if self.total_jobs is not None:
                columns.append(BarColumn())
                columns.append(TextColumn("{task.completed}/{task.total}"))
                columns.append(TextColumn("ETA: {task.fields[eta]}"))
            columns.extend(
                [
                    TextColumn("{task.fields[tokens]} tok"),
                    TimeElapsedColumn(),
                ]
            )
            self._progress = Progress(*columns, console=console, transient=False)
            self._progress.start()
            self._task_id = self._progress.add_task(
                self._build_description(),
                total=self.total_jobs,
                model_name=self.model_name,
                tokens=0,
                eta="--",
            )
        elif self.total_jobs is None and self.description:
            self.output_stream.write(
                f"[progress] model={self.model_name} {self.description}\n"
            )
            self.output_stream.flush()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._progress is not None:
            self._progress.stop()
            self._progress = None
            self._task_id = None

    def _build_description(self) -> str:
        if self.total_jobs is not None:
            idx = max(1, self._current_job) if self._completed_jobs < self.total_jobs else self.total_jobs
            return f"{self.description} ({idx}/{self.total_jobs})"
        return self.description

    def _compute_eta_seconds(self, now: float) -> Optional[float]:
        if self.total_jobs is None or self._completed_jobs <= 0:
            return None
        remaining = max(0, self.total_jobs - self._completed_jobs)
        if remaining == 0:
            return 0.0
        elapsed_batch = max(0.0, now - self._batch_start_time)
        avg_per_job = elapsed_batch / self._completed_jobs
        return avg_per_job * remaining

    def start_job(self, job_index: int) -> None:
        """Mark the start of a job in a batch (1-based index)."""
        self._current_job = job_index
        self._tokens = 0
        now = self.clock()
        if self._progress is not None and self._task_id is not None:
            self._progress.update(
                self._task_id,
                description=self._build_description(),
                tokens=0,
                eta=_format_eta(self._compute_eta_seconds(now)),
            )
        else:
            self._maybe_print_status_line(now)

    def on_token(self, tokens_generated: int) -> None:
        """Update token count during streaming generation."""
        self._tokens = tokens_generated
        now = self.clock()
        if self._progress is not None and self._task_id is not None:
            self._progress.update(
                self._task_id,
                tokens=self._tokens,
                eta=_format_eta(self._compute_eta_seconds(now)),
            )
        else:
            self._maybe_print_status_line(now)

    def finish_job(self) -> None:
        """Mark one job in a batch as completed and update ETA."""
        self._completed_jobs += 1
        now = self.clock()
        if self._progress is not None and self._task_id is not None:
            self._progress.update(
                self._task_id,
                completed=self._completed_jobs,
                description=self._build_description(),
                tokens=self._tokens,
                eta=_format_eta(self._compute_eta_seconds(now)),
            )
        else:
            self._maybe_print_status_line(now)

    def _maybe_print_status_line(self, now: Optional[float] = None) -> None:
        """In non-TTY mode, print one status line every `status_interval` seconds."""
        if self.is_tty:
            return
        cur = self.clock() if now is None else now
        if cur - self._last_status_time >= self.status_interval:
            self._last_status_time = cur
            elapsed = max(0.0, cur - self._start_time)
            parts = [
                f"[progress] model={self.model_name}",
            ]
            if self.total_jobs is not None:
                job_idx = min(self.total_jobs, max(1, self._current_job))
                parts.append(f"job={job_idx}/{self.total_jobs}")
                eta_str = _format_eta(self._compute_eta_seconds(cur))
                parts.append(f"eta={eta_str}")
            elif self.description:
                parts.append(self.description)
            parts.append(f"tokens={self._tokens}")
            parts.append(f"elapsed={elapsed:.1f}s")
            self.output_stream.write(" ".join(parts) + "\n")
            self.output_stream.flush()
