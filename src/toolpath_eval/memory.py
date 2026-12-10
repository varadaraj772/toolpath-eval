"""RAM pre-flight checks and bounded trajectory storage.

Evaluation suites can be large. This module provides the two guardrails the CLI and
benchmark runner rely on:

* ``preflight`` refuses to start when free system RAM is below a threshold.
* ``BoundedTrajectoryStore`` writes trajectories to SQLite in bounded batches and runs
  ``gc.collect()`` after each flush, so a long streaming run does not accumulate
  Python objects or open handles.

``MemoryMonitor`` exposes tracemalloc plus RSS growth for the leak regression test.
"""

from __future__ import annotations

import gc
import sqlite3
import tracemalloc
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
from pydantic import BaseModel, ConfigDict, Field

from .runner import Trajectory

DEFAULT_MIN_FREE_RAM_MB = 512


class InsufficientMemoryError(RuntimeError):
    """Raised when free RAM is below the configured threshold."""


class MemoryStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_mb: float
    available_mb: float
    used_percent: float
    threshold_mb: float
    ok: bool


def available_ram_mb() -> float:
    return round(psutil.virtual_memory().available / (1024 * 1024), 1)


def rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024 * 1024), 2)


def preflight(min_free_ram_mb: int = DEFAULT_MIN_FREE_RAM_MB) -> MemoryStatus:
    """Check available RAM before launching an evaluation suite."""

    if min_free_ram_mb < 0:
        raise ValueError("min_free_ram_mb must be >= 0")
    virtual = psutil.virtual_memory()
    available = virtual.available / (1024 * 1024)
    status = MemoryStatus(
        total_mb=round(virtual.total / (1024 * 1024), 1),
        available_mb=round(available, 1),
        used_percent=float(virtual.percent),
        threshold_mb=float(min_free_ram_mb),
        ok=available >= min_free_ram_mb,
    )
    if not status.ok:
        raise InsufficientMemoryError(
            f"only {status.available_mb:.1f} MB RAM available; "
            f"need at least {min_free_ram_mb} MB. Close other workloads or lower "
            "--min-free-ram-mb."
        )
    return status


class RunSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    model: str = ""
    suite_id: str = ""
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    config: dict[str, Any] = Field(default_factory=dict)


class BoundedTrajectoryStore:
    """Incremental SQLite persistence with a bounded in-memory buffer."""

    def __init__(
        self,
        path: str | Path,
        *,
        batch_size: int = 32,
        gc_after_flush: bool = True,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.batch_size = batch_size
        self.gc_after_flush = gc_after_flush
        self.flush_count = 0
        self._buffer: list[Trajectory] = []
        self._connection = sqlite3.connect(self.path)
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA synchronous=NORMAL")
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                model TEXT,
                suite_id TEXT,
                config_json TEXT
            );
            CREATE TABLE IF NOT EXISTS trajectories (
                run_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                passed INTEGER NOT NULL,
                failure_mode TEXT,
                duration_ms REAL NOT NULL,
                total_tokens INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (run_id, task_id)
            );
            CREATE INDEX IF NOT EXISTS idx_trajectories_run
                ON trajectories (run_id);
            """
        )
        self._connection.commit()

    def __enter__(self) -> BoundedTrajectoryStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def start_run(self, summary: RunSummary) -> None:
        self._connection.execute(
            "INSERT OR REPLACE INTO runs (run_id, created_at, model, suite_id, config_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                summary.run_id,
                summary.created_at,
                summary.model,
                summary.suite_id,
                _json_dumps(summary.config),
            ),
        )
        self._connection.commit()

    def add(self, trajectory: Trajectory) -> None:
        self._buffer.append(trajectory)
        if len(self._buffer) >= self.batch_size:
            self.flush()

    def flush(self) -> int:
        if not self._buffer:
            return 0
        rows = [
            (
                trajectory.run_id,
                trajectory.task_id,
                int(trajectory.passed),
                trajectory.failure_mode,
                trajectory.duration_ms,
                trajectory.usage.total_tokens,
                trajectory.model_dump_json(),
            )
            for trajectory in self._buffer
        ]
        self._connection.executemany(
            "INSERT OR REPLACE INTO trajectories "
            "(run_id, task_id, passed, failure_mode, duration_ms, total_tokens, payload_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        self._connection.commit()
        flushed = len(rows)
        self._buffer.clear()
        self.flush_count += 1
        if self.gc_after_flush:
            gc.collect()
        return flushed

    def count(self, run_id: str | None = None) -> int:
        if run_id is None:
            cursor = self._connection.execute("SELECT COUNT(*) FROM trajectories")
        else:
            cursor = self._connection.execute(
                "SELECT COUNT(*) FROM trajectories WHERE run_id = ?", (run_id,)
            )
        return int(cursor.fetchone()[0])

    def iter_trajectories(self, run_id: str) -> Iterator[Trajectory]:
        self.flush()
        cursor = self._connection.execute(
            "SELECT payload_json FROM trajectories WHERE run_id = ? ORDER BY task_id",
            (run_id,),
        )
        for (payload,) in cursor:
            yield Trajectory.model_validate_json(payload)

    def close(self) -> None:
        self.flush()
        self._connection.close()


def _json_dumps(value: Any) -> str:
    import json

    return json.dumps(value, sort_keys=True, default=str)


class MemoryGrowth(BaseModel):
    model_config = ConfigDict(extra="forbid")

    traced_start_bytes: int
    traced_current_bytes: int
    traced_peak_bytes: int
    traced_growth_bytes: int
    rss_start_mb: float
    rss_current_mb: float
    rss_growth_mb: float


class MemoryMonitor:
    """Context manager that records tracemalloc and RSS growth."""

    def __init__(self) -> None:
        self._was_tracing = False
        self._traced_start = 0
        self._traced_mark = 0
        self._peak = 0
        self._rss_start = 0.0
        self._rss_mark = 0.0

    def __enter__(self) -> MemoryMonitor:
        self._was_tracing = tracemalloc.is_tracing()
        if not self._was_tracing:
            tracemalloc.start()
        gc.collect()
        self._traced_start = tracemalloc.get_traced_memory()[0]
        self._traced_mark = self._traced_start
        self._peak = tracemalloc.get_traced_memory()[1]
        self._rss_start = rss_mb()
        self._rss_mark = self._rss_start
        return self

    def mark(self) -> None:
        """Reset the baseline after warm-up."""

        gc.collect()
        self._traced_mark = tracemalloc.get_traced_memory()[0]
        self._peak = tracemalloc.get_traced_memory()[1]
        self._rss_mark = rss_mb()

    def growth(self) -> MemoryGrowth:
        current, peak = tracemalloc.get_traced_memory()
        self._peak = max(self._peak, peak)
        return MemoryGrowth(
            traced_start_bytes=self._traced_mark,
            traced_current_bytes=current,
            traced_peak_bytes=self._peak,
            traced_growth_bytes=current - self._traced_mark,
            rss_start_mb=self._rss_mark,
            rss_current_mb=rss_mb(),
            rss_growth_mb=round(rss_mb() - self._rss_mark, 2),
        )

    def __exit__(self, *exc: object) -> None:
        if not self._was_tracing:
            tracemalloc.stop()


__all__ = [
    "DEFAULT_MIN_FREE_RAM_MB",
    "BoundedTrajectoryStore",
    "InsufficientMemoryError",
    "MemoryGrowth",
    "MemoryMonitor",
    "MemoryStatus",
    "RunSummary",
    "available_ram_mb",
    "preflight",
    "rss_mb",
]
