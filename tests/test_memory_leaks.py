from __future__ import annotations

import gc

import pytest

from toolpath_eval.memory import (
    BoundedTrajectoryStore,
    InsufficientMemoryError,
    MemoryMonitor,
    RunSummary,
    available_ram_mb,
    preflight,
)
from toolpath_eval.mockllm import ScriptedBackend
from toolpath_eval.runner import run_suite


def test_preflight_and_ram_helpers():
    assert available_ram_mb() > 0
    status = preflight(0)
    assert status.ok
    assert status.threshold_mb == 0
    with pytest.raises(InsufficientMemoryError):
        preflight(int(available_ram_mb()) + 10_000)


def test_bounded_store_flushes_and_reads_back(tmp_path, suite):
    backend = ScriptedBackend(suite)
    trajectory = run_suite(
        [suite.scenarios[0]], backend, "mock", "store-run"
    )[0]
    store_path = tmp_path / "trajectories.sqlite3"
    with BoundedTrajectoryStore(store_path, batch_size=3) as store:
        store.start_run(
            RunSummary(run_id="store-run", model="mock", suite_id=suite.suite_id)
        )
        for index in range(10):
            store.add(trajectory.model_copy(update={"task_id": f"task-{index}"}))
        assert store.count() == 9  # three full batches flushed, one buffered
        assert store.flush_count >= 3
        store.flush()
        assert store.count() == 10
        assert store.count("store-run") == 10
        loaded = list(store.iter_trajectories("store-run"))
        assert len(loaded) == 10
        assert loaded[0].model == "mock"
        assert loaded[0].passed is True


def test_memory_stays_flat_across_repeated_trajectories(tmp_path, suite):
    """tracemalloc and RSS must stay flat across repeated trajectory runs."""

    scenario = suite.scenarios[0]
    backend = ScriptedBackend(suite)
    store_path = tmp_path / "leak.sqlite3"

    with BoundedTrajectoryStore(store_path, batch_size=8) as store:
        with MemoryMonitor() as monitor:
            for index in range(5):
                run_suite([scenario], backend, "mock", f"warm-{index}", store=store)
            store.flush()
            monitor.mark()

            for index in range(30):
                run_suite([scenario], backend, "mock", f"run-{index}", store=store)
            store.flush()
            gc.collect()
            growth = monitor.growth()
        stored = store.count()

    assert stored == 35
    assert growth.traced_growth_bytes < 512 * 1024, (
        f"tracemalloc grew by {growth.traced_growth_bytes / 1024:.1f} KiB"
    )
    assert growth.rss_growth_mb < 64.0, (
        f"RSS grew by {growth.rss_growth_mb:.1f} MiB"
    )


def test_monitor_reports_non_negative_peak(tmp_path):
    with MemoryMonitor() as monitor:
        data = [bytearray(1024) for _ in range(10)]
        growth = monitor.growth()
        assert growth.traced_peak_bytes >= growth.traced_current_bytes
        assert growth.rss_current_mb > 0
        del data
