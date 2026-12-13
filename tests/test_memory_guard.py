from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from toolpath_eval import cli
from toolpath_eval.memory import (
    BoundedTrajectoryStore,
    MemoryGuard,
    MemoryGuardConfig,
    MemoryGuardError,
    MemoryGuardReason,
    MemoryGuardStats,
)
from toolpath_eval.mockllm import ScriptedBackend
from toolpath_eval.reporter import load_report, summarize
from toolpath_eval.runner import (
    RunAbortedWarning,
    RunInternalErrorWarning,
    SuiteRunStatus,
    run_suite,
    run_suite_with_status,
)
from toolpath_eval.sandbox import SandboxConfig

MIB = 1024 * 1024


def install_fake_memory(monkeypatch, state: dict[str, float]) -> None:
    """Patch psutil counters with a mutable state dict."""

    def virtual_memory():
        total = 16 * 1024
        available = state["available_mb"]
        return SimpleNamespace(
            total=int(total * MIB),
            available=int(available * MIB),
            percent=round(100.0 * (1 - available / total), 1),
        )

    def swap_memory():
        total = state["swap_total_mb"]
        used = state["swap_used_mb"]
        return SimpleNamespace(
            total=int(total * MIB),
            used=int(used * MIB),
            percent=round(100.0 * used / total, 1) if total else 0.0,
        )

    monkeypatch.setattr("toolpath_eval.memory.psutil.virtual_memory", virtual_memory)
    monkeypatch.setattr("toolpath_eval.memory.psutil.swap_memory", swap_memory)


def healthy_state() -> dict[str, float]:
    return {"available_mb": 4096.0, "swap_total_mb": 8192.0, "swap_used_mb": 100.0}


def test_guard_reason_precedence_and_check(monkeypatch):
    state = healthy_state()
    install_fake_memory(monkeypatch, state)
    config = MemoryGuardConfig(
        min_available_mb=1024,
        max_swap_percent=85,
        max_swap_growth_mb=200,
    )
    guard = MemoryGuard(config)
    assert guard.evaluate().ok

    state["available_mb"] = 512
    status = guard.evaluate()
    assert status.reason == MemoryGuardReason.LOW_AVAILABLE_RAM
    assert status.abort_message().startswith("LOW_AVAILABLE_RAM:")
    with pytest.raises(MemoryGuardError) as excinfo:
        guard.check()
    assert excinfo.value.status.reason == MemoryGuardReason.LOW_AVAILABLE_RAM

    state.update(healthy_state())
    state["swap_used_mb"] = 7600
    swap_guard = MemoryGuard(MemoryGuardConfig(max_swap_percent=85))
    assert swap_guard.evaluate().reason == MemoryGuardReason.SWAP_PRESSURE_HIGH

    state.update(healthy_state())
    growth_guard = MemoryGuard(
        MemoryGuardConfig(max_swap_percent=99, max_swap_growth_mb=200)
    )
    state["swap_used_mb"] = 500
    growth = growth_guard.evaluate()
    assert growth.reason == MemoryGuardReason.SWAP_GROWTH_EXCEEDED
    assert growth.swap_growth_mb == 400.0


def test_disabled_guard_never_aborts(monkeypatch):
    state = healthy_state()
    state["available_mb"] = 1
    install_fake_memory(monkeypatch, state)
    guard = MemoryGuard(MemoryGuardConfig(enabled=False, min_available_mb=1024))
    status = guard.evaluate()
    assert status.ok
    assert status.detail == "memory guard disabled"


def test_run_suite_aborts_between_scenarios_and_preserves_partial(
    monkeypatch, suite, tmp_path
):
    state = healthy_state()
    install_fake_memory(monkeypatch, state)
    guard = MemoryGuard(
        MemoryGuardConfig(
            min_available_mb=1024,
            max_swap_percent=99,
            max_swap_growth_mb=10_000,
        )
    )
    backend = ScriptedBackend(suite)
    store_path = tmp_path / "partial.sqlite3"
    store = BoundedTrajectoryStore(store_path, batch_size=2)

    def progress(scenario, trajectory):
        # Force the after-scenario check to see low RAM.
        state["available_mb"] = 256

    try:
        outcome = run_suite_with_status(
            suite.scenarios[:3],
            backend,
            "mock",
            "partial-run",
            store=store,
            memory_guard=guard,
            progress=progress,
        )
        assert outcome.aborted is True
        assert outcome.completed == 1
        assert outcome.abort_reason is not None
        assert outcome.abort_reason.startswith("LOW_AVAILABLE_RAM:")
        assert outcome.guard is not None
        assert outcome.guard.abort_reason == outcome.abort_reason
        assert store.count() == 1
        stored = list(store.iter_trajectories("partial-run"))
        assert len(stored) == 1
        assert stored[0].task_id == suite.scenarios[0].id
    finally:
        store.close()


def test_guard_aborts_before_turn(monkeypatch, suite):
    calls = {"virtual": 0}

    def virtual_memory():
        calls["virtual"] += 1
        available = 4096 if calls["virtual"] <= 2 else 256
        return SimpleNamespace(
            total=16 * 1024 * MIB,
            available=available * MIB,
            percent=90.0 if available < 1024 else 20.0,
        )

    def swap_memory():
        return SimpleNamespace(
            total=8192 * MIB,
            used=100 * MIB,
            percent=1.2,
        )

    monkeypatch.setattr("toolpath_eval.memory.psutil.virtual_memory", virtual_memory)
    monkeypatch.setattr("toolpath_eval.memory.psutil.swap_memory", swap_memory)
    guard = MemoryGuard(
        MemoryGuardConfig(min_available_mb=1024, max_swap_percent=99)
    )
    outcome = run_suite_with_status(
        [suite.scenarios[0]],
        ScriptedBackend(suite),
        "mock",
        "turn-abort",
        memory_guard=guard,
    )
    assert outcome.aborted is True
    assert outcome.completed == 0
    assert outcome.abort_reason is not None
    assert outcome.abort_reason.startswith("LOW_AVAILABLE_RAM:")
    assert calls["virtual"] >= 3


def test_guard_aborts_on_swap_growth_before_turn(monkeypatch, suite):
    calls = {"swap": 0}

    def virtual_memory():
        return SimpleNamespace(
            total=16 * 1024 * MIB,
            available=4096 * MIB,
            percent=75.0,
        )

    def swap_memory():
        calls["swap"] += 1
        used = 100 if calls["swap"] <= 2 else 900
        return SimpleNamespace(
            total=16384 * MIB,
            used=used * MIB,
            percent=round(100.0 * used / 16384, 1),
        )

    monkeypatch.setattr("toolpath_eval.memory.psutil.virtual_memory", virtual_memory)
    monkeypatch.setattr("toolpath_eval.memory.psutil.swap_memory", swap_memory)
    guard = MemoryGuard(
        MemoryGuardConfig(
            min_available_mb=1024,
            max_swap_percent=99,
            max_swap_growth_mb=100,
        )
    )
    outcome = run_suite_with_status(
        [suite.scenarios[0]],
        ScriptedBackend(suite),
        "mock",
        "swap-abort",
        memory_guard=guard,
    )
    assert outcome.aborted is True
    assert outcome.completed == 0
    assert outcome.abort_reason is not None
    assert outcome.abort_reason.startswith("SWAP_GROWTH_EXCEEDED:")
    assert calls["swap"] >= 3


def test_run_suite_auto_guard_for_live_backend(monkeypatch, suite):
    state = healthy_state()
    state["available_mb"] = 512
    install_fake_memory(monkeypatch, state)
    backend = ScriptedBackend(suite)
    backend.profile = "live"
    outcome = run_suite_with_status(
        [suite.scenarios[0]],
        backend,
        "mock",
        "auto-guard",
        guard_config=MemoryGuardConfig(min_available_mb=1024),
        auto_guard_live=True,
    )
    assert outcome.aborted is True
    assert outcome.completed == 0
    assert outcome.abort_reason is not None
    assert outcome.abort_reason.startswith("LOW_AVAILABLE_RAM:")
    assert outcome.guard is not None


def test_run_suite_wrapper_warns_on_abort(monkeypatch, suite):
    state = healthy_state()
    install_fake_memory(monkeypatch, state)
    guard = MemoryGuard(MemoryGuardConfig(min_available_mb=1024))
    state["available_mb"] = 256
    with pytest.warns(RunAbortedWarning):
        trajectories = run_suite(
            [suite.scenarios[0]],
            ScriptedBackend(suite),
            "mock",
            "wrapper-warning",
            memory_guard=guard,
        )
    assert trajectories == []


def test_internal_error_is_not_recorded_as_agent_failure(suite, tmp_path):
    scenario = suite.scenarios[0].model_copy(deep=True)
    scenario.sandbox = SandboxConfig(sqlite={"app.db": ["THIS IS NOT SQL"]})
    store = BoundedTrajectoryStore(tmp_path / "internal.sqlite3", batch_size=2)
    try:
        outcome = run_suite_with_status(
            [suite.scenarios[0], scenario],
            ScriptedBackend(suite),
            "mock",
            "internal-error",
            store=store,
        )
        assert outcome.aborted is False
        assert outcome.completed == 1
        assert outcome.internal_error is not None
        assert "OperationalError" in outcome.internal_error
        assert outcome.trajectories[0].task_id == suite.scenarios[0].id
        assert store.count() == 1
    finally:
        store.close()

    with pytest.warns(RunInternalErrorWarning):
        trajectories = run_suite(
            [scenario],
            ScriptedBackend(suite),
            "mock",
            "internal-warning",
        )
    assert trajectories == []


def test_persistence_failure_returns_status_and_preserves_completed(
    suite, tmp_path
):
    real_store = BoundedTrajectoryStore(
        tmp_path / "persistence.sqlite3", batch_size=1
    )

    class FailSecondAdd:
        def __init__(self, store):
            self.store = store
            self.calls = 0

        def add(self, trajectory):
            self.calls += 1
            if self.calls == 2:
                raise OSError("simulated persistence failure")
            self.store.add(trajectory)

        def flush(self):
            self.store.flush()

    try:
        outcome = run_suite_with_status(
            suite.scenarios[:2],
            ScriptedBackend(suite),
            "mock",
            "persistence-failure",
            store=FailSecondAdd(real_store),
        )
        assert outcome.aborted is False
        assert outcome.completed == 1
        assert outcome.internal_error is not None
        assert "PersistenceError" in outcome.internal_error
        assert real_store.count() == 1
    finally:
        real_store.close()


def test_summarize_allows_empty_aborted_run(suite):
    report = summarize(
        [],
        run_id="empty-abort",
        suite_id=suite.suite_id,
        model="mock",
        aborted=True,
        abort_reason="LOW_AVAILABLE_RAM: forced",
    )
    assert report.total == 0
    assert report.aborted is True
    assert report.abort_reason == "LOW_AVAILABLE_RAM: forced"
    assert report.pass_rate == 0.0


def test_cli_surfaces_abort_in_run_diff_and_inspect(
    monkeypatch, suite, suite_path, tmp_path, capsys
):
    trajectory = run_suite(
        [suite.scenarios[0]], ScriptedBackend(suite), "mock", "cli-abort"
    )[0]
    guard_stats = MemoryGuardStats(
        config=MemoryGuardConfig(),
        baseline_available_mb=6000.0,
        baseline_swap_used_mb=1000.0,
        samples=4,
        min_available_mb=512.0,
        max_swap_used_mb=1200.0,
        max_swap_growth_mb=200.0,
        abort_reason="LOW_AVAILABLE_RAM: forced test abort",
    )
    outcome = SuiteRunStatus(
        trajectories=[trajectory],
        aborted=True,
        abort_reason="LOW_AVAILABLE_RAM: forced test abort",
        guard=guard_stats,
    )

    def fake_run(*args, **kwargs):
        return outcome

    monkeypatch.setattr("toolpath_eval.cli.run_suite_with_status", fake_run)
    out = tmp_path / "aborted.json"
    code = cli.main(
        [
            "run",
            "--suite",
            str(suite_path),
            "--base-url",
            "http://127.0.0.1:9/v1",
            "--model",
            "mock",
            "--out",
            str(out),
            "--limit",
            "1",
            "--quiet",
            "--min-free-ram-mb",
            "0",
        ]
    )
    assert code == cli.EXIT_ABORTED
    output = capsys.readouterr().out
    assert "aborted: yes" in output
    assert "LOW_AVAILABLE_RAM" in output

    report = load_report(out)
    assert report.aborted is True
    assert report.abort_reason == "LOW_AVAILABLE_RAM: forced test abort"
    assert report.guard is not None
    assert report.guard["samples"] == 4

    code = cli.main(["inspect", str(out)])
    listing = capsys.readouterr().out
    assert code == 0
    assert "ABORTED: LOW_AVAILABLE_RAM" in listing

    code = cli.main(["inspect", str(out), "--task", trajectory.task_id])
    detail = capsys.readouterr().out
    assert code == 0
    assert "Run status: ABORTED - LOW_AVAILABLE_RAM" in detail

    code = cli.main(
        ["inspect", str(out), "--task", trajectory.task_id, "--json"]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert json.loads(captured.out)["task_id"] == trajectory.task_id
    assert "ABORTED" in captured.err

    code = cli.main(["diff", str(out), str(out)])
    captured = capsys.readouterr()
    assert code == 0
    assert "Baseline status:** ABORTED" in captured.out
    assert "Candidate status:** ABORTED" in captured.out
    assert "INCONCLUSIVE (aborted run)" in captured.out
    assert "baseline run aborted" in captured.err
    assert "candidate run aborted" in captured.err


def test_cli_surfaces_internal_error(
    monkeypatch, suite_path, tmp_path, capsys
):
    outcome = SuiteRunStatus(internal_error="OperationalError: forced test error")

    def fake_run(*args, **kwargs):
        return outcome

    monkeypatch.setattr("toolpath_eval.cli.run_suite_with_status", fake_run)
    out = tmp_path / "internal-error.json"
    code = cli.main(
        [
            "run",
            "--suite",
            str(suite_path),
            "--base-url",
            "http://127.0.0.1:9/v1",
            "--model",
            "mock",
            "--out",
            str(out),
            "--limit",
            "1",
            "--quiet",
            "--min-free-ram-mb",
            "0",
        ]
    )
    assert code == cli.EXIT_INTERNAL_ERROR
    assert "internal error: OperationalError" in capsys.readouterr().out

    report = load_report(out)
    assert report.internal_error == "OperationalError: forced test error"
    assert report.aborted is False
    assert report.total == 0

    code = cli.main(["inspect", str(out)])
    listing = capsys.readouterr().out
    assert code == 0
    assert "INTERNAL ERROR: OperationalError" in listing

    code = cli.main(["diff", str(out), str(out)])
    captured = capsys.readouterr()
    assert code == 0
    assert "INCONCLUSIVE (internal error)" in captured.out
    assert "INTERNAL ERROR" in captured.out
    assert "internal error" in captured.err


def test_aborted_report_round_trip(tmp_path, suite):
    report = summarize(
        [],
        run_id="round-trip",
        suite_id=suite.suite_id,
        model="mock",
        aborted=True,
        abort_reason="SWAP_PRESSURE_HIGH: forced",
    )
    path = tmp_path / "report.json"
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    loaded = load_report(path)
    assert loaded.aborted is True
    assert json.loads(loaded.model_dump_json())["abort_reason"] == (
        "SWAP_PRESSURE_HIGH: forced"
    )
