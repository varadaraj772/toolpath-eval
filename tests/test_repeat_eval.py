from __future__ import annotations

import pytest
from benchmarks.repeat_eval import aggregate_runs, percentile


def _run(task_id: str, passed: bool, *, timed_out: bool = False) -> dict:
    return {
        "task_id": task_id,
        "passed": passed,
        "failure_mode": None if passed else "TIMEOUT" if timed_out else "TEST",
        "duration_ms": 10.0,
        "llm_latency_ms": 8.0,
        "tool_calls": [{"latency_ms": 0.5}],
        "retry_count": 0,
        "timed_out": timed_out,
    }


def _result(
    baseline_passed: bool,
    degraded_passed: bool,
    *,
    suite_hash: str = "suite-hash",
) -> dict:
    return {
        "suite": {
            "id": "core-ops",
            "hash": suite_hash,
            "offline_plan_hash": "plan-hash",
            "scenarios": 2,
        },
        "runs": {
            "baseline": {
                "pass_rate": 100.0 if baseline_passed else 0.0,
                "p50_latency_ms": 10.0,
                "p95_latency_ms": 20.0,
                "retries": 0,
                "suite_hash": suite_hash,
                "offline_plan_hash": "plan-hash",
                "config": {"mode": "offline", "faults": {}},
                "trajectories": [
                    _run("task-a", baseline_passed),
                    _run("task-b", True),
                ],
            },
            "degraded": {
                "pass_rate": 100.0 if degraded_passed else 0.0,
                "p50_latency_ms": 12.0,
                "p95_latency_ms": 30.0,
                "retries": 0,
                "suite_hash": suite_hash,
                "offline_plan_hash": "plan-hash",
                "config": {"mode": "offline", "faults": {"task-a": "timeout"}},
                "trajectories": [
                    _run("task-a", degraded_passed, timed_out=not degraded_passed),
                    _run("task-b", True),
                ],
            },
        },
        "memory": {"rss_growth_mb": 1.0},
        "runtime_s": 1.0,
    }


def test_percentile_and_aggregate_runs():
    assert percentile([1.0, 2.0, 3.0], 50) == 2.0
    summary = aggregate_runs([_result(True, False), _result(True, False)])
    assert summary["mode"] == "offline-scripted"
    assert "not live-model reliability" in summary["notes"]
    assert summary["repeat_count"] == 2
    assert summary["identity_verified"] is True
    assert summary["identity"]["suite_hash"] == "suite-hash"
    assert summary["baseline"]["pass_rate"]["median"] == 100.0
    assert summary["degraded"]["pass_rate"]["median"] == 0.0
    assert summary["baseline"]["tool_calls"]["median"] == 2.0
    assert summary["baseline"]["per_task"]["task-a"]["consistent"] is True
    assert summary["degraded"]["per_task"]["task-a"]["consistent"] is True
    assert summary["degraded"]["per_task"]["task-a"]["passes"] == 0
    assert summary["degraded"]["fault_timeout_ms"]["median"] == 10.0
    assert summary["all_tasks_consistent"] is True
    mixed = aggregate_runs([_result(True, False), _result(True, True)])
    assert mixed["degraded"]["per_task"]["task-a"]["consistent"] is False
    assert mixed["degraded"]["pass_rate"]["median"] == 50.0
    assert mixed["all_tasks_consistent"] is False


def test_missing_task_disables_consistency():
    first = _result(True, False)
    second = _result(True, False)
    second["runs"]["baseline"]["trajectories"] = [
        task
        for task in second["runs"]["baseline"]["trajectories"]
        if task["task_id"] != "task-b"
    ]
    summary = aggregate_runs([first, second])
    task_b = summary["baseline"]["per_task"]["task-b"]
    assert task_b["missing_in_runs"] == [1]
    assert task_b["runs_present"] == 1
    assert task_b["consistent"] is False
    assert summary["baseline"]["task_set_stable"] is False
    assert summary["baseline"]["all_tasks_consistent"] is False
    assert summary["all_tasks_consistent"] is False


def test_duplicated_task_disables_consistency():
    first = _result(True, False)
    second = _result(True, False)
    second["runs"]["baseline"]["trajectories"].append(_run("task-a", True))
    summary = aggregate_runs([first, second])
    task_a = summary["baseline"]["per_task"]["task-a"]
    assert task_a["duplicates_in_runs"] == [1]
    assert task_a["observations"] == 3
    assert task_a["consistent"] is False
    assert summary["baseline"]["all_tasks_consistent"] is False


def test_changed_task_sets_are_reported():
    first = _result(True, False)
    second = _result(True, False)
    second["runs"]["baseline"]["trajectories"] = [
        _run("task-a", True),
        _run("task-c", True),
    ]
    summary = aggregate_runs([first, second])
    assert summary["baseline"]["task_set_stable"] is False
    assert summary["task_sets_match"] is False
    assert summary["all_tasks_consistent"] is False


def test_baseline_and_degraded_task_sets_must_match():
    result = _result(True, False)
    result["runs"]["degraded"]["trajectories"] = [
        _run("task-a", False, timed_out=True),
        _run("task-c", True),
    ]
    summary = aggregate_runs([result])
    assert summary["baseline"]["task_set_stable"] is True
    assert summary["degraded"]["task_set_stable"] is True
    assert summary["task_sets_match"] is False
    assert summary["all_tasks_consistent"] is False


def test_different_suite_content_is_rejected():
    first = _result(True, False)
    second = _result(True, False, suite_hash="other-suite-hash")
    with pytest.raises(ValueError, match="different suite content"):
        aggregate_runs([first, second])


def test_different_configuration_is_rejected():
    first = _result(True, False)
    second = _result(True, False)
    second["runs"]["baseline"]["config"] = {"mode": "offline", "faults": {"x": "y"}}
    with pytest.raises(ValueError, match="different suite content"):
        aggregate_runs([first, second])


def test_missing_suite_identity_is_rejected():
    result = _result(True, False)
    result["suite"].pop("hash")
    with pytest.raises(ValueError, match="missing suite_hash"):
        aggregate_runs([result])


def test_report_identity_must_match_suite_block():
    result = _result(True, False)
    result["runs"]["degraded"]["suite_hash"] = "other"
    with pytest.raises(ValueError, match="does not match the suite block"):
        aggregate_runs([result])
