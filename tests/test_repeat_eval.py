from __future__ import annotations

from benchmarks.repeat_eval import aggregate_runs, percentile


def _run(task_id: str, passed: bool, failure_mode: str | None = None) -> dict:
    return {
        "task_id": task_id,
        "passed": passed,
        "failure_mode": failure_mode,
        "duration_ms": 10.0,
        "llm_latency_ms": 8.0,
        "tool_calls": [{"latency_ms": 0.5}],
        "retry_count": 0,
    }


def _result(baseline_passed: bool, degraded_passed: bool) -> dict:
    return {
        "runs": {
            "baseline": {
                "pass_rate": 100.0 if baseline_passed else 0.0,
                "p50_latency_ms": 10.0,
                "p95_latency_ms": 20.0,
                "retries": 0,
                "trajectories": [
                    _run("task-a", baseline_passed, None if baseline_passed else "TEST"),
                    _run("task-b", True),
                ],
            },
            "degraded": {
                "pass_rate": 100.0 if degraded_passed else 0.0,
                "p50_latency_ms": 12.0,
                "p95_latency_ms": 30.0,
                "retries": 0,
                "trajectories": [
                    _run("task-a", degraded_passed, None if degraded_passed else "TEST"),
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
    assert summary["repeat_count"] == 2
    assert summary["baseline"]["pass_rate"]["median"] == 100.0
    assert summary["degraded"]["pass_rate"]["median"] == 0.0
    assert summary["baseline"]["tool_calls"]["median"] == 2.0
    assert summary["baseline"]["per_task"]["task-a"]["consistent"] is True
    assert summary["degraded"]["per_task"]["task-a"]["consistent"] is True
    assert summary["degraded"]["per_task"]["task-a"]["passes"] == 0
    mixed = aggregate_runs([_result(True, False), _result(True, True)])
    assert mixed["degraded"]["per_task"]["task-a"]["consistent"] is False
    assert mixed["degraded"]["pass_rate"]["median"] == 50.0
