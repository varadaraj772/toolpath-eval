from __future__ import annotations

import pytest
from benchmarks.repeat_eval import aggregate_runs, percentile

from toolpath_eval.fingerprint import compute_report_hash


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


def _reseal(result: dict) -> dict:
    for mode in ("baseline", "degraded"):
        report = result["runs"][mode]
        report["report_hash"] = compute_report_hash(report)
    return result


def _result(
    baseline_passed: bool,
    degraded_passed: bool,
    *,
    suite_hash: str = "suite-hash",
    suite_id: str = "core-ops",
    run_id: str = "repeat",
) -> dict:
    result = {
        "suite": {
            "id": suite_id,
            "hash": suite_hash,
            "offline_plan_hash": "plan-hash",
            "scenarios": 2,
        },
        "runs": {
            "baseline": {
                "run_id": f"{run_id}-baseline",
                "suite_id": suite_id,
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
                "run_id": f"{run_id}-degraded",
                "suite_id": suite_id,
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
    return _reseal(result)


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


def test_valid_report_hashes_are_accepted():
    summary = aggregate_runs([_result(True, False), _result(True, False)])
    assert summary["identity_verified"] is True


def test_different_valid_report_hashes_across_repeats_are_accepted():
    first = _result(True, False, run_id="first")
    second = _result(True, False, run_id="second")
    assert (
        first["runs"]["baseline"]["report_hash"]
        != second["runs"]["baseline"]["report_hash"]
    )
    assert (
        first["runs"]["degraded"]["report_hash"]
        != second["runs"]["degraded"]["report_hash"]
    )
    summary = aggregate_runs([first, second])
    assert summary["identity_verified"] is True
    assert summary["repeat_count"] == 2


def test_missing_report_hash_is_rejected():
    result = _result(True, False)
    result["runs"]["baseline"].pop("report_hash")
    with pytest.raises(ValueError, match="baseline report is missing report_hash"):
        aggregate_runs([result])


def test_invalid_report_hash_is_rejected():
    result = _result(True, False)
    result["runs"]["baseline"]["report_hash"] = "not-a-sha256"
    with pytest.raises(
        ValueError, match="baseline report_hash is not a valid SHA-256 hex digest"
    ):
        aggregate_runs([result])


def test_modified_report_content_with_unchanged_hash_is_rejected():
    result = _result(True, False)
    result["runs"]["baseline"]["pass_rate"] = 99.0
    with pytest.raises(
        ValueError, match="baseline report_hash does not match its content"
    ):
        aggregate_runs([result])


def test_missing_suite_block_suite_id_is_rejected():
    result = _result(True, False)
    result["suite"].pop("id")
    with pytest.raises(ValueError, match="suite block is missing suite_id"):
        aggregate_runs([result])


def test_missing_report_suite_id_is_rejected():
    result = _result(True, False)
    result["runs"]["baseline"].pop("suite_id")
    _reseal(result)
    with pytest.raises(ValueError, match="baseline report is missing suite_id"):
        aggregate_runs([result])


def test_incorrect_report_suite_id_is_rejected():
    result = _result(True, False)
    result["runs"]["degraded"]["suite_id"] = "other-suite"
    _reseal(result)
    with pytest.raises(
        ValueError, match="degraded suite_id 'other-suite' does not match"
    ):
        aggregate_runs([result])


@pytest.mark.parametrize("mode", ["baseline", "degraded"])
def test_missing_report_is_rejected(mode):
    result = _result(True, False)
    result["runs"].pop(mode)
    with pytest.raises(ValueError, match=f"missing {mode} report"):
        aggregate_runs([result])


def test_non_object_report_is_rejected():
    result = _result(True, False)
    result["runs"]["baseline"] = None
    with pytest.raises(ValueError, match="missing baseline report"):
        aggregate_runs([result])


def test_missing_suite_block_hashes_are_rejected():
    for field, message in (
        ("hash", "suite block is missing suite_hash"),
        ("offline_plan_hash", "suite block is missing offline_plan_hash"),
    ):
        result = _result(True, False)
        result["suite"].pop(field)
        with pytest.raises(ValueError, match=message):
            aggregate_runs([result])


@pytest.mark.parametrize(
    "field,message",
    [
        ("suite_hash", "report is missing suite_hash"),
        ("offline_plan_hash", "report is missing offline_plan_hash"),
    ],
)
def test_missing_report_identity_hashes_are_rejected(field, message):
    result = _result(True, False)
    result["runs"]["baseline"].pop(field)
    _reseal(result)
    with pytest.raises(ValueError, match=message):
        aggregate_runs([result])


def test_report_suite_hash_must_match_suite_block():
    result = _result(True, False)
    result["runs"]["degraded"]["suite_hash"] = "other"
    _reseal(result)
    with pytest.raises(
        ValueError, match="degraded suite_hash does not match the suite block"
    ):
        aggregate_runs([result])


def test_report_offline_plan_hash_must_match_suite_block():
    result = _result(True, False)
    result["runs"]["degraded"]["offline_plan_hash"] = "other"
    _reseal(result)
    with pytest.raises(
        ValueError,
        match="degraded offline_plan_hash does not match the suite block",
    ):
        aggregate_runs([result])


def test_report_config_must_be_an_object():
    result = _result(True, False)
    result["runs"]["baseline"]["config"] = []
    _reseal(result)
    with pytest.raises(ValueError, match="baseline report config is not an object"):
        aggregate_runs([result])


def test_missing_task_disables_consistency():
    first = _result(True, False)
    second = _result(True, False)
    second["runs"]["baseline"]["trajectories"] = [
        task
        for task in second["runs"]["baseline"]["trajectories"]
        if task["task_id"] != "task-b"
    ]
    _reseal(second)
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
    _reseal(second)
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
    _reseal(second)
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
    _reseal(result)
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
    _reseal(second)
    with pytest.raises(ValueError, match="different suite content"):
        aggregate_runs([first, second])


def test_missing_suite_identity_is_rejected():
    result = _result(True, False)
    result["suite"].pop("hash")
    with pytest.raises(ValueError, match="missing suite_hash"):
        aggregate_runs([result])


@pytest.mark.parametrize("result", [[], None, "not-an-object"])
def test_non_object_repeat_result_is_rejected(result):
    with pytest.raises(ValueError, match="repeat run 1: result must be a JSON object"):
        aggregate_runs([result])  # type: ignore[list-item]
