from __future__ import annotations

import json
import subprocess
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
from benchmarks.repeat_eval import aggregate_live_runs, main
from benchmarks.run_local_eval import run_live

from toolpath_eval.fingerprint import compute_report_hash
from toolpath_eval.mockllm import MockOpenAIServer, SuiteResponder

BASE_URL = "http://127.0.0.1:11434/v1"
MODEL = "qwen3:8b"


def _trajectory(
    task_id: str,
    passed: bool,
    *,
    duration_ms: float = 10.0,
    timed_out: bool = False,
    failure_mode: str | None = None,
) -> dict:
    return {
        "task_id": task_id,
        "passed": passed,
        "failure_mode": failure_mode,
        "duration_ms": duration_ms,
        "llm_latency_ms": max(0.0, duration_ms - 1.0),
        "tool_calls": [{"latency_ms": 0.5}],
        "retry_count": 0,
        "timed_out": timed_out,
    }


def _report(
    tasks: list[dict],
    *,
    run_id: str = "live-run",
    model: str = MODEL,
    suite_id: str = "core-ops",
    suite_hash: str = "suite-hash",
    offline_plan_hash: str = "plan-hash",
    include_usage: bool = True,
    config_overrides: dict | None = None,
) -> dict:
    passed = sum(1 for task in tasks if task["passed"])
    durations = [float(task["duration_ms"]) for task in tasks]
    failures: dict[str, int] = {}
    for task in tasks:
        if not task["passed"]:
            mode = task["failure_mode"] or "UNCLASSIFIED"
            failures[mode] = failures.get(mode, 0) + 1
    config = {
        "mode": "live",
        "model": model,
        "base_url": BASE_URL,
        "temperature": 0.0,
        "max_retries": 2,
        "request_timeout_s": 30.0,
        "scenario_timeout_s": [30.0],
        "min_free_ram_mb": 1024,
        "max_swap_percent": 85.0,
        "max_swap_growth_mb": 256.0,
        "limit": None,
    }
    if config_overrides:
        config.update(config_overrides)
    report = {
        "run_id": run_id,
        "suite_id": suite_id,
        "suite_hash": suite_hash,
        "offline_plan_hash": offline_plan_hash,
        "model": model,
        "base_url": BASE_URL,
        "profile": "live",
        "pass_rate": round(100.0 * passed / len(tasks), 2) if tasks else 0.0,
        "p50_latency_ms": durations[0] if durations else 0.0,
        "p95_latency_ms": max(durations) if durations else 0.0,
        "retries": sum(int(task.get("retry_count", 0)) for task in tasks),
        "failures": failures,
        "trajectories": tasks,
        "config": config,
    }
    if include_usage:
        total = sum(100 for _ in tasks)
        report.update(
            total_tokens=total,
            prompt_tokens=total // 2,
            completion_tokens=total // 2,
            tokens_per_task=round(total / len(tasks), 2) if tasks else 0.0,
            usage_estimated=False,
        )
    report["report_hash"] = compute_report_hash(report)
    return report


def _result(report: dict, *, suite_id: str = "core-ops") -> dict:
    return {
        "suite": {
            "id": suite_id,
            "hash": report["suite_hash"],
            "offline_plan_hash": report["offline_plan_hash"],
            "scenarios": len(report["trajectories"]),
        },
        "runs": {"live": report},
        "memory": {"rss_growth_mb": 1.0},
        "runtime_s": 1.0,
    }


def _reseal(result: dict) -> dict:
    report = result["runs"]["live"]
    report["report_hash"] = compute_report_hash(report)
    return result


def _two_task_report(**kwargs) -> dict:
    return _report(
        [
            _trajectory("task-a", True, duration_ms=10.0),
            _trajectory("task-b", False, duration_ms=20.0, failure_mode="TIMEOUT"),
        ],
        **kwargs,
    )


def test_valid_live_reports_aggregate():
    summary = aggregate_live_runs(
        [
            _result(_two_task_report(run_id="first")),
            _result(_two_task_report(run_id="second")),
        ]
    )

    assert summary["mode"] == "live"
    assert "not official benchmark scores" in summary["notes"]
    assert summary["identity_verified"] is True
    assert summary["model"] == MODEL
    assert summary["base_url"] == BASE_URL
    assert summary["repeat_count"] == 2
    assert summary["pass_rate"]["values"] == [50.0, 50.0]
    assert summary["pass_rate"]["mean"] == 50.0
    assert summary["pass_rate"]["median"] == 50.0
    assert summary["per_task"]["task-a"]["success_rate"] == 100.0
    assert summary["per_task"]["task-b"]["success_rate"] == 0.0
    assert summary["failures"] == {"TIMEOUT": 2}
    assert summary["tokens"]["available"] is True
    assert summary["tokens"]["total_tokens"]["mean"] == 200.0
    assert summary["latency"]["duration_ms"]["mean"] == 15.0
    assert summary["all_tasks_consistent"] is True


def test_different_valid_report_hashes_across_repeats_are_accepted():
    first = _result(_two_task_report(run_id="first"))
    second = _result(_two_task_report(run_id="second"))
    assert (
        first["runs"]["live"]["report_hash"]
        != second["runs"]["live"]["report_hash"]
    )
    summary = aggregate_live_runs([first, second])
    assert summary["identity_verified"] is True


def test_missing_live_report_hash_is_rejected():
    result = _result(_two_task_report())
    result["runs"]["live"].pop("report_hash")
    with pytest.raises(ValueError, match="live report is missing report_hash"):
        aggregate_live_runs([result])


def test_invalid_live_report_hash_is_rejected():
    result = _result(_two_task_report())
    result["runs"]["live"]["report_hash"] = "not-a-sha256"
    with pytest.raises(ValueError, match="not a valid SHA-256 hex digest"):
        aggregate_live_runs([result])


def test_modified_live_report_content_is_rejected():
    result = _result(_two_task_report())
    result["runs"]["live"]["pass_rate"] = 100.0
    with pytest.raises(ValueError, match="report_hash does not match its content"):
        aggregate_live_runs([result])


def test_missing_report_suite_id_is_rejected():
    result = _result(_two_task_report())
    result["runs"]["live"].pop("suite_id")
    _reseal(result)
    with pytest.raises(ValueError, match="live report is missing suite_id"):
        aggregate_live_runs([result])


def test_missing_report_suite_hash_is_rejected():
    result = _result(_two_task_report())
    result["runs"]["live"].pop("suite_hash")
    _reseal(result)
    with pytest.raises(ValueError, match="live report is missing suite_hash"):
        aggregate_live_runs([result])


def test_missing_report_offline_plan_hash_is_rejected():
    result = _result(_two_task_report())
    result["runs"]["live"].pop("offline_plan_hash")
    _reseal(result)
    with pytest.raises(
        ValueError, match="live report is missing offline_plan_hash"
    ):
        aggregate_live_runs([result])


def test_missing_report_model_is_rejected():
    result = _result(_two_task_report())
    result["runs"]["live"].pop("model")
    _reseal(result)
    with pytest.raises(ValueError, match="live report is missing model"):
        aggregate_live_runs([result])


def test_missing_report_base_url_is_rejected():
    result = _result(_two_task_report())
    result["runs"]["live"].pop("base_url")
    _reseal(result)
    with pytest.raises(ValueError, match="live report is missing base_url"):
        aggregate_live_runs([result])


def test_different_models_are_rejected():
    first = _result(_two_task_report())
    second = _result(_two_task_report(model="other-model"))
    with pytest.raises(ValueError, match="different suite content, model"):
        aggregate_live_runs([first, second])


def test_different_evaluation_configuration_is_rejected():
    first = _result(_two_task_report())
    second = _result(
        _two_task_report(config_overrides={"max_retries": 4})
    )
    with pytest.raises(ValueError, match="different suite content, model"):
        aggregate_live_runs([first, second])


def test_missing_live_task_disables_consistency():
    first = _result(_two_task_report(run_id="first"))
    second = _result(_two_task_report(run_id="second"))
    second["runs"]["live"]["trajectories"] = [
        task
        for task in second["runs"]["live"]["trajectories"]
        if task["task_id"] != "task-b"
    ]
    _reseal(second)
    summary = aggregate_live_runs([first, second])
    task_b = summary["per_task"]["task-b"]
    assert task_b["missing_in_runs"] == [1]
    assert task_b["consistent"] is False
    assert summary["task_set_stable"] is False
    assert summary["all_tasks_consistent"] is False


def test_duplicated_live_task_disables_consistency():
    first = _result(_two_task_report(run_id="first"))
    second = _result(_two_task_report(run_id="second"))
    second["runs"]["live"]["trajectories"].append(
        _trajectory("task-a", True)
    )
    _reseal(second)
    summary = aggregate_live_runs([first, second])
    assert summary["per_task"]["task-a"]["duplicates_in_runs"] == [1]
    assert summary["per_task"]["task-a"]["consistent"] is False
    assert summary["all_tasks_consistent"] is False


def test_changed_live_task_set_disables_consistency():
    first = _result(_two_task_report(run_id="first"))
    second = _result(_two_task_report(run_id="second"))
    second["runs"]["live"]["trajectories"] = [
        _trajectory("task-a", True),
        _trajectory("task-c", True),
    ]
    _reseal(second)
    summary = aggregate_live_runs([first, second])
    assert summary["task_set_stable"] is False
    assert summary["all_tasks_consistent"] is False


def test_inconsistent_live_outcomes_are_reported():
    first = _result(
        _report([_trajectory("task-a", True), _trajectory("task-b", True)])
    )
    second = _result(
        _report([_trajectory("task-a", False), _trajectory("task-b", True)])
    )
    summary = aggregate_live_runs([first, second])
    assert summary["per_task"]["task-a"]["consistent"] is False
    assert summary["pass_rate"]["mean"] == 75.0
    assert summary["all_tasks_consistent"] is False


def test_aborted_live_repeats_are_explicitly_flagged():
    first = _result(_two_task_report(run_id="first"))
    second = _result(_two_task_report(run_id="second"))
    second["runs"]["live"]["aborted"] = True
    second["runs"]["live"]["abort_reason"] = "SWAP_PRESSURE_HIGH"
    _reseal(second)

    summary = aggregate_live_runs([first, second])

    assert summary["repeat_count"] == 2
    assert summary["completed_repeat_count"] == 1
    assert summary["complete"] is False
    assert summary["aborted_repeats"] == [2]
    assert summary["internal_error_repeats"] == []
    assert summary["all_tasks_consistent"] is False


def test_missing_usage_is_reported_without_crashing():
    result = _result(_two_task_report(include_usage=False))
    summary = aggregate_live_runs([result])
    assert summary["tokens"]["available"] is False
    assert summary["tokens"]["total_tokens"]["mean"] == 0.0


def test_run_live_records_evaluation_metadata(suite, capsys):
    with MockOpenAIServer(SuiteResponder(suite)) as server:
        args = Namespace(
            suite="scenarios/core_ops.yaml",
            base_url=server.base_url,
            model="mock",
            api_key=None,
            limit=1,
            max_retries=1,
            request_timeout=1.0,
            min_free_ram_mb=0,
            max_swap_percent=100.0,
            max_swap_growth_mb=1000.0,
        )
        result = run_live(args)
    report = result["runs"]["live"]
    config = report["config"]
    assert config["mode"] == "live"
    assert config["model"] == "mock"
    assert config["base_url"] == server.base_url
    assert config["temperature"] == 0.0
    assert config["max_retries"] == 1
    assert config["request_timeout_s"] == 1.0
    assert config["scenario_timeout_s"] == [30.0]
    assert config["min_free_ram_mb"] == 0
    assert config["max_swap_percent"] == 100.0
    assert config["max_swap_growth_mb"] == 1000.0
    assert config["limit"] == 1
    assert "api_key" not in report
    assert "api_key" not in config
    assert report["report_hash"] == compute_report_hash(report)
    capsys.readouterr()


def test_live_main_forwards_arguments_without_leaking_api_key(
    monkeypatch, tmp_path, capsys
):
    commands: list[list[str]] = []
    environments: list[dict[str, str]] = []

    def fake_run(command, *, check, cwd, env):
        commands.append(list(command))
        environments.append(dict(env))
        out = Path(command[command.index("--out") + 1])
        run_id = f"live-{len(commands)}"
        out.write_text(
            json.dumps(_result(_two_task_report(run_id=run_id))),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("benchmarks.repeat_eval.subprocess.run", fake_run)
    out = tmp_path / "live_repeat.json"
    code = main(
        [
            "--live",
            "--repeat",
            "2",
            "--base-url",
            BASE_URL,
            "--model",
            MODEL,
            "--api-key",
            "super-secret-key",
            "--max-retries",
            "1",
            "--request-timeout",
            "12.5",
            "--min-free-ram-mb",
            "2048",
            "--max-swap-percent",
            "75",
            "--max-swap-growth-mb",
            "128",
            "--out",
            str(out),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert len(commands) == 2
    for command in commands:
        assert "--offline" not in command
        assert "--base-url" in command
        assert "--model" in command
        assert "--max-retries" in command
        assert "--request-timeout" in command
        assert "--min-free-ram-mb" in command
        assert "--max-swap-percent" in command
        assert "--max-swap-growth-mb" in command
        assert "--api-key" not in command
        assert "super-secret-key" not in " ".join(command)
    assert environments[0]["OPENAI_API_KEY"] == "super-secret-key"
    assert "super-secret-key" not in captured.out
    assert "super-secret-key" not in captured.err
    assert "super-secret-key" not in out.read_text(encoding="utf-8")
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert summary["mode"] == "live"
    assert summary["repeat_count"] == 2


def _fake_live_runs(
    monkeypatch,
    commands: list[list[str]],
    *,
    fail_at: int | None = None,
    write_then_fail_at: int | None = None,
):
    def fake_run(command, *, check, cwd, env):
        commands.append(list(command))
        call_number = len(commands)
        if fail_at == call_number:
            raise subprocess.CalledProcessError(1, command)
        out = Path(command[command.index("--out") + 1])
        out.write_text(
            json.dumps(_result(_two_task_report(run_id=f"run-{call_number}"))),
            encoding="utf-8",
        )
        if write_then_fail_at == call_number:
            raise subprocess.CalledProcessError(1, command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("benchmarks.repeat_eval.subprocess.run", fake_run)


def test_keep_runs_preserves_and_references_individual_reports(
    monkeypatch, tmp_path
):
    commands: list[list[str]] = []
    _fake_live_runs(monkeypatch, commands)
    out = tmp_path / "nested" / "aggregate.json"

    code = main(
        [
            "--live",
            "--base-url",
            BASE_URL,
            "--model",
            MODEL,
            "--repeat",
            "2",
            "--keep-runs",
            "--out",
            str(out),
        ]
    )

    assert code == 0
    runs_dir = tmp_path / "nested" / "aggregate_runs"
    assert [path.name for path in sorted(runs_dir.glob("*.json"))] == [
        "run-1.json",
        "run-2.json",
    ]
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert summary["retained_reports"]["files"] == [
        "run-1.json",
        "run-2.json",
    ]
    assert Path(summary["retained_reports"]["directory"]) == runs_dir
    for path in sorted(runs_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["runs"]["live"]["report_hash"]


def test_keep_runs_refuses_existing_evidence_directory(monkeypatch, tmp_path):
    commands: list[list[str]] = []
    _fake_live_runs(monkeypatch, commands)
    out = tmp_path / "aggregate.json"
    runs_dir = tmp_path / "aggregate_runs"
    runs_dir.mkdir()
    marker = runs_dir / "run-1.json"
    marker.write_text("existing evidence", encoding="utf-8")

    with pytest.raises(SystemExit, match="refusing to overwrite"):
        main(
            [
                "--live",
                "--base-url",
                BASE_URL,
                "--model",
                MODEL,
                "--repeat",
                "2",
                "--keep-runs",
                "--out",
                str(out),
            ]
        )

    assert commands == []
    assert marker.read_text(encoding="utf-8") == "existing evidence"
    assert not out.exists()


def test_keep_runs_preserves_completed_reports_on_partial_failure(
    monkeypatch, tmp_path
):
    commands: list[list[str]] = []
    _fake_live_runs(monkeypatch, commands, fail_at=2)
    out = tmp_path / "aggregate.json"

    with pytest.raises(subprocess.CalledProcessError):
        main(
            [
                "--live",
                "--base-url",
                BASE_URL,
                "--model",
                MODEL,
                "--repeat",
                "3",
                "--keep-runs",
                "--out",
                str(out),
            ]
        )

    runs_dir = tmp_path / "aggregate_runs"
    assert (runs_dir / "run-1.json").exists()
    assert not (runs_dir / "run-2.json").exists()
    assert not (runs_dir / "run-3.json").exists()
    assert not out.exists()


def test_keep_runs_preserves_current_metadata_when_subprocess_fails_after_write(
    monkeypatch, tmp_path
):
    commands: list[list[str]] = []
    _fake_live_runs(monkeypatch, commands, write_then_fail_at=2)
    out = tmp_path / "aggregate.json"

    with pytest.raises(subprocess.CalledProcessError):
        main(
            [
                "--live",
                "--base-url",
                BASE_URL,
                "--model",
                MODEL,
                "--repeat",
                "3",
                "--keep-runs",
                "--out",
                str(out),
            ]
        )

    runs_dir = tmp_path / "aggregate_runs"
    assert (runs_dir / "run-1.json").exists()
    assert (runs_dir / "run-2.json").exists()
    assert not (runs_dir / "run-3.json").exists()
    assert not out.exists()


def test_without_keep_runs_does_not_create_evidence_directory(
    monkeypatch, tmp_path
):
    commands: list[list[str]] = []
    _fake_live_runs(monkeypatch, commands)
    out = tmp_path / "aggregate.json"

    code = main(
        [
            "--live",
            "--base-url",
            BASE_URL,
            "--model",
            MODEL,
            "--repeat",
            "2",
            "--out",
            str(out),
        ]
    )

    assert code == 0
    assert out.exists()
    assert not (tmp_path / "aggregate_runs").exists()
    assert "retained_reports" not in json.loads(
        out.read_text(encoding="utf-8")
    )
