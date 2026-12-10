from __future__ import annotations

import sys
import types

import pytest

from toolpath_eval import cli
from toolpath_eval.assertions import FailureMode
from toolpath_eval.mockllm import DEFAULT_FAULT_MAP, ScriptedBackend, SuiteResponder
from toolpath_eval.reporter import load_report, save_report, summarize
from toolpath_eval.runner import run_suite


@pytest.fixture(scope="module")
def report_paths(tmp_path_factory, suite):
    directory = tmp_path_factory.mktemp("reports")
    selected_ids = {"cfg-disable-debug", "sqlite-add-column", "api-health-triage"}
    selected = [
        scenario for scenario in suite.scenarios if scenario.id in selected_ids
    ]
    faults = {key: value for key, value in DEFAULT_FAULT_MAP.items() if key in selected_ids}

    baseline_trajectories = run_suite(
        selected, ScriptedBackend(suite), "mock", "baseline"
    )
    degraded_trajectories = run_suite(
        selected,
        ScriptedBackend(suite, faults=faults),
        "mock",
        "degraded",
        max_retries=0,
        max_request_timeout_s=0.4,
    )
    baseline = summarize(
        baseline_trajectories,
        run_id="baseline",
        suite_id=suite.suite_id,
        model="mock",
        profile="offline-baseline",
    )
    degraded = summarize(
        degraded_trajectories,
        run_id="degraded",
        suite_id=suite.suite_id,
        model="mock",
        profile="offline-degraded",
    )
    baseline_path = save_report(baseline, directory / "baseline.json")
    degraded_path = save_report(degraded, directory / "degraded.json")
    return baseline, degraded, baseline_path, degraded_path


def test_diff_markdown_and_exit_codes(report_paths, capsys):
    baseline, degraded, baseline_path, degraded_path = report_paths
    assert baseline.pass_rate == 100.0
    assert degraded.pass_rate == 0.0

    code = cli.main(["diff", str(baseline_path), str(degraded_path)])
    output = capsys.readouterr().out
    assert code == 0
    assert "## Toolpath regression report" in output
    assert "Pass rate" in output
    assert "p95 latency" in output
    assert "Tokens / task" in output
    assert "REGRESSION" in output
    assert "SANDBOX_STATE_MISMATCH" in output
    assert "SCHEMA_VALIDATION_ERROR" in output
    assert "WRONG_TOOL_SELECTED" in output

    code = cli.main(
        ["diff", str(baseline_path), str(degraded_path), "--fail-on-regression"]
    )
    assert code == 1

    code = cli.main(["diff", str(baseline_path), str(baseline_path)])
    output = capsys.readouterr().out
    assert code == 0
    assert "UNCHANGED" in output


def test_diff_writes_markdown_file(report_paths, tmp_path, capsys):
    _, _, baseline_path, degraded_path = report_paths
    destination = tmp_path / "report.md"
    code = cli.main(
        [
            "diff",
            str(baseline_path),
            str(degraded_path),
            "--out",
            str(destination),
        ]
    )
    assert code == 0
    assert "wrote" in capsys.readouterr().out
    content = destination.read_text(encoding="utf-8")
    assert "Failure mode deltas" in content
    assert "Task transitions" in content


def test_cli_run_against_mock_openai_server(
    suite_path, mock_server, tmp_path, capsys
):
    out = tmp_path / "run.json"
    code = cli.main(
        [
            "run",
            "--suite",
            str(suite_path),
            "--base-url",
            mock_server.base_url,
            "--model",
            "qwen3:8b",
            "--out",
            str(out),
            "--limit",
            "2",
            "--quiet",
            "--min-free-ram-mb",
            "0",
        ]
    )
    assert code == 0
    assert "pass rate: 100.0%" in capsys.readouterr().out
    report = load_report(out)
    assert report.total == 2
    assert report.passed == 2
    assert report.model == "qwen3:8b"
    assert report.base_url == mock_server.base_url
    assert report.trajectories[0].tool_calls
    assert report.trajectories[0].usage.total_tokens > 0


def test_cli_inspect_and_offline_run(suite_path, tmp_path, capsys):
    out = tmp_path / "offline.json"
    code = cli.main(
        [
            "run",
            "--suite",
            str(suite_path),
            "--offline",
            "--limit",
            "1",
            "--out",
            str(out),
            "--quiet",
            "--min-free-ram-mb",
            "0",
        ]
    )
    assert code == 0
    capsys.readouterr()

    code = cli.main(["inspect", str(out)])
    listing = capsys.readouterr().out
    assert code == 0
    assert "cfg-disable-debug" in listing

    code = cli.main(["inspect", str(out), "--task", "cfg-disable-debug"])
    detail = capsys.readouterr().out
    assert code == 0
    assert "## Tool calls" in detail
    assert "read_file" in detail
    assert "## Sandbox diff" in detail
    assert "PASS" in detail

    code = cli.main(["inspect", str(out), "--task", "missing-task"])
    assert code == 2


def test_cli_publish_uses_explicit_hf_api(monkeypatch, report_paths, capsys):
    _, _, baseline_path, _ = report_paths
    recorded: dict[str, object] = {}

    class FakeApi:
        def __init__(self, token=None):
            recorded["token"] = token

        def create_repo(self, **kwargs):
            recorded["create_repo"] = kwargs

        def upload_file(self, **kwargs):
            recorded["upload_file"] = kwargs

    fake_module = types.SimpleNamespace(HfApi=FakeApi)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_module)

    code = cli.main(
        [
            "publish",
            "--run",
            str(baseline_path),
            "--repo-id",
            "someone/results",
            "--public",
        ]
    )
    assert code == 0
    assert "published" in capsys.readouterr().out
    assert recorded["create_repo"] == {
        "repo_id": "someone/results",
        "repo_type": "dataset",
        "private": False,
        "exist_ok": True,
    }
    upload = recorded["upload_file"]
    assert upload["repo_id"] == "someone/results"
    assert upload["repo_type"] == "dataset"
    assert upload["path_in_repo"] == "runs/baseline.json"


def test_cli_offline_degraded_reports_all_modes(suite_path, tmp_path, capsys):
    out = tmp_path / "degraded.json"
    code = cli.main(
        [
            "run",
            "--suite",
            str(suite_path),
            "--offline",
            "--fault-profile",
            "degraded",
            "--out",
            str(out),
            "--quiet",
            "--min-free-ram-mb",
            "0",
        ]
    )
    assert code == 0
    report = load_report(out)
    assert report.total == 15
    assert report.passed == 9
    assert set(report.failures) == {mode.value for mode in FailureMode}
    assert all(count == 1 for count in report.failures.values())


def test_run_requires_endpoint_unless_offline(suite_path, tmp_path):
    code = cli.main(
        [
            "run",
            "--suite",
            str(suite_path),
            "--model",
            "some-model",
            "--out",
            str(tmp_path / "x.json"),
            "--min-free-ram-mb",
            "0",
        ]
    )
    assert code == 2


def test_scripted_responder_aligns_turns(suite):
    responder = SuiteResponder(suite)
    scenario = suite.scenarios[0]
    payload = responder(
        {
            "model": "mock",
            "messages": [
                {"role": "system", "content": scenario.system},
                {"role": "user", "content": scenario.user_turns[0]},
            ],
        }
    )
    message = payload["choices"][0]["message"]
    assert message["tool_calls"][0]["function"]["name"] == "read_file"
    assert payload["usage"]["total_tokens"] > 0
