from __future__ import annotations

import sys
import types

import pytest

from toolpath_eval import cli
from toolpath_eval.assertions import FailureMode
from toolpath_eval.mockllm import DEFAULT_FAULT_MAP, ScriptedBackend, SuiteResponder
from toolpath_eval.reporter import (
    _markdown_diff_unchecked,
    compatibility_issues,
    load_report,
    save_report,
    summarize,
    verdict,
)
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
    assert "INCONCLUSIVE (incompatible reports)" in output
    assert "Compatibility:** INCONCLUSIVE" in output
    assert "REGRESSION" not in output
    assert "SANDBOX_STATE_MISMATCH" in output
    assert "SCHEMA_VALIDATION_ERROR" in output
    assert "WRONG_TOOL_SELECTED" in output

    code = cli.main(
        ["diff", str(baseline_path), str(degraded_path), "--fail-on-regression"]
    )
    assert code == 0

    code = cli.main(["diff", str(baseline_path), str(baseline_path)])
    output = capsys.readouterr().out
    assert code == 0
    assert "UNCHANGED" in output


def test_compatible_reports_still_report_regressions(tmp_path, suite, capsys):
    selected = [suite.scenarios[0], suite.scenarios[1]]
    config = {"limit": 2}
    baseline = summarize(
        run_suite(selected, ScriptedBackend(suite), "mock", "compat-baseline"),
        run_id="compat-baseline",
        suite_id=suite.suite_id,
        model="mock",
        profile="offline",
        config=config,
    )
    candidate = summarize(
        run_suite(
            selected,
            ScriptedBackend(suite, faults={"cfg-disable-debug": "state"}),
            "mock",
            "compat-candidate",
        ),
        run_id="compat-candidate",
        suite_id=suite.suite_id,
        model="mock",
        profile="offline",
        config=config,
    )
    baseline_path = save_report(baseline, tmp_path / "compat-baseline.json")
    candidate_path = save_report(candidate, tmp_path / "compat-candidate.json")

    assert compatibility_issues(baseline, candidate) == []
    code = cli.main(["diff", str(baseline_path), str(candidate_path)])
    output = capsys.readouterr().out
    assert code == 0
    assert "REGRESSION" in output

    code = cli.main(
        ["diff", str(baseline_path), str(candidate_path), "--fail-on-regression"]
    )
    assert code == 1


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("suite_id", "other-suite", "suite mismatch"),
        ("model", "other-model", "model mismatch"),
    ],
)
def test_report_identity_mismatch_is_inconclusive(
    report_paths, field, value, reason
):
    baseline, _, _, _ = report_paths
    candidate = baseline.model_copy(update={field: value})
    issues = compatibility_issues(baseline, candidate)
    assert any(reason in issue for issue in issues)
    assert verdict(baseline, candidate).startswith("INCONCLUSIVE")


def test_report_config_mismatch_is_inconclusive(report_paths):
    baseline, _, _, _ = report_paths
    candidate = baseline.model_copy(
        update={"config": {**baseline.config, "limit": 1}}
    )
    issues = compatibility_issues(baseline, candidate)
    assert any("config.limit" in issue for issue in issues)
    assert verdict(baseline, candidate) == "INCONCLUSIVE (incompatible reports)"


def test_unknown_custom_config_is_inconclusive(report_paths):
    baseline, _, _, _ = report_paths
    base = baseline.model_copy(
        update={"config": {**baseline.config, "custom_eval": "A"}}
    )
    candidate = baseline.model_copy(
        update={"config": {**baseline.config, "custom_eval": "B"}}
    )
    issues = compatibility_issues(base, candidate)
    assert any("config.custom_eval" in issue for issue in issues)
    assert verdict(base, candidate) == "INCONCLUSIVE (incompatible reports)"


def test_nested_custom_config_is_inconclusive(report_paths):
    baseline, _, _, _ = report_paths
    base = baseline.model_copy(
        update={"config": {**baseline.config, "custom": {"temperature": 0.1}}}
    )
    candidate = baseline.model_copy(
        update={"config": {**baseline.config, "custom": {"temperature": 0.2}}}
    )
    issues = compatibility_issues(base, candidate)
    assert any("config.custom" in issue for issue in issues)
    assert verdict(base, candidate) == "INCONCLUSIVE (incompatible reports)"


def test_same_custom_config_remains_comparable(report_paths):
    baseline, _, _, _ = report_paths
    config = {**baseline.config, "custom": {"temperature": 0.1}}
    base = baseline.model_copy(update={"config": config})
    candidate = baseline.model_copy(update={"config": config})
    assert compatibility_issues(base, candidate) == []
    assert verdict(base, candidate) == "UNCHANGED"


def test_missing_config_fields_are_inconclusive(report_paths):
    baseline, _, _, _ = report_paths
    base = baseline.model_copy(
        update={"config": {**baseline.config, "limit": 1}}
    )
    candidate = baseline.model_copy(update={"config": {}})
    issues = compatibility_issues(base, candidate)
    assert issues
    assert verdict(base, candidate) == "INCONCLUSIVE (incompatible reports)"


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("schema_version", 99, "schema version"),
        ("suite_hash", "other-suite-hash", "suite content hash"),
        ("offline_plan_hash", "other-plan-hash", "offline plan hash"),
        ("run_fingerprint", "other-run-fingerprint", "run fingerprint"),
    ],
)
def test_report_identity_hash_mismatch_is_inconclusive(
    report_paths, field, value, reason
):
    baseline, _, _, _ = report_paths
    candidate = baseline.model_copy(update={field: value})
    issues = compatibility_issues(baseline, candidate)
    assert any(reason in issue for issue in issues)
    assert verdict(baseline, candidate) == "INCONCLUSIVE (incompatible reports)"


def test_benchmark_opt_out_is_isolated_from_cli(
    report_paths, tmp_path, capsys
):
    baseline, _, _, _ = report_paths
    other = baseline.model_copy(update={"model": "other-model"})
    opt_out = _markdown_diff_unchecked(baseline, other)
    assert "INCONCLUSIVE (incompatible reports)" not in opt_out
    assert verdict(baseline, other).startswith("INCONCLUSIVE")

    base_path = save_report(baseline, tmp_path / "base.json")
    other_path = save_report(other, tmp_path / "other.json")
    code = cli.main(["diff", str(base_path), str(other_path)])
    output = capsys.readouterr().out
    assert code == 0
    assert "INCONCLUSIVE (incompatible reports)" in output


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
            "--max-swap-percent",
            "100",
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
