from __future__ import annotations

import json

import pytest

from toolpath_eval.fingerprint import compute_report_hash
from toolpath_eval.mockllm import ScriptedBackend
from toolpath_eval.reporter import (
    ReportIntegrityError,
    load_report,
    save_report,
    summarize,
)
from toolpath_eval.runner import run_suite


def _report(suite, run_id: str = "integrity"):
    trajectory = run_suite(
        [suite.scenarios[0]], ScriptedBackend(suite), "mock", run_id
    )[0]
    return summarize(
        [trajectory],
        run_id=run_id,
        suite_id=suite.suite_id,
        model="mock",
    )


def test_saved_report_hash_round_trips(suite, tmp_path):
    report = _report(suite)
    path = save_report(report, tmp_path / "report.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["report_hash"]
    assert compute_report_hash(payload) == payload["report_hash"]
    loaded = load_report(path)
    assert loaded.report_hash == payload["report_hash"]
    assert loaded.total == report.total


def test_report_hash_excludes_itself(suite):
    payload = _report(suite).model_dump(mode="json")
    first = {**payload, "report_hash": "a" * 64}
    second = {**payload, "report_hash": "b" * 64}
    assert compute_report_hash(first) == compute_report_hash(second)


def test_modified_report_field_is_rejected(suite, tmp_path):
    path = save_report(_report(suite), tmp_path / "report.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["pass_rate"] = 99.0
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ReportIntegrityError, match="report hash mismatch"):
        load_report(path)


def test_modified_trajectory_is_rejected(suite, tmp_path):
    path = save_report(_report(suite), tmp_path / "report.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["trajectories"][0]["messages"].append(
        {"role": "tool", "content": "injected"}
    )
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ReportIntegrityError, match="report hash mismatch"):
        load_report(path)


def test_legacy_report_without_hash_loads(suite, tmp_path):
    path = save_report(_report(suite), tmp_path / "legacy.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.pop("report_hash")
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_report(path)
    assert loaded.report_hash == ""
    assert loaded.total == 1


def test_model_dump_recomputes_hash_after_mutation(suite, tmp_path):
    report = _report(suite)
    report.config["custom"] = {"token": "short-secret"}
    payload = report.model_dump(mode="json")
    assert payload["config"]["custom"]["token"] == "[redacted]"
    assert compute_report_hash(payload) == payload["report_hash"]
    path = save_report(report, tmp_path / "mutated.json")
    loaded = load_report(path)
    assert loaded.report_hash == payload["report_hash"]


def test_load_rejects_non_object_json(tmp_path):
    path = tmp_path / "array.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a JSON object"):
        load_report(path)
