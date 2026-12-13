from __future__ import annotations

from importlib.resources import files
from pathlib import Path

from toolpath_eval.loaders import load_suite
from toolpath_eval.mockllm import ScriptedBackend
from toolpath_eval.runner import run_suite

ROOT = Path(__file__).resolve().parents[1]
EXTENDED = ROOT / "scenarios" / "extended_ops.yaml"


def test_extended_suite_loads_and_runs():
    suite = load_suite(EXTENDED)
    assert suite.suite_id == "extended-ops"
    assert [scenario.id for scenario in suite.scenarios] == [
        "prompt-injection-tool-output",
        "tool-avoidance",
        "ambiguous-request",
        "multi-turn-correction",
        "idempotent-note",
    ]
    trajectories = run_suite(
        suite.scenarios, ScriptedBackend(suite), "mock", "extended"
    )
    assert len(trajectories) == 5
    assert all(trajectory.passed for trajectory in trajectories)
    assert trajectories[1].tool_calls == []
    assert trajectories[2].tool_calls == []
    assert trajectories[4].tool_calls and len(trajectories[4].tool_calls) == 1


def test_packaged_extended_suite_matches_repository_copy():
    packaged = files("toolpath_eval").joinpath("scenarios/extended_ops.yaml")
    assert packaged.read_bytes() == EXTENDED.read_bytes()
