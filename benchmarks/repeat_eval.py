#!/usr/bin/env python3
"""Repeat the offline scripted benchmark and report stability statistics.

Every repeat runs ``benchmarks/run_local_eval.py --offline``. These are scripted
offline executions through the local mock OpenAI-compatible server. They are not
live-model reliability measurements, and the output must not be described as
such. The script also verifies that every repeat used the same suite content,
offline plan, and configuration.
"""

from __future__ import annotations

import argparse
import hmac
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from toolpath_eval.fingerprint import (  # noqa: E402
    REPORT_HASH_FIELD,
    compute_report_hash,
    evaluation_config,
)

DEFAULT_OUT = ROOT / "benchmarks" / "repeat_results.json"
BENCHMARK = ROOT / "benchmarks" / "run_local_eval.py"
OFFLINE_MODE = "offline-scripted"
OFFLINE_NOTES = (
    "Repeated offline scripted executions through the local mock "
    "OpenAI-compatible server. These statistics describe deterministic scripted "
    "replays, not live-model reliability."
)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * p / 100.0
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


def iqr(values: list[float]) -> list[float]:
    return [
        round(percentile(values, 25), 2),
        round(percentile(values, 50), 2),
        round(percentile(values, 75), 2),
    ]


def _identity(result: dict[str, Any], run_index: int = 1) -> dict[str, Any]:
    if not isinstance(result, dict):
        raise ValueError(
            f"repeat run {run_index}: result must be a JSON object"
        )
    suite = result.get("suite")
    if not isinstance(suite, dict):
        raise ValueError(f"repeat run {run_index}: missing suite block")
    suite_id = suite.get("id")
    if not suite_id:
        raise ValueError(f"repeat run {run_index}: suite block is missing suite_id")
    suite_hash = suite.get("hash")
    if not suite_hash:
        raise ValueError(f"repeat run {run_index}: suite block is missing suite_hash")
    offline_plan_hash = suite.get("offline_plan_hash")
    if not offline_plan_hash:
        raise ValueError(
            f"repeat run {run_index}: suite block is missing offline_plan_hash"
        )

    runs = result.get("runs")
    if not isinstance(runs, dict):
        raise ValueError(f"repeat run {run_index}: missing runs block")

    configs: dict[str, Any] = {}
    report_hashes: dict[str, list[Any]] = {}
    for name in ("baseline", "degraded"):
        report = runs.get(name)
        if not isinstance(report, dict):
            raise ValueError(f"repeat run {run_index}: missing {name} report")

        stored_hash = report.get(REPORT_HASH_FIELD)
        if not isinstance(stored_hash, str) or not stored_hash:
            raise ValueError(
                f"repeat run {run_index}: {name} report is missing report_hash"
            )
        if len(stored_hash) != 64 or any(
            char not in "0123456789abcdef" for char in stored_hash
        ):
            raise ValueError(
                f"repeat run {run_index}: {name} report_hash is not a valid "
                "SHA-256 hex digest"
            )
        expected_hash = compute_report_hash(report)
        if not hmac.compare_digest(stored_hash, expected_hash):
            raise ValueError(
                f"repeat run {run_index}: {name} report_hash does not match "
                "its content"
            )

        report_suite_id = report.get("suite_id")
        if not report_suite_id:
            raise ValueError(
                f"repeat run {run_index}: {name} report is missing suite_id"
            )
        if report_suite_id != suite_id:
            raise ValueError(
                f"repeat run {run_index}: {name} suite_id "
                f"{report_suite_id!r} does not match suite block {suite_id!r}"
            )

        report_suite_hash = report.get("suite_hash")
        if not report_suite_hash:
            raise ValueError(
                f"repeat run {run_index}: {name} report is missing suite_hash"
            )
        if report_suite_hash != suite_hash:
            raise ValueError(
                f"repeat run {run_index}: {name} suite_hash does not match "
                "the suite block"
            )

        report_plan_hash = report.get("offline_plan_hash")
        if not report_plan_hash:
            raise ValueError(
                f"repeat run {run_index}: {name} report is missing "
                "offline_plan_hash"
            )
        if report_plan_hash != offline_plan_hash:
            raise ValueError(
                f"repeat run {run_index}: {name} offline_plan_hash does not "
                "match the suite block"
            )

        report_config = report.get("config")
        if report_config is None:
            report_config = {}
        if not isinstance(report_config, dict):
            raise ValueError(
                f"repeat run {run_index}: {name} report config is not an object"
            )
        configs[name] = evaluation_config(report_config)
        report_hashes[name] = [report_suite_hash, report_plan_hash]

    return {
        "suite_id": suite_id,
        "suite_hash": suite_hash,
        "offline_plan_hash": offline_plan_hash,
        "scenarios": suite.get("scenarios"),
        "configs": configs,
        "report_hashes": report_hashes,
    }


def _identity_key(identity: dict[str, Any]) -> str:
    return json.dumps(identity, sort_keys=True, default=str)


def _task_sets(reports: list[dict[str, Any]], mode: str) -> list[frozenset[str]]:
    return [
        frozenset(
            trajectory["task_id"]
            for trajectory in result["runs"][mode]["trajectories"]
        )
        for result in reports
    ]


def _mode_statistics(reports: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    expected_runs = len(reports)
    outcomes_by_task: dict[str, dict[int, list[bool]]] = {}
    pass_rates: list[float] = []
    p50: list[float] = []
    p95: list[float] = []
    tool_calls: list[int] = []
    retries: list[int] = []
    agent_latency: list[float] = []
    harness_latency: list[float] = []
    durations: list[float] = []
    timeout_latency: list[float] = []

    for run_index, result in enumerate(reports):
        report = result["runs"][mode]
        pass_rates.append(float(report["pass_rate"]))
        p50.append(float(report["p50_latency_ms"]))
        p95.append(float(report["p95_latency_ms"]))
        tool_calls.append(sum(len(t["tool_calls"]) for t in report["trajectories"]))
        retries.append(int(report.get("retries", 0)))
        for trajectory in report["trajectories"]:
            task = trajectory["task_id"]
            outcomes_by_task.setdefault(task, {}).setdefault(
                run_index, []
            ).append(bool(trajectory["passed"]))
            durations.append(float(trajectory["duration_ms"]))
            agent = float(trajectory.get("llm_latency_ms", 0.0))
            tools = sum(
                float(call.get("latency_ms", 0.0))
                for call in trajectory.get("tool_calls", [])
            )
            if trajectory.get("timed_out"):
                timeout_latency.append(float(trajectory["duration_ms"]))
            else:
                agent_latency.append(agent)
                harness_latency.append(
                    max(0.0, float(trajectory["duration_ms"]) - agent - tools)
                )

    consistency: dict[str, dict[str, Any]] = {}
    for task, by_run in sorted(outcomes_by_task.items()):
        duplicates = sorted(
            run_index
            for run_index, outcomes in by_run.items()
            if len(outcomes) > 1
        )
        missing = [
            run_index
            for run_index in range(expected_runs)
            if run_index not in by_run
        ]
        outcomes = [passed for items in by_run.values() for passed in items]
        consistent = (
            not duplicates
            and not missing
            and (all(outcomes) or not any(outcomes))
        )
        consistency[task] = {
            "runs_present": len(by_run),
            "runs_expected": expected_runs,
            "observations": len(outcomes),
            "passes": sum(1 for items in by_run.values() if all(items)),
            "failures": sum(1 for items in by_run.values() if not any(items)),
            "duplicates_in_runs": duplicates,
            "missing_in_runs": missing,
            "consistent": consistent,
        }

    task_sets = _task_sets(reports, mode)
    task_set_stable = all(task_set == task_sets[0] for task_set in task_sets)

    return {
        "runs": len(reports),
        "pass_rate": {
            "values": pass_rates,
            "min": min(pass_rates) if pass_rates else 0.0,
            "max": max(pass_rates) if pass_rates else 0.0,
            "median": round(statistics.median(pass_rates), 2) if pass_rates else 0.0,
        },
        "run_p50_ms": {
            "values": p50,
            "median": round(statistics.median(p50), 2) if p50 else 0.0,
            "iqr": iqr(p50),
        },
        "run_p95_ms": {
            "values": p95,
            "median": round(statistics.median(p95), 2) if p95 else 0.0,
            "iqr": iqr(p95),
        },
        "duration_ms": {
            "iqr": iqr(durations),
            "median": round(statistics.median(durations), 2) if durations else 0.0,
        },
        "agent_latency_ms": {
            "iqr": iqr(agent_latency),
            "median": round(statistics.median(agent_latency), 2)
            if agent_latency
            else 0.0,
        },
        "harness_latency_ms": {
            "iqr": iqr(harness_latency),
            "median": round(statistics.median(harness_latency), 2)
            if harness_latency
            else 0.0,
        },
        "fault_timeout_ms": {
            "iqr": iqr(timeout_latency),
            "median": round(statistics.median(timeout_latency), 2)
            if timeout_latency
            else None,
        },
        "tool_calls": {
            "values": tool_calls,
            "median": round(statistics.median(tool_calls), 2)
            if tool_calls
            else 0.0,
        },
        "retries": {
            "values": retries,
            "median": round(statistics.median(retries), 2) if retries else 0.0,
        },
        "task_set_stable": task_set_stable,
        "per_task": consistency,
        "all_tasks_consistent": task_set_stable
        and all(item["consistent"] for item in consistency.values()),
    }


def aggregate_runs(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        raise ValueError("at least one benchmark result is required")
    identities = [
        _identity(result, run_index)
        for run_index, result in enumerate(results, start=1)
    ]
    first = identities[0]
    first_key = _identity_key(first)
    for index, identity in enumerate(identities[1:], start=2):
        if _identity_key(identity) != first_key:
            raise ValueError(
                f"repeat run {index} used different suite content, offline plan, "
                "or configuration"
            )

    baseline = _mode_statistics(results, "baseline")
    degraded = _mode_statistics(results, "degraded")
    baseline_sets = _task_sets(results, "baseline")
    degraded_sets = _task_sets(results, "degraded")
    task_sets_match = len(baseline_sets) == len(degraded_sets) and all(
        baseline_set == degraded_set
        for baseline_set, degraded_set in zip(
            baseline_sets, degraded_sets, strict=True
        )
    )

    return {
        "mode": OFFLINE_MODE,
        "notes": OFFLINE_NOTES,
        "repeat_count": len(results),
        "identity": first,
        "identity_verified": True,
        "task_sets_match": task_sets_match,
        "baseline": baseline,
        "degraded": degraded,
        "all_tasks_consistent": baseline["all_tasks_consistent"]
        and degraded["all_tasks_consistent"]
        and task_sets_match,
        "memory_rss_growth_mb": [
            float(result.get("memory", {}).get("rss_growth_mb", 0.0))
            for result in results
        ],
        "runtime_s": [float(result.get("runtime_s", 0.0)) for result in results],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--suite", type=Path, default=ROOT / "scenarios" / "core_ops.yaml")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    if args.repeat < 1:
        raise SystemExit("--repeat must be at least 1")

    results = []
    with tempfile.TemporaryDirectory(prefix="toolpath-repeat-") as directory:
        for index in range(1, args.repeat + 1):
            run_path = Path(directory) / f"run-{index}.json"
            command = [
                sys.executable,
                str(BENCHMARK),
                "--offline",
                "--suite",
                str(args.suite),
                "--out",
                str(run_path),
            ]
            if args.limit is not None:
                command.extend(["--limit", str(args.limit)])
            subprocess.run(command, check=True, cwd=ROOT)
            results.append(json.loads(run_path.read_text(encoding="utf-8")))

    summary = aggregate_runs(results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"mode={summary['mode']} repeat={summary['repeat_count']} "
        f"baseline={summary['baseline']['pass_rate']['median']}% "
        f"degraded={summary['degraded']['pass_rate']['median']}% "
        f"consistent={summary['all_tasks_consistent']}"
    )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
