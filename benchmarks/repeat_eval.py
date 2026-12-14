#!/usr/bin/env python3
"""Repeat offline scripted or live-model evaluations and report stability statistics.

Offline mode (the default) runs ``benchmarks/run_local_eval.py --offline`` and reports
deterministic scripted replay statistics. Live mode runs the same benchmark without
``--offline`` against a configured OpenAI-compatible endpoint and reports live-model
measurements. Live results are model evaluations, not official benchmark scores.

Every repeat is checked for suite content, plan, configuration, model, endpoint, and
per-report integrity before statistics are aggregated.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import shutil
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
from toolpath_eval.memory import (  # noqa: E402
    DEFAULT_MAX_SWAP_GROWTH_MB,
    DEFAULT_MAX_SWAP_PERCENT,
    DEFAULT_MIN_FREE_RAM_MB,
)

DEFAULT_OUT = ROOT / "benchmarks" / "repeat_results.json"
DEFAULT_LIVE_OUT = ROOT / "benchmarks" / "repeat_live_results.json"
BENCHMARK = ROOT / "benchmarks" / "run_local_eval.py"
OFFLINE_MODE = "offline-scripted"
LIVE_MODE = "live"
OFFLINE_NOTES = (
    "Repeated offline scripted executions through the local mock "
    "OpenAI-compatible server. These statistics describe deterministic scripted "
    "replays, not live-model reliability."
)
LIVE_NOTES = (
    "Repeated live-model evaluations through an OpenAI-compatible endpoint. "
    "These are model measurements, not official benchmark scores."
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


def _identity(
    result: dict[str, Any],
    run_index: int = 1,
    *,
    modes: tuple[str, ...] = ("baseline", "degraded"),
    require_model: bool = False,
    require_base_url: bool = False,
) -> dict[str, Any]:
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
    models: dict[str, str] = {}
    base_urls: dict[str, str] = {}
    for name in modes:
        report = runs.get(name)
        if not isinstance(report, dict):
            raise ValueError(f"repeat run {run_index}: missing {name} report")

        report_trajectories = report.get("trajectories")
        if not isinstance(report_trajectories, list):
            raise ValueError(
                f"repeat run {run_index}: {name} report is missing trajectories"
            )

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

        if require_model:
            model = report.get("model")
            if not isinstance(model, str) or not model:
                raise ValueError(
                    f"repeat run {run_index}: {name} report is missing model"
                )
            config_model = report_config.get("model")
            if config_model is not None and config_model != model:
                raise ValueError(
                    f"repeat run {run_index}: {name} report model does not "
                    "match its configuration"
                )
            models[name] = model

        if require_base_url:
            base_url = report.get("base_url")
            if not isinstance(base_url, str) or not base_url:
                raise ValueError(
                    f"repeat run {run_index}: {name} report is missing base_url"
                )
            config_base_url = report_config.get("base_url")
            if config_base_url is not None and config_base_url != base_url:
                raise ValueError(
                    f"repeat run {run_index}: {name} report base_url does not "
                    "match its configuration"
                )
            base_urls[name] = base_url

        report_hashes[name] = [report_suite_hash, report_plan_hash]

    identity = {
        "suite_id": suite_id,
        "suite_hash": suite_hash,
        "offline_plan_hash": offline_plan_hash,
        "scenarios": suite.get("scenarios"),
        "configs": configs,
        "report_hashes": report_hashes,
    }
    if models:
        identity["models"] = models
    if base_urls:
        identity["base_urls"] = base_urls
    return identity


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


def _numeric_summary(values: list[float]) -> dict[str, Any]:
    return {
        "values": values,
        "mean": round(statistics.mean(values), 2) if values else 0.0,
        "median": round(statistics.median(values), 2) if values else 0.0,
        "min": min(values) if values else 0.0,
        "max": max(values) if values else 0.0,
        "p50": round(percentile(values, 50), 2),
        "p95": round(percentile(values, 95), 2),
    }


def _live_usage_statistics(results: list[dict[str, Any]]) -> dict[str, Any]:
    reports = [result["runs"]["live"] for result in results]
    available = all(
        isinstance(report.get("total_tokens"), (int, float))
        for report in reports
    )
    keys = ("total_tokens", "prompt_tokens", "completion_tokens", "tokens_per_task")
    statistics_by_key = {
        key: _numeric_summary(
            [float(report.get(key, 0) or 0) for report in reports]
        )
        for key in keys
    }
    return {
        "available": available,
        "usage_estimated": any(bool(report.get("usage_estimated")) for report in reports),
        **statistics_by_key,
    }


def _live_latency_statistics(
    results: list[dict[str, Any]],
    mode_statistics: dict[str, Any],
) -> dict[str, Any]:
    durations: list[float] = []
    llm_latency: list[float] = []
    agent_latency: list[float] = []
    harness_latency: list[float] = []
    for result in results:
        for trajectory in result["runs"]["live"]["trajectories"]:
            duration = float(trajectory.get("duration_ms", 0.0))
            durations.append(duration)
            agent = float(trajectory.get("llm_latency_ms", 0.0))
            tools = sum(
                float(call.get("latency_ms", 0.0))
                for call in trajectory.get("tool_calls", [])
            )
            if trajectory.get("timed_out"):
                continue
            llm_latency.append(agent)
            agent_latency.append(agent)
            harness_latency.append(max(0.0, duration - agent - tools))

    run_p50 = dict(mode_statistics["run_p50_ms"])
    run_p50["mean"] = round(
        statistics.mean(run_p50["values"]), 2
    ) if run_p50["values"] else 0.0
    run_p95 = dict(mode_statistics["run_p95_ms"])
    run_p95["mean"] = round(
        statistics.mean(run_p95["values"]), 2
    ) if run_p95["values"] else 0.0

    return {
        "run_p50_ms": run_p50,
        "run_p95_ms": run_p95,
        "duration_ms": _numeric_summary(durations),
        "llm_latency_ms": _numeric_summary(llm_latency),
        "agent_latency_ms": _numeric_summary(agent_latency),
        "harness_latency_ms": _numeric_summary(harness_latency),
        "timeout_ms": mode_statistics["fault_timeout_ms"],
    }


def aggregate_live_runs(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        raise ValueError("at least one live benchmark result is required")

    identities = [
        _identity(
            result,
            run_index,
            modes=("live",),
            require_model=True,
            require_base_url=True,
        )
        for run_index, result in enumerate(results, start=1)
    ]
    first = identities[0]
    first_key = _identity_key(first)
    for index, identity in enumerate(identities[1:], start=2):
        if _identity_key(identity) != first_key:
            raise ValueError(
                f"repeat run {index} used different suite content, model, "
                "endpoint, or evaluation configuration"
            )

    for index, result in enumerate(results, start=1):
        report = result["runs"]["live"]
        for field in ("pass_rate", "p50_latency_ms", "p95_latency_ms"):
            if not isinstance(report.get(field), (int, float)):
                raise ValueError(
                    f"repeat run {index}: live report is missing {field}"
                )

    statistics_by_mode = _mode_statistics(results, "live")
    pass_rate = dict(statistics_by_mode["pass_rate"])
    pass_rate["mean"] = (
        round(statistics.mean(pass_rate["values"]), 2)
        if pass_rate["values"]
        else 0.0
    )

    aborted_repeats = [
        index
        for index, result in enumerate(results, start=1)
        if result["runs"]["live"].get("aborted")
    ]
    internal_error_repeats = [
        index
        for index, result in enumerate(results, start=1)
        if result["runs"]["live"].get("internal_error")
    ]
    complete = not aborted_repeats and not internal_error_repeats

    per_task: dict[str, dict[str, Any]] = {}
    for task, item in statistics_by_mode["per_task"].items():
        success_rate = (
            round(100.0 * item["passes"] / item["runs_present"], 2)
            if item["runs_present"]
            else 0.0
        )
        per_task[task] = {**item, "success_rate": success_rate}

    failures: dict[str, int] = {}
    for result in results:
        for mode, count in (result["runs"]["live"].get("failures") or {}).items():
            failures[mode] = failures.get(mode, 0) + int(count)

    retries = dict(statistics_by_mode["retries"])
    retries["mean"] = (
        round(statistics.mean(retries["values"]), 2)
        if retries["values"]
        else 0.0
    )

    return {
        "mode": LIVE_MODE,
        "notes": LIVE_NOTES,
        "repeat_count": len(results),
        "completed_repeat_count": len(results)
        - len(set(aborted_repeats) | set(internal_error_repeats)),
        "complete": complete,
        "aborted_repeats": aborted_repeats,
        "internal_error_repeats": internal_error_repeats,
        "identity": first,
        "identity_verified": True,
        "model": first.get("models", {}).get("live"),
        "base_url": first.get("base_urls", {}).get("live"),
        "pass_rate": pass_rate,
        "per_task": per_task,
        "latency": _live_latency_statistics(results, statistics_by_mode),
        "tokens": _live_usage_statistics(results),
        "retries": retries,
        "tool_calls": statistics_by_mode["tool_calls"],
        "failures": dict(sorted(failures.items())),
        "task_set_stable": statistics_by_mode["task_set_stable"],
        "all_tasks_consistent": complete
        and statistics_by_mode["all_tasks_consistent"],
        "memory_rss_growth_mb": [
            float(result.get("memory", {}).get("rss_growth_mb", 0.0))
            for result in results
        ],
        "runtime_s": [float(result.get("runtime_s", 0.0)) for result in results],
    }


def _retained_runs_directory(destination: Path) -> Path:
    return destination.parent / f"{destination.stem}_runs"


def _prepare_retained_runs(directory: Path) -> Path:
    if directory.exists():
        raise SystemExit(
            f"refusing to overwrite existing retained run evidence: {directory}"
        )
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def _copy_report(source: Path, target: Path) -> None:
    if target.exists():
        raise SystemExit(f"refusing to overwrite retained report: {target}")
    shutil.copy2(source, target)


def _retained_report_reference(directory: Path, files: list[Path]) -> dict[str, Any]:
    try:
        display_directory = str(directory.relative_to(ROOT))
    except ValueError:
        display_directory = str(directory)
    return {
        "directory": display_directory,
        "files": [path.name for path in files],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--suite", type=Path, default=ROOT / "scenarios" / "core_ops.yaml")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--live", action="store_true", help="Run live-model repeats.")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL.")
    parser.add_argument("--model", default=None, help="Model name served by the endpoint.")
    parser.add_argument(
        "--api-key",
        default=None,
        help=(
            "API key for the live endpoint. Prefer OPENAI_API_KEY; the value is "
            "passed through the environment and never written to reports."
        ),
    )
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--request-timeout", type=float, default=None)
    parser.add_argument(
        "--min-free-ram-mb", type=int, default=DEFAULT_MIN_FREE_RAM_MB
    )
    parser.add_argument(
        "--max-swap-percent", type=float, default=DEFAULT_MAX_SWAP_PERCENT
    )
    parser.add_argument(
        "--max-swap-growth-mb", type=float, default=DEFAULT_MAX_SWAP_GROWTH_MB
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--keep-runs",
        action="store_true",
        help=(
            "Retain each individual run report in <out-stem>_runs. Existing "
            "retention directories are refused."
        ),
    )
    args = parser.parse_args(argv)
    if args.repeat < 1:
        raise SystemExit("--repeat must be at least 1")
    if args.live:
        if not args.base_url:
            raise SystemExit("--base-url is required with --live")
        if not args.model:
            raise SystemExit("--model is required with --live")
        if args.max_retries < 0:
            raise SystemExit("--max-retries must be non-negative")
        if args.request_timeout is not None and args.request_timeout <= 0:
            raise SystemExit("--request-timeout must be positive")

    env = os.environ.copy()
    if args.live and args.api_key:
        env["OPENAI_API_KEY"] = args.api_key

    destination = args.out or (DEFAULT_LIVE_OUT if args.live else DEFAULT_OUT)
    runs_dir: Path | None = None
    retained: list[Path] = []
    if args.keep_runs:
        runs_dir = _prepare_retained_runs(
            _retained_runs_directory(destination)
        )

    results = []
    with tempfile.TemporaryDirectory(prefix="toolpath-repeat-") as directory:
        for index in range(1, args.repeat + 1):
            run_path = Path(directory) / f"run-{index}.json"
            command = [sys.executable, str(BENCHMARK)]
            if args.live:
                command.extend(
                    [
                        "--base-url",
                        str(args.base_url),
                        "--model",
                        str(args.model),
                        "--max-retries",
                        str(args.max_retries),
                        "--min-free-ram-mb",
                        str(args.min_free_ram_mb),
                        "--max-swap-percent",
                        str(args.max_swap_percent),
                        "--max-swap-growth-mb",
                        str(args.max_swap_growth_mb),
                    ]
                )
                if args.request_timeout is not None:
                    command.extend(
                        ["--request-timeout", str(args.request_timeout)]
                    )
            else:
                command.append("--offline")
            command.extend(
                ["--suite", str(args.suite), "--out", str(run_path)]
            )
            if args.limit is not None:
                command.extend(["--limit", str(args.limit)])
            try:
                subprocess.run(command, check=True, cwd=ROOT, env=env)
            except Exception:
                if runs_dir is not None and run_path.exists():
                    target = runs_dir / run_path.name
                    _copy_report(run_path, target)
                    retained.append(target)
                raise
            if runs_dir is not None:
                target = runs_dir / run_path.name
                _copy_report(run_path, target)
                retained.append(target)
            results.append(json.loads(run_path.read_text(encoding="utf-8")))

    summary = aggregate_live_runs(results) if args.live else aggregate_runs(results)
    if runs_dir is not None:
        summary["retained_reports"] = _retained_report_reference(
            runs_dir, retained
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    if args.live:
        print(
            f"mode={summary['mode']} repeat={summary['repeat_count']} "
            f"pass_rate median={summary['pass_rate']['median']}% "
            f"mean={summary['pass_rate']['mean']}% "
            f"consistent={summary['all_tasks_consistent']}"
        )
    else:
        print(
            f"mode={summary['mode']} repeat={summary['repeat_count']} "
            f"baseline={summary['baseline']['pass_rate']['median']}% "
            f"degraded={summary['degraded']['pass_rate']['median']}% "
            f"consistent={summary['all_tasks_consistent']}"
        )
    print(f"wrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
