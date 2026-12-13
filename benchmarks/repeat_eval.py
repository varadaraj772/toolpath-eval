#!/usr/bin/env python3
"""Repeat the offline benchmark and report deterministic stability statistics."""

from __future__ import annotations

import argparse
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

DEFAULT_OUT = ROOT / "benchmarks" / "repeat_results.json"
BENCHMARK = ROOT / "benchmarks" / "run_local_eval.py"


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


def _mode_statistics(reports: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    trajectories_by_task: dict[str, list[dict[str, Any]]] = {}
    pass_rates: list[float] = []
    p50: list[float] = []
    p95: list[float] = []
    tool_calls: list[int] = []
    retries: list[int] = []
    agent_latency: list[float] = []
    harness_latency: list[float] = []
    durations: list[float] = []
    timeout_latency: list[float] = []

    for result in reports:
        report = result["runs"][mode]
        pass_rates.append(float(report["pass_rate"]))
        p50.append(float(report["p50_latency_ms"]))
        p95.append(float(report["p95_latency_ms"]))
        tool_calls.append(sum(len(t["tool_calls"]) for t in report["trajectories"]))
        retries.append(int(report.get("retries", 0)))
        for trajectory in report["trajectories"]:
            task = trajectory["task_id"]
            trajectories_by_task.setdefault(task, []).append(trajectory)
            durations.append(float(trajectory["duration_ms"]))
            agent = float(trajectory.get("llm_latency_ms", 0.0))
            tools = sum(
                float(call.get("latency_ms", 0.0))
                for call in trajectory.get("tool_calls", [])
            )
            if task == "http-ticket-create":
                timeout_latency.append(float(trajectory["duration_ms"]))
            else:
                agent_latency.append(agent)
                harness_latency.append(max(0.0, float(trajectory["duration_ms"]) - agent - tools))

    consistency = {
        task: {
            "runs": len(items),
            "passes": sum(1 for item in items if item["passed"]),
            "consistent": all(item["passed"] for item in items)
            or all(not item["passed"] for item in items),
        }
        for task, items in sorted(trajectories_by_task.items())
    }

    return {
        "runs": len(reports),
        "pass_rate": {
            "values": pass_rates,
            "min": min(pass_rates) if pass_rates else 0.0,
            "max": max(pass_rates) if pass_rates else 0.0,
            "median": round(statistics.median(pass_rates), 2) if pass_rates else 0.0,
        },
        "run_p50_ms": {"values": p50, "median": round(statistics.median(p50), 2) if p50 else 0.0, "iqr": iqr(p50)},
        "run_p95_ms": {"values": p95, "median": round(statistics.median(p95), 2) if p95 else 0.0, "iqr": iqr(p95)},
        "duration_ms": {"iqr": iqr(durations), "median": round(statistics.median(durations), 2) if durations else 0.0},
        "agent_latency_ms": {"iqr": iqr(agent_latency), "median": round(statistics.median(agent_latency), 2) if agent_latency else 0.0},
        "harness_latency_ms": {"iqr": iqr(harness_latency), "median": round(statistics.median(harness_latency), 2) if harness_latency else 0.0},
        "fault_timeout_ms": {"iqr": iqr(timeout_latency), "median": round(statistics.median(timeout_latency), 2) if timeout_latency else None},
        "tool_calls": {"values": tool_calls, "median": round(statistics.median(tool_calls), 2) if tool_calls else 0.0},
        "retries": {"values": retries, "median": round(statistics.median(retries), 2) if retries else 0.0},
        "per_task": consistency,
        "all_tasks_consistent": all(item["consistent"] for item in consistency.values()),
    }


def aggregate_runs(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        raise ValueError("at least one benchmark result is required")
    return {
        "repeat_count": len(results),
        "baseline": _mode_statistics(results, "baseline"),
        "degraded": _mode_statistics(results, "degraded"),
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
        f"repeat={summary['repeat_count']} "
        f"baseline={summary['baseline']['pass_rate']['median']}% "
        f"degraded={summary['degraded']['pass_rate']['median']}% "
        f"consistent={summary['baseline']['all_tasks_consistent']}/"
        f"{summary['degraded']['all_tasks_consistent']}"
    )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
