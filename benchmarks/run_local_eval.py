#!/usr/bin/env python3
"""Reproducible local evaluation for tool-calling models.

Offline mode replays the bundled core ops suite through a real local
OpenAI-compatible HTTP server, then runs the same suite with deterministic fault
injection. It exercises the full SDK path without a GPU, network, or paid API key.

Live mode points the same suite at any OpenAI-compatible endpoint:

    python benchmarks/run_local_eval.py \
        --base-url http://localhost:11434/v1 --model qwen3:8b

Artifacts are written to ``benchmarks/results.json``.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from toolpath_eval.fingerprint import (  # noqa: E402
    compute_offline_plan_hash,
    compute_suite_hash,
)
from toolpath_eval.loaders import Suite, load_suite  # noqa: E402
from toolpath_eval.memory import (  # noqa: E402
    DEFAULT_MAX_SWAP_GROWTH_MB,
    DEFAULT_MAX_SWAP_PERCENT,
    DEFAULT_MIN_FREE_RAM_MB,
    BoundedTrajectoryStore,
    MemoryGuard,
    MemoryGuardConfig,
    MemoryMonitor,
    RunSummary,
    available_ram_mb,
    preflight,
)
from toolpath_eval.mockllm import (  # noqa: E402
    DEFAULT_FAULT_MAP,
    MockOpenAIServer,
    SuiteResponder,
)
from toolpath_eval.reporter import (  # noqa: E402
    _markdown_diff_unchecked,
    environment_snapshot,
    summarize,
)
from toolpath_eval.runner import (  # noqa: E402
    OpenAIBackend,
    run_suite,
    run_suite_with_status,
)
from toolpath_eval.sanitize import (  # noqa: E402
    sanitize_base_url,
    sanitize_nested,
    sanitize_suite_reference,
    set_extra_secret_patterns,
)

SUITE_PATH = ROOT / "scenarios" / "core_ops.yaml"
DEFAULT_OUT = ROOT / "benchmarks" / "results.json"


def _run_offline_profile(
    suite: Suite,
    *,
    run_id: str,
    faults: dict[str, str],
    store: BoundedTrajectoryStore,
    timeout_delay_s: float,
    request_timeout_s: float,
):
    responder = SuiteResponder(
        suite, faults=faults, timeout_delay_s=timeout_delay_s
    )
    suite_hash = compute_suite_hash(suite)
    offline_plan_hash = compute_offline_plan_hash(suite)
    with MockOpenAIServer(responder) as server:
        backend = OpenAIBackend(server.base_url)
        backend.profile = "offline-degraded" if faults else "offline-baseline"
        try:
            trajectories = run_suite(
                suite.scenarios,
                backend,
                "toolpath-mock",
                run_id,
                store=store,
                max_retries=0 if faults else 2,
                max_request_timeout_s=request_timeout_s,
                min_free_ram_mb=None,
            )
        finally:
            backend.close()
    report = summarize(
        trajectories,
        run_id=run_id,
        suite_id=suite.suite_id,
        suite_name=suite.name,
        model="toolpath-mock",
        base_url=server.base_url,
        profile=backend.profile,
        config={
            "mode": "offline",
            "faults": faults,
            "request_timeout_s": request_timeout_s,
        },
        suite_hash=suite_hash,
        offline_plan_hash=offline_plan_hash,
    )
    return report


def run_offline(args: argparse.Namespace) -> dict:
    suite = load_suite(args.suite)
    if args.limit is not None:
        if args.limit < 1:
            raise SystemExit("--limit must be at least 1")
        suite = suite.model_copy(update={"scenarios": suite.scenarios[: args.limit]})
    suite_hash = compute_suite_hash(suite)
    offline_plan_hash = compute_offline_plan_hash(suite)
    status = preflight(args.min_free_ram_mb)
    print(
        f"RAM pre-flight: {status.available_mb:.0f} MB free "
        f"(threshold {args.min_free_ram_mb} MB)"
    )

    started = time.perf_counter()
    runs: dict[str, object] = {}
    request_timeout = (
        args.request_timeout if args.request_timeout is not None else 0.5
    )
    with tempfile.TemporaryDirectory(prefix="toolpath-bench-") as directory:
        store_path = Path(directory) / "trajectories.sqlite3"
        with BoundedTrajectoryStore(store_path, batch_size=8) as store:
            store.start_run(
                RunSummary(
                    run_id="offline-benchmark",
                    model="toolpath-mock",
                    suite_id=suite.suite_id,
                    config={"mode": "offline"},
                )
            )
            with MemoryMonitor() as monitor:
                baseline = _run_offline_profile(
                    suite,
                    run_id="offline-baseline",
                    faults={},
                    store=store,
                    timeout_delay_s=args.timeout_delay,
                    request_timeout_s=request_timeout,
                )
                runs["baseline"] = baseline
                if not args.no_degraded:
                    degraded = _run_offline_profile(
                        suite,
                        run_id="offline-degraded",
                        faults=DEFAULT_FAULT_MAP,
                        store=store,
                        timeout_delay_s=args.timeout_delay,
                        request_timeout_s=request_timeout,
                    )
                    runs["degraded"] = degraded
                memory_growth = monitor.growth()
            stored = store.count()
            flushes = store.flush_count

    diff_markdown = None
    if "baseline" in runs and "degraded" in runs:
        diff_markdown = _markdown_diff_unchecked(
            runs["baseline"], runs["degraded"]
        )
        print(diff_markdown)

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "offline",
        "runtime_s": round(time.perf_counter() - started, 3),
        "suite": {
            "id": suite.suite_id,
            "name": suite.name,
            "source": sanitize_suite_reference(
                suite.source or args.suite, suite.suite_id
            ),
            "hash": suite_hash,
            "offline_plan_hash": offline_plan_hash,
            "scenarios": len(suite.scenarios),
        },
        "environment": {
            **environment_snapshot(),
            "available_ram_mb": available_ram_mb(),
        },
        "runs": {
            name: report.model_dump(mode="json") for name, report in runs.items()
        },
        "diff_markdown": diff_markdown,
        "memory": memory_growth.model_dump(mode="json"),
        "store": {
            "trajectories": stored,
            "flush_count": flushes,
            "batch_size": 8,
        },
        "notes": (
            "Offline mode uses a local OpenAI-compatible HTTP server and the scripted "
            "scenario plans. No network requests and no paid API calls are made. The "
            "degraded run injects six deterministic faults to exercise the failure "
            "taxonomy."
        ),
    }
    if not args.no_degraded and "baseline" in runs:
        print(
            f"baseline: {runs['baseline'].passed}/{runs['baseline'].total} passed, "
            f"p95 {runs['baseline'].p95_latency_ms:.1f} ms"
        )
    return result


def run_live(args: argparse.Namespace) -> dict:
    if not args.base_url:
        raise SystemExit("--base-url is required unless --offline is used")
    if not args.model:
        raise SystemExit("--model is required unless --offline is used")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be at least 1")
    suite = load_suite(args.suite)
    scenarios = suite.scenarios[: args.limit] if args.limit else suite.scenarios
    status = preflight(args.min_free_ram_mb)
    print(
        f"RAM pre-flight: {status.available_mb:.0f} MB free "
        f"(threshold {args.min_free_ram_mb} MB)"
    )

    started = time.perf_counter()
    backend = OpenAIBackend(args.base_url, api_key=args.api_key)
    guard = MemoryGuard(
        MemoryGuardConfig(
            min_available_mb=args.min_free_ram_mb,
            max_swap_percent=args.max_swap_percent,
            max_swap_growth_mb=args.max_swap_growth_mb,
        )
    )
    evaluation_config = {
        "mode": "live",
        "model": args.model,
        "base_url": sanitize_base_url(args.base_url),
        "temperature": 0.0,
        "max_retries": args.max_retries,
        "request_timeout_s": args.request_timeout,
        "scenario_timeout_s": sorted(
            {scenario.timeout_s for scenario in scenarios}
        ),
        "min_free_ram_mb": args.min_free_ram_mb,
        "max_swap_percent": args.max_swap_percent,
        "max_swap_growth_mb": args.max_swap_growth_mb,
        "limit": args.limit,
    }
    outcome = None
    with tempfile.TemporaryDirectory(prefix="toolpath-live-") as directory:
        store_path = Path(directory) / "trajectories.sqlite3"
        with BoundedTrajectoryStore(store_path, batch_size=8) as store:
            store.start_run(
                RunSummary(
                    run_id="live-benchmark",
                    model=args.model,
                    suite_id=suite.suite_id,
                    config=evaluation_config,
                )
            )
            with MemoryMonitor() as monitor:
                try:
                    outcome = run_suite_with_status(
                        scenarios,
                        backend,
                        args.model,
                        "live-benchmark",
                        store=store,
                        max_retries=args.max_retries,
                        max_request_timeout_s=args.request_timeout,
                        memory_guard=guard,
                    )
                finally:
                    backend.close()
                memory_growth = monitor.growth()
            stored = store.count()
            flushes = store.flush_count

    assert outcome is not None
    report = summarize(
        outcome.trajectories,
        run_id="live-benchmark",
        suite_id=suite.suite_id,
        suite_name=suite.name,
        model=args.model,
        base_url=args.base_url,
        profile="live",
        config=evaluation_config,
        aborted=outcome.aborted,
        abort_reason=outcome.abort_reason,
        internal_error=outcome.internal_error,
        guard=outcome.guard.model_dump(mode="json") if outcome.guard else None,
        suite_hash=compute_suite_hash(suite),
        offline_plan_hash=compute_offline_plan_hash(suite),
    )
    if outcome.aborted:
        print(f"ABORTED: {outcome.abort_reason}")
    if outcome.internal_error:
        print(f"INTERNAL ERROR: {outcome.internal_error}")
    print(
        f"live: {report.passed}/{report.total} passed, "
        f"p95 {report.p95_latency_ms:.1f} ms, "
        f"{report.tokens_per_task:.0f} tokens/task"
    )
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "live",
        "runtime_s": round(time.perf_counter() - started, 3),
        "aborted": outcome.aborted,
        "abort_reason": outcome.abort_reason,
        "internal_error": outcome.internal_error,
        "suite": {
            "id": suite.suite_id,
            "name": suite.name,
            "source": sanitize_suite_reference(
                suite.source or args.suite, suite.suite_id
            ),
            "hash": compute_suite_hash(suite),
            "offline_plan_hash": compute_offline_plan_hash(suite),
            "scenarios": len(scenarios),
        },
        "environment": {
            **environment_snapshot(),
            "available_ram_mb": available_ram_mb(),
        },
        "runs": {"live": report.model_dump(mode="json")},
        "diff_markdown": None,
        "memory": memory_growth.model_dump(mode="json"),
        "guard": outcome.guard.model_dump(mode="json") if outcome.guard else None,
        "store": {
            "trajectories": stored,
            "flush_count": flushes,
            "batch_size": 8,
        },
        "notes": "Live run against an OpenAI-compatible local endpoint.",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use the local mock model.")
    parser.add_argument("--suite", type=Path, default=SUITE_PATH)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=None,
        help="Per-request timeout. Defaults to 0.5s offline; scenario timeout live.",
    )
    parser.add_argument(
        "--timeout-delay",
        type=float,
        default=0.6,
        help="Server delay for the offline timeout fault.",
    )
    parser.add_argument("--min-free-ram-mb", type=int, default=DEFAULT_MIN_FREE_RAM_MB)
    parser.add_argument(
        "--max-swap-percent", type=float, default=DEFAULT_MAX_SWAP_PERCENT
    )
    parser.add_argument("--max-swap-growth-mb", type=float, default=DEFAULT_MAX_SWAP_GROWTH_MB)
    parser.add_argument(
        "--redact-regex",
        action="append",
        default=None,
        help="Additional regex pattern to redact from results (repeatable).",
    )
    parser.add_argument("--no-degraded", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.redact_regex:
        set_extra_secret_patterns(args.redact_regex)
    result = run_offline(args) if args.offline else run_live(args)
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    import json

    destination.write_text(
        json.dumps(sanitize_nested(result), indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
