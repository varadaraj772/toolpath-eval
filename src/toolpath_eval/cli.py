"""Command line interface: run, diff, inspect, publish."""

from __future__ import annotations

import argparse
import os
import sys
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .assertions import FAILURE_MODE_ORDER
from .fingerprint import compute_offline_plan_hash, compute_suite_hash
from .loaders import (
    LoaderError,
    Suite,
    load_dataset_suite,
    load_packaged_suite,
    load_suite,
)
from .memory import (
    DEFAULT_MAX_SWAP_GROWTH_MB,
    DEFAULT_MAX_SWAP_PERCENT,
    DEFAULT_MIN_FREE_RAM_MB,
    BoundedTrajectoryStore,
    InsufficientMemoryError,
    MemoryGuard,
    MemoryGuardConfig,
    RunSummary,
    preflight,
)
from .mockllm import DEFAULT_FAULT_MAP, ScriptedBackend
from .reporter import (
    compatibility_issues,
    inspect_trajectory,
    load_report,
    markdown_diff,
    save_report,
    summarize,
    verdict,
)
from .runner import OpenAIBackend, run_suite_with_status
from .sanitize import sanitize_suite_reference, set_extra_secret_patterns

DEFAULT_SUITE = "scenarios/core_ops.yaml"
EXIT_ABORTED = 3
EXIT_INTERNAL_ERROR = 2


class CLIError(RuntimeError):
    """User-facing CLI failure."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="toolpath-eval",
        description="Deterministic trajectory regression testing for tool-calling agents.",
    )
    parser.add_argument("--version", action="version", version=f"toolpath-eval {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="Run a scenario suite against a model.")
    run.add_argument("--suite", type=Path, help="YAML suite path.")
    run.add_argument(
        "--dataset",
        choices=("bfcl", "glaive"),
        help="Load a Hugging Face dataset instead of a local suite.",
    )
    run.add_argument("--split", default="simple", help="BFCL split (default: simple).")
    run.add_argument("--limit", type=int, default=None, help="Maximum scenarios to run.")
    run.add_argument("--base-url", default=None, help="OpenAI-compatible base URL.")
    run.add_argument("--model", default=None, help="Model name served by the endpoint.")
    run.add_argument("--api-key", default=None, help="API key (defaults to env or 'local').")
    run.add_argument("--out", type=Path, default=Path("run.json"), help="Report JSON path.")
    run.add_argument("--run-id", default=None, help="Stable run identifier.")
    run.add_argument("--store", type=Path, default=None, help="SQLite trajectory store.")
    run.add_argument("--batch-size", type=int, default=32, help="Store flush batch size.")
    run.add_argument("--max-retries", type=int, default=2, help="Retries per model call.")
    run.add_argument(
        "--request-timeout",
        type=float,
        default=None,
        help="Cap each model request in seconds.",
    )
    run.add_argument(
        "--min-free-ram-mb",
        type=int,
        default=DEFAULT_MIN_FREE_RAM_MB,
        help="Abort when available RAM is below this threshold (0 disables).",
    )
    run.add_argument(
        "--max-swap-percent",
        type=float,
        default=DEFAULT_MAX_SWAP_PERCENT,
        help="Abort when total swap usage reaches this percent (default: 85).",
    )
    run.add_argument(
        "--max-swap-growth-mb",
        type=float,
        default=DEFAULT_MAX_SWAP_GROWTH_MB,
        help="Abort when swap grows by this many MiB since run start (default: 256).",
    )
    run.add_argument("--offline", action="store_true", help="Use the scripted mock model.")
    run.add_argument(
        "--redact-regex",
        action="append",
        default=None,
        help="Additional regex pattern to redact from reports (repeatable).",
    )
    run.add_argument(
        "--fault-profile",
        choices=("baseline", "degraded"),
        default="baseline",
        help="Offline fault injection profile (default: baseline).",
    )
    run.add_argument("--no-streaming", action="store_true", help="Disable HF streaming.")
    run.add_argument("--quiet", action="store_true", help="Suppress per-task progress.")
    run.add_argument(
        "--fail-on-failure",
        action="store_true",
        help="Exit with status 1 when any scenario fails.",
    )
    run.set_defaults(func=cmd_run)

    diff = subparsers.add_parser("diff", help="Compare two run reports as Markdown.")
    diff.add_argument("baseline", type=Path)
    diff.add_argument("candidate", type=Path)
    diff.add_argument("--out", type=Path, default=None, help="Write Markdown to this path.")
    diff.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with status 1 when the verdict is a regression.",
    )
    diff.set_defaults(func=cmd_diff)

    inspect = subparsers.add_parser("inspect", help="Inspect one task in a run report.")
    inspect.add_argument("run", type=Path)
    inspect.add_argument("--task", default=None, help="Task id to inspect.")
    inspect.add_argument("--json", action="store_true", help="Print the raw trajectory JSON.")
    inspect.set_defaults(func=cmd_inspect)

    publish = subparsers.add_parser(
        "publish",
        help="Upload a run report to the Hugging Face Hub (explicit invocation only).",
    )
    publish.add_argument("--run", type=Path, required=True)
    publish.add_argument("--repo-id", required=True, help="For example user/results.")
    publish.add_argument("--path-in-repo", default=None)
    publish.add_argument("--private", dest="private", action="store_true", default=True)
    publish.add_argument("--public", dest="private", action="store_false")
    publish.add_argument("--token", default=None)
    publish.add_argument("--commit-message", default="Add toolpath-eval run report")
    publish.set_defaults(func=cmd_publish)

    return parser


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


def _resolve_suite(args: argparse.Namespace) -> Suite:
    if args.dataset and args.suite is not None:
        raise CLIError("use either --suite or --dataset, not both")
    if args.limit is not None and args.limit < 1:
        raise CLIError("--limit must be at least 1")
    if args.dataset:
        suite = load_dataset_suite(
            args.dataset,
            split=args.split,
            limit=args.limit,
            streaming=not args.no_streaming,
        )
    else:
        path = args.suite
        if path is None:
            candidate = Path(DEFAULT_SUITE)
            suite = (
                load_suite(candidate)
                if candidate.exists()
                else load_packaged_suite()
            )
        else:
            suite = load_suite(path)
        if args.limit is not None:
            suite = suite.model_copy(update={"scenarios": suite.scenarios[: args.limit]})
    if not suite.scenarios:
        raise CLIError("suite resolved to zero scenarios")
    return suite


def _default_run_id() -> str:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return f"run-{stamp}-{uuid.uuid4().hex[:6]}"


def cmd_run(args: argparse.Namespace) -> int:
    if args.fault_profile == "degraded" and not args.offline:
        raise CLIError("--fault-profile is only valid with --offline")
    if args.redact_regex:
        try:
            set_extra_secret_patterns(args.redact_regex)
        except ValueError as exc:
            raise CLIError(str(exc)) from exc
    suite = _resolve_suite(args)
    min_ram = args.min_free_ram_mb if args.min_free_ram_mb > 0 else None
    if min_ram is not None:
        status = preflight(min_ram)
        if not args.quiet:
            print(
                f"RAM pre-flight: {status.available_mb:.0f} MB free "
                f"(threshold {min_ram} MB)",
                file=sys.stderr,
            )

    profile = "offline-baseline" if args.offline else "live"
    request_timeout = args.request_timeout
    backend: Any
    if args.offline:
        if args.fault_profile == "degraded":
            profile = "offline-degraded"
            if request_timeout is None:
                request_timeout = 0.5
        faults = DEFAULT_FAULT_MAP if args.fault_profile == "degraded" else {}
        backend = ScriptedBackend(suite, faults=faults)
        backend.profile = profile
        model = args.model or "scripted-mock"
        base_url = "offline"
        max_retries = 0
    else:
        if not args.base_url:
            raise CLIError("--base-url is required unless --offline is used")
        if not args.model:
            raise CLIError("--model is required unless --offline is used")
        backend = OpenAIBackend(args.base_url, api_key=args.api_key)
        model = args.model
        base_url = args.base_url
        max_retries = args.max_retries
        if args.fault_profile == "degraded":
            raise CLIError("--fault-profile is only valid with --offline")

    run_id = args.run_id or _default_run_id()
    suite_hash = compute_suite_hash(suite)
    offline_plan_hash = compute_offline_plan_hash(suite)
    memory_guard = None
    if not args.offline:
        memory_guard = MemoryGuard(
            MemoryGuardConfig(
                min_available_mb=max(0, args.min_free_ram_mb),
                max_swap_percent=args.max_swap_percent,
                max_swap_growth_mb=args.max_swap_growth_mb,
            )
        )
    store = None
    if args.store is not None:
        store = BoundedTrajectoryStore(args.store, batch_size=args.batch_size)
        store.start_run(
            RunSummary(
                run_id=run_id,
                model=model,
                suite_id=suite.suite_id,
                config={
                    "suite": sanitize_suite_reference(
                        suite.source or suite.suite_id, suite.suite_id
                    ),
                    "suite_id": suite.suite_id,
                    "suite_hash": suite_hash,
                    "offline_plan_hash": offline_plan_hash,
                    "profile": profile,
                },
            )
        )

    total = len(suite.scenarios)
    counter = {"index": 0}

    def progress(scenario, trajectory) -> None:
        if args.quiet:
            return
        counter["index"] += 1
        status = "PASS" if trajectory.passed else trajectory.failure_mode or "FAIL"
        print(
            f"[{counter['index']}/{total}] {scenario.id:<28} {status:<28} "
            f"{trajectory.duration_ms:8.1f} ms",
            file=sys.stderr,
        )

    try:
        outcome = run_suite_with_status(
            suite.scenarios,
            backend,
            model,
            run_id,
            store=store,
            max_retries=max_retries,
            max_request_timeout_s=request_timeout,
            progress=progress,
            memory_guard=memory_guard,
        )
    finally:
        if store is not None:
            store.close()
        close_backend = getattr(backend, "close", None)
        if callable(close_backend):
            close_backend()

    report = summarize(
        outcome.trajectories,
        run_id=run_id,
        suite_id=suite.suite_id,
        suite_name=suite.name,
        model=model,
        base_url=base_url,
        profile=profile,
        config={
            "suite": suite.source or suite.suite_id,
            "suite_id": suite.suite_id,
            "suite_hash": suite_hash,
            "offline_plan_hash": offline_plan_hash,
            "offline": args.offline,
            "fault_profile": args.fault_profile,
            "max_retries": max_retries,
            "request_timeout_s": request_timeout,
            "limit": args.limit,
            "memory_guard": {
                "min_available_mb": args.min_free_ram_mb,
                "max_swap_percent": args.max_swap_percent,
                "max_swap_growth_mb": args.max_swap_growth_mb,
            },
        },
        aborted=outcome.aborted,
        abort_reason=outcome.abort_reason,
        internal_error=outcome.internal_error,
        guard=outcome.guard.model_dump(mode="json") if outcome.guard else None,
        suite_hash=suite_hash,
        offline_plan_hash=offline_plan_hash,
    )
    destination = save_report(report, args.out)

    print(f"run: {report.run_id}")
    print(f"suite: {report.suite_id} ({report.total} scenarios)")
    if report.aborted:
        print(f"aborted: yes ({outcome.completed}/{total} scenarios completed)")
        print(f"abort reason: {report.abort_reason}")
    if report.internal_error:
        print(
            f"internal error: {report.internal_error} "
            f"({outcome.completed}/{total} scenarios completed)"
        )
    print(f"pass rate: {report.pass_rate:.1f}% ({report.passed}/{report.total})")
    print(f"p95 latency: {report.p95_latency_ms:.1f} ms")
    print(f"tokens/task: {report.tokens_per_task:.0f}")
    if report.failures:
        print("failures:")
        for mode in FAILURE_MODE_ORDER:
            count = report.failures.get(mode.value, 0)
            if count:
                print(f"  {mode.value}: {count}")
    print(f"report: {destination}")

    if report.aborted:
        return EXIT_ABORTED
    if report.internal_error:
        return EXIT_INTERNAL_ERROR
    if args.fail_on_failure and report.failed:
        return 1
    return 0


# ---------------------------------------------------------------------------
# diff / inspect / publish
# ---------------------------------------------------------------------------


def cmd_diff(args: argparse.Namespace) -> int:
    baseline = load_report(args.baseline)
    candidate = load_report(args.candidate)
    issues = compatibility_issues(baseline, candidate)
    if issues:
        print("incompatible reports:", file=sys.stderr)
        for issue in issues:
            print(f"  {issue}", file=sys.stderr)
    if baseline.aborted:
        print(
            f"baseline run aborted: {baseline.abort_reason or 'memory guard'}",
            file=sys.stderr,
        )
    if candidate.aborted:
        print(
            f"candidate run aborted: {candidate.abort_reason or 'memory guard'}",
            file=sys.stderr,
        )
    if baseline.internal_error:
        print(f"baseline run internal error: {baseline.internal_error}", file=sys.stderr)
    if candidate.internal_error:
        print(
            f"candidate run internal error: {candidate.internal_error}",
            file=sys.stderr,
        )
    markdown = markdown_diff(baseline, candidate)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(markdown, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(markdown)
    if args.fail_on_regression and verdict(baseline, candidate).startswith("REGRESSION"):
        return 1
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    report = load_report(args.run)
    if args.task is None:
        if report.aborted:
            run_status = f" (ABORTED: {report.abort_reason})"
        elif report.internal_error:
            run_status = f" (INTERNAL ERROR: {report.internal_error})"
        else:
            run_status = ""
        print(f"run: {report.run_id} ({report.total} scenarios){run_status}")
        for trajectory_item in report.trajectories:
            status = (
                "PASS" if trajectory_item.passed else trajectory_item.failure_mode
            )
            print(
                f"{trajectory_item.task_id:<32} {str(status):<28} "
                f"{trajectory_item.duration_ms:8.1f} ms"
            )
        return 0
    selected = next(
        (item for item in report.trajectories if item.task_id == args.task), None
    )
    if selected is None:
        known = ", ".join(item.task_id for item in report.trajectories[:8])
        raise CLIError(f"task not found: {args.task}. Known tasks include: {known}")
    if report.aborted:
        print(
            f"Run status: ABORTED - {report.abort_reason or 'memory guard'}",
            file=sys.stderr if args.json else sys.stdout,
        )
    elif report.internal_error:
        print(
            f"Run status: INTERNAL ERROR - {report.internal_error}",
            file=sys.stderr if args.json else sys.stdout,
        )
    if args.json:
        print(selected.model_dump_json(indent=2))
    else:
        print(inspect_trajectory(selected))
    return 0


def cmd_publish(args: argparse.Namespace) -> int:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - declared dependency
        raise CLIError("huggingface_hub is required to publish") from exc
    if not args.run.exists():
        raise CLIError(f"run report not found: {args.run}")

    api = HfApi(token=args.token)
    try:
        api.create_repo(
            repo_id=args.repo_id,
            repo_type="dataset",
            private=args.private,
            exist_ok=True,
        )
        path_in_repo = args.path_in_repo or f"runs/{args.run.name}"
        api.upload_file(
            path_or_fileobj=str(args.run),
            path_in_repo=path_in_repo,
            repo_id=args.repo_id,
            repo_type="dataset",
            commit_message=args.commit_message,
        )
    except Exception as exc:
        raise CLIError(f"publish failed: {exc}") from exc

    visibility = "private" if args.private else "public"
    print(f"published {args.run} to {args.repo_id} ({visibility}) at {path_in_repo}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (CLIError, LoaderError, InsufficientMemoryError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        if os.environ.get("TOOLPATH_DEBUG"):
            raise
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
