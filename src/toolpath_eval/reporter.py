"""Run summaries, Markdown regression diffs, and inspection output."""

from __future__ import annotations

import hmac
import json
import platform
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from .assertions import (
    FAILURE_MODE_DESCRIPTIONS,
    FAILURE_MODE_ORDER,
)
from .fingerprint import (
    NON_EVALUATION_CONFIG_KEYS,
    REPORT_HASH_FIELD,
    SCHEMA_VERSION,
    compute_report_hash,
    compute_run_fingerprint,
)
from .runner import Trajectory
from .sanitize import (
    sanitize_base_url,
    sanitize_nested,
    sanitize_text,
)

JSONDict = dict[str, Any]


class ReportIntegrityError(ValueError):
    """A stored report's content no longer matches its recorded hash."""


_PACKAGES = (
    "pydantic",
    "openai",
    "datasets",
    "huggingface-hub",
    "psutil",
    "pyyaml",
)


class RunReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = SCHEMA_VERSION
    run_id: str
    suite_id: str
    suite_hash: str = ""
    offline_plan_hash: str = ""
    run_fingerprint: str = ""
    report_hash: str = ""
    suite_name: str = ""
    model: str
    base_url: str = ""
    profile: str = "live"
    started_at: str
    finished_at: str
    duration_s: float = 0.0
    total: int
    passed: int
    failed: int
    pass_rate: float
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    mean_latency_ms: float = 0.0
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_per_task: float = 0.0
    usage_estimated: bool = False
    retries: int = 0
    failures: dict[str, int] = Field(default_factory=dict)
    trajectories: list[Trajectory] = Field(default_factory=list)
    config: JSONDict = Field(default_factory=dict)
    environment: JSONDict = Field(default_factory=dict)
    aborted: bool = False
    abort_reason: str | None = None
    internal_error: str | None = None
    guard: JSONDict | None = None

    @field_validator("base_url", mode="before")
    @classmethod
    def _sanitize_base_url(cls, value: Any) -> str:
        return sanitize_base_url(value)

    @model_validator(mode="after")
    def _sanitize_config(self) -> RunReport:
        self.suite_name = sanitize_text(self.suite_name) or ""
        self.config = sanitize_nested(self.config)
        self.environment = sanitize_nested(self.environment)
        self.guard = sanitize_nested(self.guard)
        self.abort_reason = sanitize_text(self.abort_reason)
        self.internal_error = sanitize_text(self.internal_error)
        self.trajectories = [
            Trajectory.model_validate(
                sanitize_nested(trajectory.model_dump(mode="json"))
            )
            for trajectory in self.trajectories
        ]
        return self

    @property
    def failure_count(self) -> int:
        return sum(self.failures.values())

    def model_dump(self, *args: Any, **kwargs: Any) -> JSONDict:
        payload = sanitize_nested(super().model_dump(*args, **kwargs))
        payload[REPORT_HASH_FIELD] = compute_report_hash(payload)
        return payload

    def model_dump_json(self, *, indent: int | None = None, **kwargs: Any) -> str:
        payload = self.model_dump(mode="json", **kwargs)
        return json.dumps(
            payload, indent=indent, ensure_ascii=False, default=str
        )


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * (p / 100.0)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


def environment_snapshot() -> JSONDict:
    packages: dict[str, str] = {}
    for package in _PACKAGES:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:  # pragma: no cover - dev environment only
            packages[package] = "not-installed"
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": packages,
    }


def summarize(
    trajectories: list[Trajectory],
    *,
    run_id: str,
    suite_id: str,
    suite_name: str = "",
    model: str,
    base_url: str = "",
    profile: str = "live",
    config: JSONDict | None = None,
    started_at: datetime | None = None,
    finished_at: datetime | None = None,
    aborted: bool = False,
    abort_reason: str | None = None,
    internal_error: str | None = None,
    guard: JSONDict | None = None,
    suite_hash: str = "",
    offline_plan_hash: str = "",
) -> RunReport:
    if not trajectories and not aborted and not internal_error:
        raise ValueError("cannot summarize an empty trajectory list")

    total = len(trajectories)
    passed = sum(1 for trajectory in trajectories if trajectory.passed)
    durations = [trajectory.duration_ms for trajectory in trajectories]
    latencies = [trajectory.llm_latency_ms for trajectory in trajectories]
    usage_total = sum(trajectory.usage.total_tokens for trajectory in trajectories)
    prompt_total = sum(trajectory.usage.prompt_tokens for trajectory in trajectories)
    completion_total = sum(
        trajectory.usage.completion_tokens for trajectory in trajectories
    )
    failures = Counter(
        trajectory.failure_mode or "UNCLASSIFIED"
        for trajectory in trajectories
        if not trajectory.passed
    )

    starts = [
        _parse_time(trajectory.started_at)
        for trajectory in trajectories
        if trajectory.started_at
    ]
    now = datetime.now(timezone.utc)
    begin = started_at or (min(starts) if starts else now)
    end = finished_at or max(
        (
            _parse_time(trajectory.started_at)
            + timedelta(milliseconds=trajectory.duration_ms)
            for trajectory in trajectories
        ),
        default=begin,
    )

    for trajectory in trajectories:
        trajectory.base_url = sanitize_base_url(trajectory.base_url)
    safe_config = sanitize_nested(config or {})
    safe_base_url = sanitize_base_url(base_url)
    trajectories = [
        Trajectory.model_validate(
            sanitize_nested(trajectory.model_dump(mode="json"))
        )
        for trajectory in trajectories
    ]
    fingerprint = compute_run_fingerprint(
        schema_version=SCHEMA_VERSION,
        suite_id=suite_id,
        suite_hash=suite_hash,
        offline_plan_hash=offline_plan_hash,
        model=model,
        profile=profile,
        base_url=safe_base_url,
        config=safe_config,
    )

    return RunReport(
        schema_version=SCHEMA_VERSION,
        run_id=run_id,
        suite_id=suite_id,
        suite_hash=suite_hash,
        offline_plan_hash=offline_plan_hash,
        run_fingerprint=fingerprint,
        suite_name=suite_name,
        model=model,
        base_url=safe_base_url,
        profile=profile,
        started_at=begin.isoformat(),
        finished_at=end.isoformat(),
        duration_s=round((end - begin).total_seconds(), 3),
        total=total,
        passed=passed,
        failed=total - passed,
        pass_rate=round(100.0 * passed / total, 2) if total else 0.0,
        p50_latency_ms=round(percentile(durations, 50), 2),
        p95_latency_ms=round(percentile(durations, 95), 2),
        mean_latency_ms=round(sum(durations) / total, 2) if total else 0.0,
        total_tokens=usage_total,
        prompt_tokens=prompt_total,
        completion_tokens=completion_total,
        tokens_per_task=round(usage_total / total, 2) if total else 0.0,
        usage_estimated=any(trajectory.usage_estimated for trajectory in trajectories),
        retries=sum(trajectory.retry_count for trajectory in trajectories),
        failures=dict(sorted(failures.items())),
        trajectories=trajectories,
        config={
            "mean_llm_latency_ms": (
                round(sum(latencies) / total, 2) if total else 0.0
            ),
            **safe_config,
        },
        environment=environment_snapshot(),
        aborted=aborted,
        abort_reason=abort_reason,
        internal_error=internal_error,
        guard=guard,
    )


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _delta_pct(baseline: float, candidate: float) -> float | None:
    if baseline == 0:
        return None
    return (candidate - baseline) / baseline * 100.0


def _format_pct_delta(baseline: float, candidate: float) -> str:
    delta = _delta_pct(baseline, candidate)
    if delta is None:
        return "n/a"
    return f"{delta:+.1f}%"


_MISSING = object()


def _render_compat_value(value: Any, limit: int = 80) -> str:
    if value is _MISSING:
        return "<missing>"
    rendered = repr(value)
    return rendered if len(rendered) <= limit else rendered[: limit - 3] + "..."


def compatibility_issues(
    baseline: RunReport,
    candidate: RunReport,
) -> list[str]:
    """Return reasons why two reports should not be compared directly.

    Every configuration key is evaluation-relevant unless it is explicitly
    classified as non-evaluation metadata. Unknown, custom, nested, and missing
    keys are compared by default.
    """

    issues: list[str] = []
    if (
        baseline.schema_version != SCHEMA_VERSION
        or candidate.schema_version != SCHEMA_VERSION
    ):
        issues.append(
            "unsupported schema version: "
            f"{baseline.schema_version} vs {candidate.schema_version}; "
            f"this build supports {SCHEMA_VERSION}"
        )
    if baseline.suite_id != candidate.suite_id:
        issues.append(
            f"suite mismatch: {baseline.suite_id!r} vs {candidate.suite_id!r}"
        )
    if (baseline.suite_hash or candidate.suite_hash) and (
        baseline.suite_hash != candidate.suite_hash
    ):
        issues.append(
            "suite content hash mismatch: "
            f"{baseline.suite_hash or '<missing>'} vs "
            f"{candidate.suite_hash or '<missing>'}"
        )
    if (baseline.offline_plan_hash or candidate.offline_plan_hash) and (
        baseline.offline_plan_hash != candidate.offline_plan_hash
    ):
        issues.append(
            "offline plan hash mismatch: "
            f"{baseline.offline_plan_hash or '<missing>'} vs "
            f"{candidate.offline_plan_hash or '<missing>'}"
        )
    if baseline.model != candidate.model:
        issues.append(
            f"model mismatch: {baseline.model!r} vs {candidate.model!r}"
        )
    if baseline.profile != candidate.profile:
        issues.append(
            f"profile mismatch: {baseline.profile!r} vs {candidate.profile!r}"
        )
    if baseline.total != candidate.total:
        issues.append(
            f"scenario count mismatch: {baseline.total} vs {candidate.total}"
        )
    if (baseline.run_fingerprint or candidate.run_fingerprint) and (
        baseline.run_fingerprint != candidate.run_fingerprint
    ):
        issues.append(
            "run fingerprint mismatch: "
            f"{baseline.run_fingerprint or '<missing>'} vs "
            f"{candidate.run_fingerprint or '<missing>'}"
        )
    keys = sorted(
        (set(baseline.config) | set(candidate.config))
        - NON_EVALUATION_CONFIG_KEYS
    )
    for key in keys:
        before = baseline.config.get(key, _MISSING)
        after = candidate.config.get(key, _MISSING)
        if before != after:
            issues.append(
                f"config.{key} mismatch: {_render_compat_value(before)} vs "
                f"{_render_compat_value(after)}"
            )
    return issues


def _verdict(
    baseline: RunReport,
    candidate: RunReport,
    *,
    enforce_compatibility: bool,
) -> str:
    if baseline.aborted or candidate.aborted:
        return "INCONCLUSIVE (aborted run)"
    if baseline.internal_error or candidate.internal_error:
        return "INCONCLUSIVE (internal error)"
    if enforce_compatibility and compatibility_issues(baseline, candidate):
        return "INCONCLUSIVE (incompatible reports)"
    pass_delta = candidate.pass_rate - baseline.pass_rate
    if pass_delta < 0:
        return "REGRESSION"
    if pass_delta > 0:
        return "IMPROVEMENT"
    p95_delta = _delta_pct(baseline.p95_latency_ms, candidate.p95_latency_ms)
    if p95_delta is not None and p95_delta > 10:
        return "REGRESSION (latency)"
    token_delta = _delta_pct(baseline.tokens_per_task, candidate.tokens_per_task)
    if token_delta is not None and token_delta > 10:
        return "REGRESSION (tokens)"
    return "UNCHANGED"


def verdict(baseline: RunReport, candidate: RunReport) -> str:
    """Return a compatibility-enforced verdict for ordinary CLI and library use."""

    return _verdict(
        baseline, candidate, enforce_compatibility=True
    )


def _markdown_diff(
    baseline: RunReport,
    candidate: RunReport,
    *,
    title: str,
    enforce_compatibility: bool,
) -> str:
    pass_delta = candidate.pass_rate - baseline.pass_rate
    issues = (
        compatibility_issues(baseline, candidate) if enforce_compatibility else []
    )
    result = _verdict(
        baseline, candidate, enforce_compatibility=enforce_compatibility
    )
    lines: list[str] = [
        f"## {title}",
        "",
        f"**Baseline:** `{baseline.run_id}` on `{baseline.model}` "
        f"({baseline.passed}/{baseline.total} passed)",
        f"**Candidate:** `{candidate.run_id}` on `{candidate.model}` "
        f"({candidate.passed}/{candidate.total} passed)",
        f"**Verdict:** {result}",
        "",
    ]
    if issues:
        lines.extend(
            [
                "**Compatibility:** INCONCLUSIVE",
                *[f"- {issue}" for issue in issues],
                "",
            ]
        )
    if baseline.aborted:
        lines.insert(
            -1,
            f"**Baseline status:** ABORTED - {baseline.abort_reason or 'memory guard'}",
        )
    if candidate.aborted:
        lines.insert(
            -1,
            f"**Candidate status:** ABORTED - {candidate.abort_reason or 'memory guard'}",
        )
    if baseline.internal_error:
        lines.insert(
            -1,
            f"**Baseline status:** INTERNAL ERROR - {baseline.internal_error}",
        )
    if candidate.internal_error:
        lines.insert(
            -1,
            f"**Candidate status:** INTERNAL ERROR - {candidate.internal_error}",
        )
    lines.extend(
        [
            "| Metric | Baseline | Candidate | Delta |",
            "| --- | ---: | ---: | ---: |",
            (
                f"| Pass rate | {baseline.pass_rate:.1f}% "
                f"({baseline.passed}/{baseline.total}) | "
                f"{candidate.pass_rate:.1f}% ({candidate.passed}/{candidate.total}) | "
                f"{pass_delta:+.1f} pp |"
            ),
            (
                f"| p95 latency | {baseline.p95_latency_ms:.1f} ms | "
                f"{candidate.p95_latency_ms:.1f} ms | "
                f"{_format_pct_delta(baseline.p95_latency_ms, candidate.p95_latency_ms)} |"
            ),
            (
                f"| Tokens / task | {baseline.tokens_per_task:.0f} | "
                f"{candidate.tokens_per_task:.0f} | "
                f"{_format_pct_delta(baseline.tokens_per_task, candidate.tokens_per_task)} |"
            ),
            (
                f"| Failures | {baseline.failure_count} | {candidate.failure_count} | "
                f"{candidate.failure_count - baseline.failure_count:+d} |"
            ),
            (
                f"| Retries | {baseline.retries} | {candidate.retries} | "
                f"{candidate.retries - baseline.retries:+d} |"
            ),
            "",
            "### Failure mode deltas",
            "",
            "| Failure mode | Baseline | Candidate | Delta |",
            "| --- | ---: | ---: | ---: |",
        ]
    )

    modes: set[str] = set(baseline.failures) | set(candidate.failures)
    ordered: list[str] = [
        mode.value for mode in FAILURE_MODE_ORDER if mode.value in modes
    ]
    ordered.extend(sorted(mode for mode in modes if mode not in ordered))
    for mode in ordered:
        before = baseline.failures.get(mode, 0)
        after = candidate.failures.get(mode, 0)
        lines.append(f"| `{mode}` | {before} | {after} | {after - before:+d} |")
    if not ordered:
        lines.append("| none | 0 | 0 | +0 |")

    before_failures = {
        trajectory.task_id
        for trajectory in baseline.trajectories
        if not trajectory.passed
    }
    after_failures = {
        trajectory.task_id
        for trajectory in candidate.trajectories
        if not trajectory.passed
    }
    regressed = sorted(after_failures - before_failures)
    fixed = sorted(before_failures - after_failures)

    lines.extend(["", "### Task transitions", ""])
    if regressed:
        lines.append("Newly failing:")
        lines.extend(f"- `{task_id}`" for task_id in regressed)
    if fixed:
        lines.append("Newly passing:")
        lines.extend(f"- `{task_id}`" for task_id in fixed)
    if not regressed and not fixed:
        lines.append("No task-level changes.")
    lines.append("")
    return "\n".join(lines)


def markdown_diff(
    baseline: RunReport,
    candidate: RunReport,
    *,
    title: str = "Toolpath regression report",
) -> str:
    """Render a compatibility-enforced Markdown comparison."""

    return _markdown_diff(
        baseline,
        candidate,
        title=title,
        enforce_compatibility=True,
    )


def _markdown_diff_unchecked(
    baseline: RunReport,
    candidate: RunReport,
    *,
    title: str = "Toolpath regression report",
) -> str:
    """Internal benchmark-only renderer for intentional fault-injected comparisons."""

    return _markdown_diff(
        baseline,
        candidate,
        title=title,
        enforce_compatibility=False,
    )


def failure_taxonomy_table(counts: dict[str, int] | None = None) -> str:
    counts = counts or {}
    lines = [
        "| Failure mode | Meaning | Count |",
        "| --- | --- | ---: |",
    ]
    for mode in FAILURE_MODE_ORDER:
        lines.append(
            f"| `{mode.value}` | {FAILURE_MODE_DESCRIPTIONS[mode]} | "
            f"{counts.get(mode.value, 0)} |"
        )
    return "\n".join(lines)


def inspect_trajectory(trajectory: Trajectory, *, max_result_chars: int = 600) -> str:
    status = "PASS" if trajectory.passed else f"FAIL ({trajectory.failure_mode})"
    lines = [
        f"# {trajectory.task_name or trajectory.task_id}",
        "",
        f"- task: `{trajectory.task_id}`",
        f"- run: `{trajectory.run_id}`",
        f"- model: `{trajectory.model}`",
        f"- profile: `{trajectory.profile}`",
        f"- status: {status}",
        f"- duration: {trajectory.duration_ms:.1f} ms",
        (
            f"- tokens: prompt={trajectory.usage.prompt_tokens} "
            f"completion={trajectory.usage.completion_tokens} "
            f"total={trajectory.usage.total_tokens}"
        ),
        f"- tokens/sec: {trajectory.tokens_per_sec:.1f}",
        f"- retries: {trajectory.retry_count}",
        f"- stop reason: `{trajectory.stop_reason}`",
        f"- initial state SHA-256: `{trajectory.initial_state_hash}`",
        f"- final state SHA-256: `{trajectory.final_state_hash}`",
    ]
    if trajectory.error:
        lines.append(f"- error: {trajectory.error}")
    if trajectory.failure_detail:
        lines.append(f"- failure detail: {trajectory.failure_detail}")

    lines.extend(["", "## Turns", ""])
    for turn in trajectory.turns:
        preview = (turn.assistant_content or "").strip()
        if len(preview) > 240:
            preview = preview[:240] + "..."
        lines.append(
            f"{turn.index + 1}. user: {turn.user.strip()} "
            f"({turn.tool_calls} tool call(s), {turn.latency_ms:.1f} ms)"
        )
        if preview:
            lines.append(f"   assistant: {preview}")

    lines.extend(["", "## Tool calls", ""])
    if not trajectory.tool_calls:
        lines.append("No tool calls were made.")
    for index, call in enumerate(trajectory.tool_calls, start=1):
        arguments = (
            json.dumps(call.arguments, sort_keys=True, ensure_ascii=False)
            if call.arguments is not None
            else call.raw_arguments
        )
        lines.append(
            f"{index}. turn {call.turn + 1}, step {call.step + 1}: "
            f"`{call.name}` ({call.latency_ms:.1f} ms)"
        )
        lines.append(f"   args: {arguments}")
        if call.parse_error or call.schema_error:
            lines.append(f"   validation: {call.parse_error or call.schema_error}")
        rendered_result = call.result
        if len(rendered_result) > max_result_chars:
            rendered_result = rendered_result[:max_result_chars] + "..."
        lines.append(f"   result: {rendered_result}")

    lines.extend(["", "## Sandbox diff", ""])
    diff = trajectory.sandbox_diff
    if diff.files_added:
        lines.append("Files added:")
        for path, content in sorted(diff.files_added.items()):
            lines.append(f"- `{path}` ({len(content)} bytes)")
    if diff.files_changed:
        lines.append("Files changed:")
        for path in sorted(diff.files_changed):
            lines.append(f"- `{path}`")
    if diff.files_removed:
        lines.append("Files removed:")
        lines.extend(f"- `{path}`" for path in diff.files_removed)
    if diff.sqlite_changed:
        lines.append("SQLite databases changed:")
        lines.extend(f"- `{name}`" for name in diff.sqlite_changed)
    lines.append(f"HTTP calls recorded: {diff.http_requests}")
    if not any(
        [
            diff.files_added,
            diff.files_changed,
            diff.files_removed,
            diff.sqlite_changed,
            diff.http_requests,
        ]
    ):
        lines.append("No sandbox mutations.")

    lines.extend(["", "## Assertions", ""])
    if not trajectory.assertions:
        lines.append("No assertion results recorded.")
    for assertion in trajectory.assertions:
        marker = "PASS" if assertion.get("passed") else "FAIL"
        lines.append(
            f"- {marker} `{assertion.get('name')}`: {assertion.get('detail', '')}"
        )
    lines.append("")
    return "\n".join(lines)


def save_report(report: RunReport, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = report.model_dump(mode="json")
    destination.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return destination


def load_report(path: str | Path) -> RunReport:
    text = Path(path).read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid report JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"report must be a JSON object: {path}")
    stored_hash = payload.get(REPORT_HASH_FIELD, "")
    if stored_hash:
        expected = compute_report_hash(payload)
        if not hmac.compare_digest(str(stored_hash), expected):
            raise ReportIntegrityError(
                f"report hash mismatch in {path}: content changed after it was saved"
            )
    return RunReport.model_validate(payload)


__all__ = [
    "ReportIntegrityError",
    "RunReport",
    "compatibility_issues",
    "environment_snapshot",
    "failure_taxonomy_table",
    "inspect_trajectory",
    "load_report",
    "markdown_diff",
    "percentile",
    "save_report",
    "summarize",
    "verdict",
]
