"""Deterministic trajectory assertions and failure classification.

All assertions are pure functions over a completed trajectory and, where required, a
sandbox snapshot. They never call a model, so they can run in CI with no endpoint.

Failure classification uses a fixed precedence. The first matching rule wins, which
keeps reports stable across runs:

1. ``TIMEOUT``
2. ``SCHEMA_VALIDATION_ERROR`` (tool arguments or final structured output)
3. ``INFINITE_LOOP``
4. ``PREMATURE_STOP`` (no tool calls when tools were required, or step limit hit)
5. ``WRONG_TOOL_SELECTED`` (missing/reordered calls or wrong argument values)
6. ``SANDBOX_STATE_MISMATCH``

Any unexpected runtime failure falls back to ``PREMATURE_STOP`` with the runner error
preserved in ``failure_detail``.
"""

from __future__ import annotations

import json
from enum import Enum
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .loaders import ExpectedCall, Scenario, StateExpectation
from .runner import Trajectory
from .sandbox import Sandbox, SandboxState, build_pydantic_model, normalize_path

JSONDict = dict[str, Any]


class FailureMode(str, Enum):
    SCHEMA_VALIDATION_ERROR = "SCHEMA_VALIDATION_ERROR"
    WRONG_TOOL_SELECTED = "WRONG_TOOL_SELECTED"
    INFINITE_LOOP = "INFINITE_LOOP"
    PREMATURE_STOP = "PREMATURE_STOP"
    SANDBOX_STATE_MISMATCH = "SANDBOX_STATE_MISMATCH"
    TIMEOUT = "TIMEOUT"


FAILURE_MODE_DESCRIPTIONS: dict[FailureMode, str] = {
    FailureMode.SCHEMA_VALIDATION_ERROR: (
        "Tool arguments or final structured output failed Pydantic validation."
    ),
    FailureMode.WRONG_TOOL_SELECTED: (
        "The agent called the wrong tool, skipped a required tool, called tools out of "
        "order, or supplied incorrect argument values."
    ),
    FailureMode.INFINITE_LOOP: (
        "The agent repeated an identical tool and argument cycle instead of progressing."
    ),
    FailureMode.PREMATURE_STOP: (
        "The agent stopped before doing required work, or hit the step limit."
    ),
    FailureMode.SANDBOX_STATE_MISMATCH: (
        "The final filesystem, SQLite, or HTTP state did not match the specification."
    ),
    FailureMode.TIMEOUT: "The scenario exceeded its wall-clock deadline.",
}

FAILURE_MODE_ORDER: tuple[FailureMode, ...] = (
    FailureMode.SCHEMA_VALIDATION_ERROR,
    FailureMode.WRONG_TOOL_SELECTED,
    FailureMode.INFINITE_LOOP,
    FailureMode.PREMATURE_STOP,
    FailureMode.SANDBOX_STATE_MISMATCH,
    FailureMode.TIMEOUT,
)


class AssertionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    passed: bool
    detail: str = ""
    failure_mode: FailureMode | None = None


class EvaluationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    failure_mode: FailureMode | None = None
    failure_detail: str | None = None
    assertions: list[AssertionResult] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Assertions
# ---------------------------------------------------------------------------


def assert_tool_called(
    trajectory: Trajectory,
    name: str,
    min_times: int = 1,
) -> AssertionResult:
    count = sum(1 for call in trajectory.tool_calls if call.name == name)
    passed = count >= min_times
    return AssertionResult(
        name="tool_called",
        passed=passed,
        detail=(
            f"{name} called {count} time(s); required at least {min_times}"
            if not passed
            else f"{name} called {count} time(s)"
        ),
        failure_mode=None if passed else FailureMode.WRONG_TOOL_SELECTED,
    )


def assert_call_order(trajectory: Trajectory, expected: list[str]) -> AssertionResult:
    actual = trajectory.tool_sequence
    position = 0
    for name in expected:
        while position < len(actual) and actual[position] != name:
            position += 1
        if position >= len(actual):
            return AssertionResult(
                name="call_order",
                passed=False,
                detail=f"expected ordered calls {expected}; observed {actual}",
                failure_mode=FailureMode.WRONG_TOOL_SELECTED,
            )
        position += 1
    return AssertionResult(
        name="call_order",
        passed=True,
        detail=f"observed expected order {expected}",
    )


def assert_max_tool_calls(trajectory: Trajectory, maximum: int) -> AssertionResult:
    count = len(trajectory.tool_calls)
    passed = count <= maximum
    return AssertionResult(
        name="max_tool_calls",
        passed=passed,
        detail=(
            f"observed {count} tool call(s); maximum allowed is {maximum}"
            if not passed
            else f"observed {count} tool call(s) within the limit of {maximum}"
        ),
        failure_mode=None if passed else FailureMode.WRONG_TOOL_SELECTED,
    )


def assert_no_loop(trajectory: Trajectory, max_repeats: int = 3) -> AssertionResult:
    """Detect consecutive repeated tool+args cycles.

    A single repeated call must appear ``max_repeats`` times consecutively to fail.
    Multi-call cycles of length 2-3 fail after two full consecutive repetitions when
    they account for at least ``max_repeats`` calls.
    """

    signatures = [call.signature for call in trajectory.tool_calls]
    count = len(signatures)
    for window in (1, 2, 3):
        if count < window * 2:
            continue
        for start in range(0, count - window * 2 + 1):
            block = signatures[start:start + window]
            repeats = 1
            while (
                start + (repeats + 1) * window <= count
                and signatures[
                    start + repeats * window:start + (repeats + 1) * window
                ] == block
            ):
                repeats += 1
            total = repeats * window
            single_failure = window == 1 and repeats >= max_repeats
            cycle_failure = window > 1 and repeats >= 2 and total >= max_repeats
            if single_failure or cycle_failure:
                rendered = " -> ".join(call.name for call in trajectory.tool_calls[
                    start:start + total
                ])
                return AssertionResult(
                    name="no_loop",
                    passed=False,
                    detail=f"repeated cycle of {total} calls detected: {rendered}",
                    failure_mode=FailureMode.INFINITE_LOOP,
                )
    return AssertionResult(
        name="no_loop",
        passed=True,
        detail=f"no repeated cycle over {count} tool call(s)",
    )


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return stripped


def assert_pydantic_output(
    trajectory: Trajectory,
    schema: JSONDict | type[BaseModel],
    *,
    source: str = "final",
) -> AssertionResult:
    """Validate the final assistant message (or a tool result) as structured output."""

    if source == "final":
        payload = trajectory.final_content
        if payload is None:
            return AssertionResult(
                name="pydantic_output",
                passed=False,
                detail="no final assistant content to validate",
                failure_mode=FailureMode.PREMATURE_STOP,
            )
    else:
        matches = [call for call in trajectory.tool_calls if call.name == source]
        if not matches:
            return AssertionResult(
                name="pydantic_output",
                passed=False,
                detail=f"no tool result from {source!r} to validate",
                failure_mode=FailureMode.WRONG_TOOL_SELECTED,
            )
        payload = matches[-1].result

    try:
        parsed = json.loads(_strip_code_fence(payload))
    except json.JSONDecodeError as exc:
        return AssertionResult(
            name="pydantic_output",
            passed=False,
            detail=f"final output is not valid JSON: {exc}",
            failure_mode=FailureMode.SCHEMA_VALIDATION_ERROR,
        )

    try:
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            schema.model_validate(parsed)
        else:
            model = build_pydantic_model("Output", cast(JSONDict, schema))
            model.model_validate(parsed)
    except ValidationError as exc:
        return AssertionResult(
            name="pydantic_output",
            passed=False,
            detail=f"structured output failed validation: {exc.errors(include_url=False)}",
            failure_mode=FailureMode.SCHEMA_VALIDATION_ERROR,
        )
    except Exception as exc:
        return AssertionResult(
            name="pydantic_output",
            passed=False,
            detail=f"could not validate output schema: {exc}",
            failure_mode=FailureMode.SCHEMA_VALIDATION_ERROR,
        )
    return AssertionResult(
        name="pydantic_output",
        passed=True,
        detail="final structured output matches the schema",
    )


def assert_tool_arguments(
    trajectory: Trajectory,
    expected_calls: list[ExpectedCall],
) -> AssertionResult:
    """Match expected calls and accepted argument values in order.

    Each accepted value list comes from BFCL ground truth. An empty string or ``None``
    in the list means the argument is optional and may be omitted.
    """

    cursor = 0
    problems: list[str] = []
    for expected in expected_calls:
        found = None
        for index in range(cursor, len(trajectory.tool_calls)):
            if trajectory.tool_calls[index].name == expected.name:
                found = (index, trajectory.tool_calls[index])
                break
        if found is None:
            problems.append(f"missing call to {expected.name}")
            continue
        index, call = found
        cursor = index + 1
        actual = call.arguments or {}
        for key, accepted in expected.arguments.items():
            optional = "" in accepted or None in accepted
            if key not in actual:
                if not optional:
                    problems.append(f"{expected.name}: missing argument {key}")
                continue
            value = actual[key]
            if value in accepted:
                continue
            if "" in accepted and value in ("", None):
                continue
            problems.append(
                f"{expected.name}.{key}={value!r} not in accepted values {accepted!r}"
            )
    if problems:
        return AssertionResult(
            name="tool_arguments",
            passed=False,
            detail="; ".join(problems),
            failure_mode=FailureMode.WRONG_TOOL_SELECTED,
        )
    return AssertionResult(
        name="tool_arguments",
        passed=True,
        detail=f"{len(expected_calls)} expected call(s) matched",
    )


def _coerce_sandbox(
    state_or_sandbox: Sandbox | SandboxState,
    sandbox: Sandbox | None,
) -> tuple[SandboxState, Sandbox | None]:
    if isinstance(state_or_sandbox, Sandbox):
        return state_or_sandbox.snapshot(), state_or_sandbox
    return state_or_sandbox, sandbox


def assert_state_matches(
    state_or_sandbox: Sandbox | SandboxState,
    expected: StateExpectation,
    sandbox: Sandbox | None = None,
) -> AssertionResult:
    state, live_sandbox = _coerce_sandbox(state_or_sandbox, sandbox)
    problems: list[str] = []

    for raw_path, content in expected.files.items():
        path = normalize_path(raw_path)
        actual = state.files.get(path)
        if actual is None:
            problems.append(f"missing file {path}")
        elif actual != content:
            problems.append(f"{path} content mismatch")
    for raw_path, fragment in expected.files_contain.items():
        path = normalize_path(raw_path)
        actual = state.files.get(path)
        if actual is None:
            problems.append(f"missing file {path}")
        elif fragment not in actual:
            problems.append(f"{path} does not contain {fragment!r}")
    for raw_path, fragments in expected.files_contain_all.items():
        path = normalize_path(raw_path)
        actual = state.files.get(path)
        if actual is None:
            problems.append(f"missing file {path}")
            continue
        folded = actual.casefold()
        for fragment in fragments:
            if fragment.casefold() not in folded:
                problems.append(f"{path} does not contain {fragment!r}")
    for raw_path, max_lines in expected.files_max_lines.items():
        path = normalize_path(raw_path)
        actual = state.files.get(path)
        if actual is None:
            problems.append(f"missing file {path}")
        elif len(actual.splitlines()) > max_lines:
            problems.append(
                f"{path} has {len(actual.splitlines())} lines; "
                f"maximum is {max_lines}"
            )
    for raw_path in expected.files_absent:
        path = normalize_path(raw_path)
        if path in state.files:
            problems.append(f"file should be absent: {path}")

    for query in expected.sqlite:
        if live_sandbox is None:
            problems.append("sqlite expectations require a live sandbox")
            continue
        try:
            result = live_sandbox.sqlite_query(query.db, query.sql)
        except Exception as exc:
            problems.append(f"sqlite expectation failed to run: {exc}")
            continue
        rows = result.get("rows", [])
        if query.rows is not None and rows != query.rows:
            problems.append(
                f"sqlite rows mismatch for {query.db}: expected {query.rows}, got {rows}"
            )
        if query.min_rows is not None and len(rows) < query.min_rows:
            problems.append(
                f"sqlite expected at least {query.min_rows} row(s), got {len(rows)}"
            )

    if expected.http is not None:
        calls = state.http
        if len(calls) < expected.http.min_calls:
            problems.append(
                f"expected at least {expected.http.min_calls} HTTP call(s), got {len(calls)}"
            )
        if expected.http.max_calls is not None and len(calls) > expected.http.max_calls:
            problems.append(
                f"expected at most {expected.http.max_calls} HTTP call(s), got {len(calls)}"
            )
        seen_paths = {str(call.get("path")) for call in calls}
        for path in expected.http.paths:
            if path not in seen_paths:
                problems.append(f"HTTP path not called: {path}")

    if problems:
        return AssertionResult(
            name="state_matches",
            passed=False,
            detail="; ".join(problems),
            failure_mode=FailureMode.SANDBOX_STATE_MISMATCH,
        )
    return AssertionResult(
        name="state_matches",
        passed=True,
        detail="sandbox files, SQLite, and HTTP expectations matched",
    )


# ---------------------------------------------------------------------------
# Evaluation and classification
# ---------------------------------------------------------------------------


def evaluate(
    scenario: Scenario,
    trajectory: Trajectory,
    sandbox: Sandbox | SandboxState | None = None,
) -> EvaluationResult:
    assertions: list[AssertionResult] = []

    execution_ok = not trajectory.timed_out and trajectory.stop_reason != "error"
    assertions.append(
        AssertionResult(
            name="execution_completed",
            passed=execution_ok,
            detail=trajectory.error or trajectory.stop_reason,
            failure_mode=None if execution_ok else FailureMode.PREMATURE_STOP,
        )
    )

    expectations = scenario.expect
    assertions.append(assert_no_loop(trajectory, expectations.no_loop))

    if expectations.max_tool_calls is not None:
        assertions.append(
            assert_max_tool_calls(trajectory, expectations.max_tool_calls)
        )
    for name in expectations.tools_called:
        assertions.append(assert_tool_called(trajectory, name))
    if expectations.call_order:
        assertions.append(assert_call_order(trajectory, expectations.call_order))
    if expectations.expected_calls:
        assertions.append(assert_tool_arguments(trajectory, expectations.expected_calls))
    if expectations.output_schema is not None:
        assertions.append(assert_pydantic_output(trajectory, expectations.output_schema))
    if expectations.state is not None:
        if sandbox is None:
            assertions.append(
                AssertionResult(
                    name="state_matches",
                    passed=False,
                    detail="state expectations require a sandbox or snapshot",
                    failure_mode=FailureMode.SANDBOX_STATE_MISMATCH,
                )
            )
        else:
            assertions.append(assert_state_matches(sandbox, expectations.state))

    failed = [result for result in assertions if not result.passed]
    if not failed and not trajectory.timed_out:
        return EvaluationResult(passed=True, assertions=assertions)

    mode, detail = classify_failure(scenario, trajectory, assertions)
    return EvaluationResult(
        passed=False,
        failure_mode=mode,
        failure_detail=detail,
        assertions=assertions,
    )


def classify_failure(
    scenario: Scenario,
    trajectory: Trajectory,
    assertions: list[AssertionResult],
) -> tuple[FailureMode, str]:
    """Map a failed trajectory to exactly one failure mode."""

    by_name = {result.name: result for result in assertions}

    if trajectory.timed_out or trajectory.stop_reason == "timeout":
        return (
            FailureMode.TIMEOUT,
            trajectory.error or "scenario exceeded its wall-clock deadline",
        )

    schema_error = by_name.get("pydantic_output")
    if any(call.parse_error or call.schema_error for call in trajectory.tool_calls) or (
        schema_error is not None and not schema_error.passed
    ):
        parts = []
        for call in trajectory.tool_calls:
            if call.parse_error:
                parts.append(f"{call.name}: {call.parse_error}")
            if call.schema_error:
                parts.append(f"{call.name}: schema validation failed")
        if schema_error is not None and not schema_error.passed:
            parts.append(schema_error.detail)
        return (
            FailureMode.SCHEMA_VALIDATION_ERROR,
            "; ".join(parts) or "tool argument validation failed",
        )

    loop_result = by_name.get("no_loop")
    if loop_result is not None and not loop_result.passed:
        return FailureMode.INFINITE_LOOP, loop_result.detail

    expected_tools = scenario.expect.tools_called or scenario.expect.call_order
    if expected_tools and not trajectory.tool_calls:
        return (
            FailureMode.PREMATURE_STOP,
            "agent produced no tool calls; required: " + ", ".join(expected_tools),
        )
    if trajectory.stop_reason == "step_limit":
        return (
            FailureMode.PREMATURE_STOP,
            trajectory.error or "step limit reached before completion",
        )

    for name in ("tool_called", "call_order", "tool_arguments", "max_tool_calls"):
        result = by_name.get(name)
        if result is not None and not result.passed:
            return FailureMode.WRONG_TOOL_SELECTED, result.detail

    state_result = by_name.get("state_matches")
    if state_result is not None and not state_result.passed:
        return FailureMode.SANDBOX_STATE_MISMATCH, state_result.detail

    if trajectory.stop_reason == "error":
        return (
            FailureMode.PREMATURE_STOP,
            trajectory.error or "execution failed before completion",
        )
    if expected_tools and trajectory.final_content is None:
        return FailureMode.PREMATURE_STOP, "agent stopped without a final response"

    first_failure = next(
        (result for result in assertions if not result.passed),
        None,
    )
    return (
        FailureMode.WRONG_TOOL_SELECTED,
        first_failure.detail if first_failure else "trajectory failed its assertions",
    )


__all__ = [
    "FAILURE_MODE_DESCRIPTIONS",
    "FAILURE_MODE_ORDER",
    "AssertionResult",
    "EvaluationResult",
    "FailureMode",
    "assert_call_order",
    "assert_max_tool_calls",
    "assert_no_loop",
    "assert_pydantic_output",
    "assert_state_matches",
    "assert_tool_arguments",
    "assert_tool_called",
    "classify_failure",
    "evaluate",
]
