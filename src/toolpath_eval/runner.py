"""Multi-turn tool-calling execution against OpenAI-compatible endpoints.

``TrajectoryRunner`` is deliberately backend-agnostic. The production backend talks to
any OpenAI-compatible ``/v1`` endpoint (Ollama, MLX, llama.cpp, vLLM). The scripted
backend used by tests and ``--offline`` implements the same protocol without a network.

Every step is recorded: raw and parsed arguments, schema validation errors, tool
results, per-call latency, retry counts, token usage, and the final sandbox hash.
"""

from __future__ import annotations

import json
import math
import os
import time
import warnings
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, Protocol

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)
from openai.types.chat import ChatCompletionMessageFunctionToolCall
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .loaders import Scenario
from .memory import (
    MemoryGuard,
    MemoryGuardConfig,
    MemoryGuardError,
    MemoryGuardStats,
    preflight,
)
from .sandbox import Sandbox, SandboxDiff, ToolSpec
from .sanitize import sanitize_base_url, sanitize_nested, sanitize_text

JSONDict = dict[str, Any]


class RunnerError(RuntimeError):
    """Raised when a trajectory cannot be executed."""


class LLMTimeoutError(RunnerError):
    """Raised when an individual model request times out."""


class ScenarioTimeoutError(RunnerError):
    """Raised when the scenario's wall-clock deadline is exhausted."""


class RunAbortedWarning(RuntimeWarning):
    """Warns that a compatibility run_suite call returned partial results."""


class RunInternalErrorWarning(RuntimeWarning):
    """Warns that a run_suite call stopped on an internal harness error."""


# ---------------------------------------------------------------------------
# Backend protocol and records
# ---------------------------------------------------------------------------


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def merged(self, other: Usage) -> Usage:
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


class RawToolCall(BaseModel):
    id: str
    name: str
    arguments: str


class LLMResponse(BaseModel):
    content: str | None = None
    tool_calls: list[RawToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = 0.0
    finish_reason: str | None = None
    usage_estimated: bool = False


class ChatBackend(Protocol):
    def complete(
        self,
        messages: list[JSONDict],
        tools: list[ToolSpec],
        *,
        model: str,
        timeout: float | None,
    ) -> LLMResponse: ...


# ---------------------------------------------------------------------------
# OpenAI-compatible backend
# ---------------------------------------------------------------------------


def estimate_tokens(text: str | None) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def estimate_message_tokens(messages: list[JSONDict]) -> int:
    total = 0
    for message in messages:
        total += 4
        content = message.get("content")
        if isinstance(content, str):
            total += estimate_tokens(content)
        tool_calls = message.get("tool_calls")
        if tool_calls:
            total += estimate_tokens(json.dumps(tool_calls, default=str))
    return total


class OpenAIBackend:
    """Backend for Ollama, MLX, llama.cpp, vLLM, or any OpenAI-compatible server."""

    profile = "live"

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        default_headers: dict[str, str] | None = None,
    ) -> None:
        self.base_url = base_url
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key or os.environ.get("OPENAI_API_KEY") or "local",
            max_retries=0,
            default_headers=default_headers,
        )

    def complete(
        self,
        messages: list[JSONDict],
        tools: list[ToolSpec],
        *,
        model: str,
        timeout: float | None,
    ) -> LLMResponse:
        kwargs: JSONDict = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
        }
        if timeout is not None:
            kwargs["timeout"] = timeout
        if tools:
            kwargs["tools"] = [tool.as_openai_tool() for tool in tools]
            kwargs["tool_choice"] = "auto"

        started = time.perf_counter()
        response = self.client.chat.completions.create(**kwargs)
        latency_ms = (time.perf_counter() - started) * 1000.0

        choice = response.choices[0]
        message = choice.message
        content = _coerce_content(message.content)
        calls: list[RawToolCall] = []
        for index, call in enumerate(message.tool_calls or []):
            if not isinstance(call, ChatCompletionMessageFunctionToolCall):
                continue
            arguments = call.function.arguments
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments, sort_keys=True)
            calls.append(
                RawToolCall(
                    id=call.id or f"call_{index}",
                    name=call.function.name,
                    arguments=arguments,
                )
            )

        usage = response.usage
        estimated = False
        if usage is None:
            prompt = estimate_message_tokens(messages)
            completion = estimate_tokens(content or "") + sum(
                estimate_tokens(call.arguments) for call in calls
            )
            usage_model = Usage(
                prompt_tokens=prompt,
                completion_tokens=completion,
                total_tokens=prompt + completion,
            )
            estimated = True
        else:
            prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
            completion = int(getattr(usage, "completion_tokens", 0) or 0)
            total = int(getattr(usage, "total_tokens", 0) or 0) or (prompt + completion)
            usage_model = Usage(
                prompt_tokens=prompt,
                completion_tokens=completion,
                total_tokens=total,
            )

        return LLMResponse(
            content=content,
            tool_calls=calls,
            usage=usage_model,
            latency_ms=latency_ms,
            finish_reason=choice.finish_reason,
            usage_estimated=estimated,
        )

    def close(self) -> None:
        """Release the underlying HTTP connection pool."""

        self.client.close()


def _coerce_content(value: Any) -> str | None:
    """Normalize string or content-part lists returned by local servers."""

    if value is None or isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        if parts:
            return "\n".join(parts)
    return json.dumps(value, sort_keys=True, default=str)


# ---------------------------------------------------------------------------
# Trajectory records
# ---------------------------------------------------------------------------


class ToolCallRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn: int
    step: int
    id: str | None = None
    name: str
    raw_arguments: str
    arguments: JSONDict | None = None
    parse_error: str | None = None
    schema_error: str | None = None
    result: str = ""
    is_error: bool = False
    latency_ms: float = 0.0

    @property
    def signature(self) -> str:
        payload = self.arguments if self.arguments is not None else self.raw_arguments
        return f"{self.name}:{json.dumps(payload, sort_keys=True, default=str)}"


class TurnRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int
    user: str
    assistant_content: str | None = None
    tool_calls: int = 0
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = 0.0


class Trajectory(BaseModel):
    """Complete record of one scenario execution."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    task_name: str = ""
    run_id: str
    model: str
    base_url: str = "offline"
    profile: str = "live"
    started_at: str
    duration_ms: float = 0.0
    turns: list[TurnRecord] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    messages: list[JSONDict] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    usage_estimated: bool = False
    retry_count: int = 0
    retry_details: list[str] = Field(default_factory=list)
    llm_latency_ms: float = 0.0
    tokens_per_sec: float = 0.0
    final_content: str | None = None
    initial_state_hash: str = ""
    final_state_hash: str = ""
    expected_state_hash: str | None = None
    sandbox_diff: SandboxDiff = Field(default_factory=SandboxDiff)
    stop_reason: str = "completed"
    timed_out: bool = False
    error: str | None = None
    passed: bool = False
    failure_mode: str | None = None
    failure_detail: str | None = None
    assertions: list[JSONDict] = Field(default_factory=list)

    @field_validator("base_url", mode="before")
    @classmethod
    def _sanitize_base_url(cls, value: Any) -> str:
        return sanitize_base_url(value)

    @model_validator(mode="after")
    def _sanitize_payload(self) -> Trajectory:
        self.task_name = sanitize_text(self.task_name) or ""
        self.messages = sanitize_nested(self.messages)
        for call in self.tool_calls:
            call.raw_arguments = sanitize_text(call.raw_arguments) or "{}"
            call.arguments = sanitize_nested(call.arguments)
            call.result = sanitize_text(call.result) or ""
            call.parse_error = sanitize_text(call.parse_error)
            call.schema_error = sanitize_text(call.schema_error)
        for turn in self.turns:
            turn.user = sanitize_text(turn.user) or ""
            turn.assistant_content = sanitize_text(turn.assistant_content)
        self.final_content = sanitize_text(self.final_content)
        self.failure_detail = sanitize_text(self.failure_detail)
        self.error = sanitize_text(self.error)
        self.retry_details = sanitize_nested(self.retry_details)
        self.assertions = sanitize_nested(self.assertions)
        self.sandbox_diff.files_added = sanitize_nested(
            self.sandbox_diff.files_added
        )
        self.sandbox_diff.files_changed = sanitize_nested(
            self.sandbox_diff.files_changed
        )
        self.sandbox_diff.files_removed = sanitize_nested(
            self.sandbox_diff.files_removed
        )
        self.sandbox_diff.sqlite_changed = sanitize_nested(
            self.sandbox_diff.sqlite_changed
        )
        return self

    @property
    def tool_sequence(self) -> list[str]:
        return [call.name for call in self.tool_calls]

    @property
    def total_tokens(self) -> int:
        return self.usage.total_tokens

    def model_dump(self, *args: Any, **kwargs: Any) -> JSONDict:
        return sanitize_nested(super().model_dump(*args, **kwargs))

    def model_dump_json(self, *, indent: int | None = None, **kwargs: Any) -> str:
        payload = self.model_dump(mode="json", **kwargs)
        return json.dumps(
            payload, indent=indent, ensure_ascii=False, default=str
        )


class SuiteRunStatus(BaseModel):
    """Partial or complete suite outcome, including a memory-guard abort."""

    model_config = ConfigDict(extra="forbid")

    trajectories: list[Trajectory] = Field(default_factory=list)
    aborted: bool = False
    abort_reason: str | None = None
    internal_error: str | None = None
    guard: MemoryGuardStats | None = None

    @property
    def completed(self) -> int:
        return len(self.trajectories)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class TrajectoryRunner:
    def __init__(
        self,
        backend: ChatBackend,
        model: str,
        *,
        max_retries: int = 2,
        retry_backoff_s: float = 0.2,
        max_request_timeout_s: float | None = None,
        memory_guard: MemoryGuard | None = None,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.backend = backend
        self.model = model
        self.max_retries = max_retries
        self.retry_backoff_s = retry_backoff_s
        self.max_request_timeout_s = max_request_timeout_s
        self.memory_guard = memory_guard
        self._clock = clock
        self._sleep = sleep
        self._last_retry_count = 0
        self._last_retry_details: list[str] = []

    def _guard(self) -> None:
        if self.memory_guard is not None:
            self.memory_guard.check()

    # -- public API --------------------------------------------------------

    def run(self, scenario: Scenario, sandbox: Sandbox, run_id: str) -> Trajectory:
        started_wall = datetime.now(timezone.utc)
        started = self._clock()
        scenario_timeout = scenario.timeout_s
        deadline = (
            None
            if scenario_timeout is None
            else started + scenario_timeout
        )
        messages: list[JSONDict] = [{"role": "system", "content": scenario.system}]
        tool_records: list[ToolCallRecord] = []
        turn_records: list[TurnRecord] = []
        usage = Usage()
        retry_count = 0
        retry_details: list[str] = []
        llm_latency_ms = 0.0
        usage_estimated = False
        final_content: str | None = None
        stop_reason = "completed"
        timed_out = False
        error: str | None = None

        for turn_index, user_message in enumerate(scenario.user_turns):
            messages.append({"role": "user", "content": user_message})
            turn_started = self._clock()
            turn_usage = Usage()
            turn_call_count = 0
            assistant_content: str | None = None

            for step in range(scenario.max_steps):
                remaining = self._remaining(deadline)
                if remaining is not None and remaining <= 0:
                    timed_out = True
                    stop_reason = "timeout"
                    error = self._deadline_message(scenario_timeout)
                    break
                request_timeout = remaining
                if self.max_request_timeout_s is not None and (
                    request_timeout is None
                    or self.max_request_timeout_s < request_timeout
                ):
                    request_timeout = self.max_request_timeout_s
                try:
                    response, attempts = self._complete(
                        messages,
                        scenario.tools,
                        request_timeout,
                        deadline=deadline,
                        scenario_timeout_s=scenario_timeout,
                    )
                except MemoryGuardError:
                    raise
                except ScenarioTimeoutError as exc:
                    retry_count += self._last_retry_count
                    retry_details.extend(self._last_retry_details)
                    timed_out = True
                    stop_reason = "timeout"
                    error = str(exc)
                    break
                except LLMTimeoutError as exc:
                    retry_count += self._last_retry_count
                    retry_details.extend(self._last_retry_details)
                    timed_out = True
                    stop_reason = "timeout"
                    error = str(exc)
                    break
                except Exception as exc:
                    retry_count += self._last_retry_count
                    retry_details.extend(self._last_retry_details)
                    stop_reason = "error"
                    error = f"{type(exc).__name__}: {exc}"
                    break

                retry_count += attempts
                retry_details.extend(self._last_retry_details)
                usage = usage.merged(response.usage)
                turn_usage = turn_usage.merged(response.usage)
                usage_estimated = usage_estimated or response.usage_estimated
                llm_latency_ms += response.latency_ms

                assistant_message: JSONDict = {
                    "role": "assistant",
                    "content": response.content,
                }
                if response.tool_calls:
                    assistant_message["tool_calls"] = [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": call.arguments,
                            },
                        }
                        for call in response.tool_calls
                    ]
                messages.append(assistant_message)

                if not response.tool_calls:
                    assistant_content = response.content
                    final_content = response.content
                    break

                for call in response.tool_calls:
                    record = sandbox.invoke(call.name, call.arguments)
                    tool_records.append(
                        ToolCallRecord(
                            turn=turn_index,
                            step=step,
                            id=call.id,
                            name=call.name,
                            raw_arguments=record["raw_arguments"],
                            arguments=record["arguments"],
                            parse_error=record["parse_error"],
                            schema_error=record["schema_error"],
                            result=record["result"],
                            is_error=record["is_error"],
                            latency_ms=record.get("latency_ms", 0.0),
                        )
                    )
                    turn_call_count += 1
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "name": call.name,
                            "content": record["result"],
                        }
                    )
            else:
                stop_reason = "step_limit"
                error = f"step limit ({scenario.max_steps}) reached"

            turn_records.append(
                TurnRecord(
                    index=turn_index,
                    user=user_message,
                    assistant_content=assistant_content,
                    tool_calls=turn_call_count,
                    usage=turn_usage,
                    latency_ms=(self._clock() - turn_started) * 1000.0,
                )
            )
            if timed_out or stop_reason in {"error", "timeout", "step_limit"}:
                break

        final_state = sandbox.snapshot()
        duration_ms = (self._clock() - started) * 1000.0
        tokens_per_sec = (
            usage.completion_tokens / (llm_latency_ms / 1000.0) if llm_latency_ms > 0 else 0.0
        )
        return Trajectory(
            task_id=scenario.id,
            task_name=scenario.name,
            run_id=run_id,
            model=self.model,
            base_url=sanitize_base_url(getattr(self.backend, "base_url", "offline")),
            profile=getattr(self.backend, "profile", "live"),
            started_at=started_wall.isoformat(),
            duration_ms=duration_ms,
            turns=turn_records,
            tool_calls=tool_records,
            messages=messages,
            usage=usage,
            usage_estimated=usage_estimated,
            retry_count=retry_count,
            retry_details=retry_details,
            llm_latency_ms=llm_latency_ms,
            tokens_per_sec=tokens_per_sec,
            final_content=final_content,
            initial_state_hash=sandbox.initial_state.sha256(),
            final_state_hash=final_state.sha256(),
            sandbox_diff=sandbox.diff(),
            stop_reason=stop_reason,
            timed_out=timed_out,
            error=error,
        )

    # -- internals ---------------------------------------------------------

    def _remaining(self, deadline: float | None) -> float | None:
        if deadline is None:
            return None
        return deadline - self._clock()

    @staticmethod
    def _deadline_message(scenario_timeout_s: float | None) -> str:
        if scenario_timeout_s is None:
            return "scenario deadline exhausted"
        return f"scenario exceeded {scenario_timeout_s:.1f}s deadline"

    @staticmethod
    def _timeout_suffix(timeout: float | None) -> str:
        return f" after {timeout:.2f}s" if timeout is not None else ""

    def _complete(
        self,
        messages: list[JSONDict],
        tools: list[ToolSpec],
        request_timeout: float | None,
        *,
        deadline: float | None,
        scenario_timeout_s: float | None,
    ) -> tuple[LLMResponse, int]:
        attempt = 0
        self._last_retry_count = 0
        self._last_retry_details = []
        while True:
            self._guard()
            remaining = self._remaining(deadline)
            if remaining is not None and remaining <= 0:
                raise ScenarioTimeoutError(
                    self._deadline_message(scenario_timeout_s)
                )
            effective_timeout = request_timeout
            if remaining is not None and (
                effective_timeout is None or remaining < effective_timeout
            ):
                effective_timeout = remaining
            try:
                response = self.backend.complete(
                    messages, tools, model=self.model, timeout=effective_timeout
                )
            except MemoryGuardError:
                raise
            except Exception as exc:
                self._last_retry_details.append(
                    f"attempt {attempt + 1}: {type(exc).__name__}: {exc}"
                )
                if attempt >= self.max_retries or not _is_retryable(exc):
                    self._last_retry_count = attempt
                    if isinstance(exc, (APITimeoutError, TimeoutError)):
                        remaining_after = self._remaining(deadline)
                        if remaining_after is not None and remaining_after <= 0:
                            raise ScenarioTimeoutError(
                                f"{self._deadline_message(scenario_timeout_s)}; "
                                f"last model call timed out"
                                f"{self._timeout_suffix(effective_timeout)}"
                            ) from exc
                        raise LLMTimeoutError(
                            f"model call timed out"
                            f"{self._timeout_suffix(effective_timeout)}"
                        ) from exc
                    raise

                next_attempt = attempt + 1
                delay = self.retry_backoff_s * (2 ** attempt)
                remaining = self._remaining(deadline)
                if remaining is not None and remaining <= delay:
                    self._last_retry_count = attempt
                    raise ScenarioTimeoutError(
                        f"{self._deadline_message(scenario_timeout_s)} before "
                        f"retry {next_attempt}; {max(remaining, 0.0):.2f}s "
                        f"remaining, {delay:.2f}s backoff required"
                    ) from exc
                attempt = next_attempt
                self._sleep(delay)
                continue
            self._guard()
            self._last_retry_count = attempt
            remaining_after = self._remaining(deadline)
            if remaining_after is not None and remaining_after <= 0:
                raise ScenarioTimeoutError(
                    f"{self._deadline_message(scenario_timeout_s)}; model call "
                    "completed after the deadline"
                )
            return response, attempt


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (APITimeoutError, APIConnectionError, RateLimitError, TimeoutError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code >= 500 or exc.status_code == 429
    return False


# ---------------------------------------------------------------------------
# Suite orchestration
# ---------------------------------------------------------------------------


def run_suite_with_status(
    scenarios: list[Scenario],
    backend: ChatBackend,
    model: str,
    run_id: str,
    *,
    store: Any = None,
    max_retries: int = 2,
    max_request_timeout_s: float | None = None,
    min_free_ram_mb: int | None = None,
    progress: Callable[[Scenario, Trajectory], None] | None = None,
    memory_guard: MemoryGuard | None = None,
    guard_config: MemoryGuardConfig | None = None,
    auto_guard_live: bool = True,
    strict_errors: bool = True,
) -> SuiteRunStatus:
    """Execute scenarios and return trajectories plus a clean abort status.

    A guard is created automatically for live backends (``profile == "live"``) unless
    one is supplied. The guard is checked before every scenario, between scenarios, and
    before and after every model call by ``TrajectoryRunner``. On an abort, completed
    trajectories are already in the store and the store is flushed before returning.

    With ``strict_errors=True`` (the default), unexpected exceptions from the sandbox or
    evaluator stop the suite and are returned as ``internal_error`` instead of being
    recorded as a fake agent failure. Model and endpoint failures are handled inside
    ``TrajectoryRunner`` and still produce normal failed trajectories.

    Evaluation imports are local to avoid a runner/assertions import cycle.
    """

    from .assertions import evaluate

    if min_free_ram_mb is not None:
        preflight(min_free_ram_mb)

    guard = memory_guard
    if (
        guard is None
        and auto_guard_live
        and getattr(backend, "profile", "live") == "live"
    ):
        guard = MemoryGuard(guard_config)

    runner = TrajectoryRunner(
        backend,
        model,
        max_retries=max_retries,
        max_request_timeout_s=max_request_timeout_s,
        memory_guard=guard,
    )
    trajectories: list[Trajectory] = []
    aborted = False
    abort_reason: str | None = None
    internal_error: str | None = None

    for index, scenario in enumerate(scenarios):
        if guard is not None:
            status = guard.evaluate()
            if not status.ok:
                aborted = True
                abort_reason = status.abort_message()
                break
        try:
            with Sandbox(scenario.sandbox, scenario.tools) as sandbox:
                trajectory = runner.run(scenario, sandbox, run_id)
                evaluation = evaluate(scenario, trajectory, sandbox)
                trajectory.passed = evaluation.passed
                trajectory.failure_mode = (
                    evaluation.failure_mode.value if evaluation.failure_mode else None
                )
                trajectory.failure_detail = evaluation.failure_detail
                trajectory.assertions = [
                    result.model_dump(mode="json") for result in evaluation.assertions
                ]
        except MemoryGuardError as exc:
            aborted = True
            abort_reason = str(exc)
            break
        except Exception as exc:  # pragma: no cover - defensive boundary
            message = f"{type(exc).__name__}: {exc}"
            if strict_errors:
                internal_error = message
                break
            trajectory = Trajectory(
                task_id=scenario.id,
                task_name=scenario.name,
                run_id=run_id,
                model=model,
                base_url=sanitize_base_url(getattr(backend, "base_url", "offline")),
                profile=getattr(backend, "profile", "live"),
                started_at=datetime.now(timezone.utc).isoformat(),
                stop_reason="error",
                error=message,
                failure_mode="PREMATURE_STOP",
                failure_detail=f"runner error: {message}",
            )
        if store is not None:
            try:
                store.add(trajectory)
            except Exception as exc:
                internal_error = (
                    f"PersistenceError: {type(exc).__name__}: {exc}"
                )
                break
        trajectories.append(trajectory)
        if progress is not None:
            progress(scenario, trajectory)
        if guard is not None and index + 1 < len(scenarios):
            status = guard.evaluate()
            if not status.ok:
                aborted = True
                abort_reason = status.abort_message()
                break

    if store is not None:
        try:
            store.flush()
        except Exception as exc:
            if internal_error is None:
                internal_error = (
                    f"PersistenceError: {type(exc).__name__}: {exc}"
                )
    return SuiteRunStatus(
        trajectories=trajectories,
        aborted=aborted,
        abort_reason=abort_reason,
        internal_error=internal_error,
        guard=guard.stats() if guard is not None else None,
    )


def run_suite(
    scenarios: list[Scenario],
    backend: ChatBackend,
    model: str,
    run_id: str,
    *,
    store: Any = None,
    max_retries: int = 2,
    max_request_timeout_s: float | None = None,
    min_free_ram_mb: int | None = None,
    progress: Callable[[Scenario, Trajectory], None] | None = None,
    memory_guard: MemoryGuard | None = None,
    guard_config: MemoryGuardConfig | None = None,
    auto_guard_live: bool = True,
    strict_errors: bool = True,
) -> list[Trajectory]:
    """Backward-compatible list-returning wrapper around run_suite_with_status.

    If the run aborts or hits an internal error, a warning is emitted so callers do not
    silently treat a partial list as a complete run. Use ``run_suite_with_status`` when
    the abort status or guard statistics are needed.
    """

    status = run_suite_with_status(
        scenarios,
        backend,
        model,
        run_id,
        store=store,
        max_retries=max_retries,
        max_request_timeout_s=max_request_timeout_s,
        min_free_ram_mb=min_free_ram_mb,
        progress=progress,
        memory_guard=memory_guard,
        guard_config=guard_config,
        auto_guard_live=auto_guard_live,
        strict_errors=strict_errors,
    )
    if status.aborted:
        warnings.warn(
            f"run aborted after {status.completed}/{len(scenarios)} scenarios: "
            f"{status.abort_reason}. Returning partial trajectories.",
            RunAbortedWarning,
            stacklevel=2,
        )
    if status.internal_error:
        warnings.warn(
            f"run stopped on an internal error after {status.completed}/"
            f"{len(scenarios)} scenarios: {status.internal_error}. "
            "Returning partial trajectories.",
            RunInternalErrorWarning,
            stacklevel=2,
        )
    return status.trajectories


__all__ = [
    "ChatBackend",
    "LLMResponse",
    "LLMTimeoutError",
    "OpenAIBackend",
    "RawToolCall",
    "RunnerError",
    "RunAbortedWarning",
    "RunInternalErrorWarning",
    "ScenarioTimeoutError",
    "SuiteRunStatus",
    "ToolCallRecord",
    "Trajectory",
    "TrajectoryRunner",
    "TurnRecord",
    "Usage",
    "estimate_message_tokens",
    "estimate_tokens",
    "run_suite",
    "run_suite_with_status",
]
