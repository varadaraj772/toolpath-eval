from __future__ import annotations

import pytest

from toolpath_eval.loaders import Scenario
from toolpath_eval.runner import (
    LLMResponse,
    TrajectoryRunner,
    Usage,
)
from toolpath_eval.sandbox import Sandbox, SandboxConfig


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeBackend:
    profile = "live"
    base_url = "http://fake/v1"

    def __init__(
        self,
        clock: FakeClock,
        outcomes: list[tuple[str, float, Exception | None]],
    ) -> None:
        self.clock = clock
        self.outcomes = list(outcomes)
        self.calls = 0
        self.timeouts: list[float | None] = []

    def complete(self, messages, tools, *, model, timeout):
        self.calls += 1
        self.timeouts.append(timeout)
        kind, seconds, error = self.outcomes.pop(0)
        self.clock.advance(seconds)
        if kind == "error":
            assert error is not None
            raise error
        return LLMResponse(
            content="done",
            usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            latency_ms=seconds * 1000.0,
        )


def _scenario(timeout_s: float | None = 10.0, max_steps: int = 1) -> Scenario:
    scenario = Scenario(
        id="deadline",
        user_turns=["do the task"],
        max_steps=max_steps,
        timeout_s=10.0,
    )
    if timeout_s is None:
        scenario.timeout_s = None  # type: ignore[assignment]
    else:
        scenario.timeout_s = timeout_s
    return scenario


def _run(
    scenario: Scenario,
    backend: FakeBackend,
    clock: FakeClock,
    *,
    max_retries: int = 2,
    retry_backoff_s: float = 0.2,
    max_request_timeout_s: float | None = None,
):
    runner = TrajectoryRunner(
        backend,
        "fake",
        max_retries=max_retries,
        retry_backoff_s=retry_backoff_s,
        max_request_timeout_s=max_request_timeout_s,
        clock=clock,
        sleep=clock.advance,
    )
    with Sandbox(SandboxConfig()) as sandbox:
        return runner.run(scenario, sandbox, "deadline-run")


def test_initial_request_uses_remaining_budget():
    clock = FakeClock()
    backend = FakeBackend(clock, [("ok", 0.1, None)])
    trajectory = _run(_scenario(timeout_s=10.0), backend, clock)

    assert backend.calls == 1
    assert backend.timeouts == [pytest.approx(10.0)]
    assert trajectory.timed_out is False
    assert trajectory.stop_reason == "completed"
    assert trajectory.retry_count == 0
    assert trajectory.retry_details == []
    assert trajectory.duration_ms == pytest.approx(100.0)


def test_no_request_when_initial_budget_is_exhausted():
    clock = FakeClock()
    backend = FakeBackend(clock, [("ok", 0.1, None)])
    trajectory = _run(_scenario(timeout_s=0.0), backend, clock)

    assert backend.calls == 0
    assert trajectory.timed_out is True
    assert trajectory.stop_reason == "timeout"
    assert trajectory.error == "scenario exceeded 0.0s deadline"
    assert trajectory.retry_count == 0


def test_request_timeout_is_capped_to_remaining_budget():
    clock = FakeClock()
    backend = FakeBackend(clock, [("ok", 0.1, None)])
    trajectory = _run(
        _scenario(timeout_s=5.0),
        backend,
        clock,
        max_request_timeout_s=2.0,
    )

    assert backend.timeouts == [pytest.approx(2.0)]
    assert trajectory.timed_out is False


def test_transient_retry_with_sufficient_budget():
    clock = FakeClock()
    backend = FakeBackend(
        clock,
        [
            ("error", 0.1, TimeoutError("first attempt timed out")),
            ("ok", 0.1, None),
        ],
    )
    trajectory = _run(
        _scenario(timeout_s=5.0),
        backend,
        clock,
        max_retries=1,
        retry_backoff_s=0.1,
    )

    assert backend.calls == 2
    assert trajectory.retry_count == 1
    assert trajectory.timed_out is False
    assert trajectory.stop_reason == "completed"
    assert len(trajectory.retry_details) == 1
    assert "attempt 1: TimeoutError: first attempt timed out" in (
        trajectory.retry_details[0]
    )
    assert clock.now == pytest.approx(0.3)


def test_backoff_would_consume_remaining_budget():
    clock = FakeClock()
    backend = FakeBackend(
        clock,
        [("error", 0.95, TimeoutError("nearly out of time"))],
    )
    trajectory = _run(
        _scenario(timeout_s=1.0),
        backend,
        clock,
        max_retries=2,
        retry_backoff_s=0.2,
    )

    assert backend.calls == 1
    assert trajectory.retry_count == 0
    assert trajectory.timed_out is True
    assert trajectory.stop_reason == "timeout"
    assert "before retry 1" in (trajectory.error or "")
    assert "0.05s remaining" in (trajectory.error or "")
    assert "0.20s backoff required" in (trajectory.error or "")
    assert clock.now == pytest.approx(0.95)


def test_retry_exhaustion_with_budget_remaining():
    clock = FakeClock()
    backend = FakeBackend(
        clock,
        [
            ("error", 0.1, TimeoutError("attempt one")),
            ("error", 0.1, TimeoutError("attempt two")),
            ("error", 0.1, TimeoutError("attempt three")),
        ],
    )
    trajectory = _run(
        _scenario(timeout_s=10.0),
        backend,
        clock,
        max_retries=2,
        retry_backoff_s=0.1,
    )

    assert backend.calls == 3
    assert trajectory.retry_count == 2
    assert trajectory.timed_out is True
    assert trajectory.stop_reason == "timeout"
    assert "model call timed out" in (trajectory.error or "")
    assert "scenario exceeded" not in (trajectory.error or "")
    assert len(trajectory.retry_details) == 3


def test_scenario_deadline_reached_during_request():
    clock = FakeClock()
    backend = FakeBackend(
        clock,
        [("error", 1.0, TimeoutError("request consumed the deadline"))],
    )
    trajectory = _run(
        _scenario(timeout_s=1.0),
        backend,
        clock,
        max_retries=2,
        retry_backoff_s=0.2,
    )

    assert backend.calls == 1
    assert trajectory.retry_count == 0
    assert trajectory.timed_out is True
    assert trajectory.stop_reason == "timeout"
    assert "scenario exceeded 1.0s deadline" in (trajectory.error or "")
    assert "0.00s remaining" in (trajectory.error or "")
    assert "-0.00s remaining" not in (trajectory.error or "")
    assert clock.now == pytest.approx(1.0)


def test_individual_request_timeout_with_budget_remaining():
    clock = FakeClock()
    backend = FakeBackend(
        clock,
        [("error", 0.1, TimeoutError("request timed out"))],
    )
    trajectory = _run(
        _scenario(timeout_s=10.0),
        backend,
        clock,
        max_retries=0,
    )

    assert backend.calls == 1
    assert trajectory.retry_count == 0
    assert trajectory.timed_out is True
    assert trajectory.stop_reason == "timeout"
    assert "model call timed out" in (trajectory.error or "")
    assert "scenario exceeded" not in (trajectory.error or "")


def test_successful_response_after_deadline_is_rejected():
    clock = FakeClock()
    backend = FakeBackend(clock, [("ok", 0.6, None)])
    trajectory = _run(_scenario(timeout_s=0.5), backend, clock)

    assert backend.calls == 1
    assert trajectory.timed_out is True
    assert trajectory.stop_reason == "timeout"
    assert "completed after the deadline" in (trajectory.error or "")


def test_non_retryable_error_does_not_retry():
    clock = FakeClock()
    backend = FakeBackend(
        clock,
        [("error", 0.1, RuntimeError("bad request"))],
    )
    trajectory = _run(
        _scenario(timeout_s=10.0),
        backend,
        clock,
        max_retries=2,
    )

    assert backend.calls == 1
    assert trajectory.retry_count == 0
    assert trajectory.timed_out is False
    assert trajectory.stop_reason == "error"
    assert trajectory.error == "RuntimeError: bad request"
    assert len(trajectory.retry_details) == 1


def test_no_scenario_deadline_preserves_unbounded_request_behaviour():
    clock = FakeClock()
    backend = FakeBackend(clock, [("ok", 0.1, None)])
    trajectory = _run(_scenario(timeout_s=None), backend, clock)

    assert backend.calls == 1
    assert backend.timeouts == [None]
    assert trajectory.timed_out is False
    assert trajectory.stop_reason == "completed"
