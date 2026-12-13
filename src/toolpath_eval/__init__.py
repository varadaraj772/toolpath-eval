"""Toolpath Eval: deterministic trajectory regression testing for tool-calling agents.

The public API is intentionally small. Most users drive the framework through the
``toolpath-eval`` CLI, while library users combine the sandbox, runner, and assertion
helpers directly.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .assertions import (
    AssertionResult,
    EvaluationResult,
    FailureMode,
    assert_call_order,
    assert_max_tool_calls,
    assert_no_loop,
    assert_pydantic_output,
    assert_state_matches,
    assert_tool_called,
    evaluate,
)
from .fingerprint import (
    SCHEMA_VERSION,
    compute_offline_plan_hash,
    compute_suite_hash,
)
from .loaders import Scenario, Suite, load_packaged_suite, load_suite
from .memory import (
    MemoryGuard,
    MemoryGuardConfig,
    MemoryGuardError,
    MemoryGuardReason,
)
from .runner import (
    RunAbortedWarning,
    RunInternalErrorWarning,
    SuiteRunStatus,
    Trajectory,
    TrajectoryRunner,
    run_suite_with_status,
)
from .sandbox import Sandbox, SandboxConfig, SandboxState, ToolSpec
from .sanitize import (
    reset_extra_secret_patterns,
    sanitize_base_url,
    sanitize_nested,
    sanitize_suite_reference,
    sanitize_text,
    set_extra_secret_patterns,
)

__all__ = [
    "AssertionResult",
    "EvaluationResult",
    "FailureMode",
    "MemoryGuard",
    "MemoryGuardConfig",
    "MemoryGuardError",
    "MemoryGuardReason",
    "RunAbortedWarning",
    "RunInternalErrorWarning",
    "Sandbox",
    "SandboxConfig",
    "SandboxState",
    "Scenario",
    "SCHEMA_VERSION",
    "Suite",
    "SuiteRunStatus",
    "ToolSpec",
    "Trajectory",
    "TrajectoryRunner",
    "__version__",
    "assert_call_order",
    "assert_max_tool_calls",
    "assert_no_loop",
    "assert_pydantic_output",
    "assert_state_matches",
    "assert_tool_called",
    "compute_offline_plan_hash",
    "compute_suite_hash",
    "evaluate",
    "load_packaged_suite",
    "load_suite",
    "run_suite_with_status",
    "reset_extra_secret_patterns",
    "sanitize_base_url",
    "sanitize_nested",
    "sanitize_suite_reference",
    "sanitize_text",
    "set_extra_secret_patterns",
]
