from __future__ import annotations

from toolpath_eval.loaders import Scenario
from toolpath_eval.runner import LLMResponse, RawToolCall, TrajectoryRunner, Usage
from toolpath_eval.sandbox import Sandbox, SandboxConfig, ToolSpec


class ParallelBackend:
    profile = "offline"
    base_url = "offline"

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages, tools, *, model, timeout):
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(
                content=None,
                tool_calls=[
                    RawToolCall(
                        id="call_read",
                        name="read_file",
                        arguments='{"path": "a.txt"}',
                    ),
                    RawToolCall(
                        id="call_list",
                        name="list_files",
                        arguments='{"path": "."}',
                    ),
                ],
                usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
                latency_ms=1.0,
            )
        return LLMResponse(
            content="Both tools completed.",
            usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            latency_ms=1.0,
        )


def test_parallel_tool_calls_are_recorded_in_response_order():
    scenario = Scenario(
        id="parallel",
        user_turns=["Read a.txt and list the workspace."],
        tools=[
            ToolSpec(name="read_file", parameters={"type": "object"}),
            ToolSpec(name="list_files", parameters={"type": "object"}),
        ],
        max_steps=2,
    )
    backend = ParallelBackend()
    with Sandbox(
        SandboxConfig(files={"a.txt": "alpha"})
    ) as sandbox:
        trajectory = TrajectoryRunner(backend, "mock").run(
            scenario, sandbox, "parallel-run"
        )
    assert [call.name for call in trajectory.tool_calls] == [
        "read_file",
        "list_files",
    ]
    assert [call.id for call in trajectory.tool_calls] == ["call_read", "call_list"]
    assert trajectory.final_content == "Both tools completed."
    assert not trajectory.tool_calls[0].is_error
