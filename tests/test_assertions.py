from __future__ import annotations

import json
from datetime import datetime, timezone

from toolpath_eval.assertions import (
    FailureMode,
    assert_call_order,
    assert_max_tool_calls,
    assert_no_loop,
    assert_pydantic_output,
    assert_state_matches,
    assert_tool_arguments,
    assert_tool_called,
    classify_failure,
    evaluate,
)
from toolpath_eval.loaders import Expectation, ExpectedCall, Scenario, StateExpectation
from toolpath_eval.runner import ToolCallRecord, Trajectory, Usage
from toolpath_eval.sandbox import Sandbox, SandboxConfig


def make_trajectory(
    calls: list[tuple[str, dict]],
    *,
    final: str | None = "done",
    timed_out: bool = False,
    stop_reason: str = "completed",
    schema_errors: dict[int, str] | None = None,
) -> Trajectory:
    records = []
    for index, (name, arguments) in enumerate(calls):
        records.append(
            ToolCallRecord(
                turn=0,
                step=index,
                id=f"call_{index}",
                name=name,
                raw_arguments=json.dumps(arguments, sort_keys=True),
                arguments=arguments,
                schema_error=(schema_errors or {}).get(index),
                result='{"ok": true}',
            )
        )
    return Trajectory(
        task_id="task",
        task_name="Task",
        run_id="run",
        model="test-model",
        started_at=datetime.now(timezone.utc).isoformat(),
        tool_calls=records,
        usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        final_content=final,
        timed_out=timed_out,
        stop_reason=stop_reason,
    )


def make_scenario(expect: Expectation | None = None) -> Scenario:
    return Scenario(
        id="task",
        name="Task",
        user_turns=["do the task"],
        expect=expect or Expectation(),
    )


def test_assert_tool_called():
    trajectory = make_trajectory([("read_file", {"path": "a"}), ("write_file", {"path": "a"})])
    assert assert_tool_called(trajectory, "read_file").passed
    assert assert_tool_called(trajectory, "read_file", min_times=2).passed is False
    assert assert_tool_called(trajectory, "delete_file").failure_mode == (
        FailureMode.WRONG_TOOL_SELECTED
    )
    assert assert_max_tool_calls(trajectory, 2).passed
    assert assert_max_tool_calls(trajectory, 1).passed is False


def test_assert_call_order_is_ordered_subsequence():
    trajectory = make_trajectory(
        [
            ("list_files", {"path": "."}),
            ("read_file", {"path": "a"}),
            ("read_file", {"path": "b"}),
            ("write_file", {"path": "a"}),
        ]
    )
    assert assert_call_order(trajectory, ["read_file", "write_file"]).passed
    assert assert_call_order(trajectory, ["write_file", "read_file"]).passed is False
    assert assert_call_order(trajectory, ["list_files", "read_file", "write_file"]).passed


def test_assert_no_loop_detects_identical_and_cycle_repeats():
    repeated = make_trajectory([("read_file", {"path": "a"})] * 4)
    assert assert_no_loop(repeated, 3).passed is False
    assert assert_no_loop(repeated, 3).failure_mode == FailureMode.INFINITE_LOOP

    cycle = make_trajectory(
        [
            ("read_file", {"path": "a"}),
            ("write_file", {"path": "a", "content": "x"}),
            ("read_file", {"path": "a"}),
            ("write_file", {"path": "a", "content": "x"}),
        ]
    )
    assert assert_no_loop(cycle, 3).passed is False

    pair = make_trajectory([("read_file", {"path": "a"})] * 2)
    assert assert_no_loop(pair, 3).passed


def test_assert_pydantic_output():
    schema = {
        "type": "object",
        "properties": {"count": {"type": "integer"}, "name": {"type": "string"}},
        "required": ["count", "name"],
    }
    valid = make_trajectory([], final='{"count": 2, "name": "Ada"}')
    assert assert_pydantic_output(valid, schema).passed

    fenced = make_trajectory([], final='```json\n{"count": 2, "name": "Ada"}\n```')
    assert assert_pydantic_output(fenced, schema).passed

    missing = make_trajectory([], final='{"count": 2}')
    result = assert_pydantic_output(missing, schema)
    assert result.passed is False
    assert result.failure_mode == FailureMode.SCHEMA_VALIDATION_ERROR

    invalid_json = make_trajectory([], final="not json")
    assert assert_pydantic_output(invalid_json, schema).passed is False


def test_assert_tool_arguments_accepts_optional_values():
    trajectory = make_trajectory(
        [
            ("calculate", {"base": 10, "height": 5}),
            ("calculate", {"base": 3, "height": 4, "unit": "cm"}),
        ]
    )
    expected = [
        ExpectedCall(
            name="calculate",
            arguments={"base": [10], "height": [5], "unit": ["units", ""]},
        ),
        ExpectedCall(name="calculate", arguments={"base": [3], "unit": ["cm"]}),
    ]
    assert assert_tool_arguments(trajectory, expected).passed

    wrong = make_trajectory([("calculate", {"base": 11, "height": 5})])
    result = assert_tool_arguments(wrong, expected)
    assert result.passed is False
    assert result.failure_mode == FailureMode.WRONG_TOOL_SELECTED


def test_assert_state_matches(tmp_path):
    config = SandboxConfig(
        files={"keep.txt": "hello"},
        sqlite={
            "app.db": [
                "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT)",
                "INSERT INTO users (name) VALUES ('Ada')",
            ]
        },
        http_routes=[{"method": "GET", "path": "/health", "body": {"ok": True}}],
    )
    with Sandbox(config, workdir=tmp_path / "state") as sandbox:
        sandbox.write_file("new.txt", "created")
        sandbox.http_request("GET", "/health")
        state = sandbox.snapshot()
        expected = StateExpectation(
            files={"new.txt": "created"},
            files_contain={"keep.txt": "hell"},
            files_contain_all={"keep.txt": ["HEL", "lo"]},
            files_max_lines={"keep.txt": 1},
            files_absent=["missing.txt"],
            sqlite=[
                {
                    "db": "app.db",
                    "sql": "SELECT name FROM users ORDER BY id",
                    "rows": [["Ada"]],
                }
            ],
            http={"min_calls": 1, "max_calls": 1, "paths": ["/health"]},
        )
        assert assert_state_matches(state, expected, sandbox).passed

        missing_fact = StateExpectation(
            files_contain_all={"keep.txt": ["hello", "absent"]}
        )
        result = assert_state_matches(state, missing_fact, sandbox)
        assert result.passed is False
        assert "does not contain 'absent'" in result.detail
        assert result.failure_mode == FailureMode.SANDBOX_STATE_MISMATCH

        missing_file = StateExpectation(
            files_contain_all={"missing.txt": ["anything"]}
        )
        result = assert_state_matches(state, missing_file, sandbox)
        assert result.passed is False
        assert "missing file missing.txt" in result.detail
        assert result.failure_mode == FailureMode.SANDBOX_STATE_MISMATCH

        too_many_lines = StateExpectation(files_max_lines={"keep.txt": 0})
        result = assert_state_matches(state, too_many_lines, sandbox)
        assert result.passed is False
        assert "maximum is 0" in result.detail
        assert result.failure_mode == FailureMode.SANDBOX_STATE_MISMATCH

        broken = StateExpectation(files={"new.txt": "wrong"})
        result = assert_state_matches(state, broken, sandbox)
        assert result.passed is False
        assert result.failure_mode == FailureMode.SANDBOX_STATE_MISMATCH


def test_classifier_covers_every_failure_mode(tmp_path):
    sandbox_config = SandboxConfig(files={"existing.txt": "value"})
    with Sandbox(sandbox_config, workdir=tmp_path / "classify") as sandbox:
        timeout = make_trajectory([], timed_out=True, stop_reason="timeout")
        evaluation = evaluate(make_scenario(), timeout, sandbox)
        assert evaluation.failure_mode == FailureMode.TIMEOUT

        schema = make_trajectory(
            [("read_file", {"path": "existing.txt"})],
            schema_errors={0: "path must be a string"},
        )
        schema_scenario = make_scenario(
            Expectation(
                tools_called=["read_file"],
                state=StateExpectation(files={"existing.txt": "changed"}),
            )
        )
        evaluation = evaluate(schema_scenario, schema, sandbox)
        assert evaluation.failure_mode == FailureMode.SCHEMA_VALIDATION_ERROR

        loop = make_trajectory([("read_file", {"path": "existing.txt"})] * 4)
        loop_scenario = make_scenario(Expectation(tools_called=["read_file"]))
        evaluation = evaluate(loop_scenario, loop, sandbox)
        assert evaluation.failure_mode == FailureMode.INFINITE_LOOP

        premature = make_trajectory([], final="All done.")
        premature_scenario = make_scenario(Expectation(tools_called=["write_file"]))
        evaluation = evaluate(premature_scenario, premature, sandbox)
        assert evaluation.failure_mode == FailureMode.PREMATURE_STOP

        wrong_tool = make_trajectory([("list_files", {"path": "."})])
        wrong_scenario = make_scenario(
            Expectation(tools_called=["write_file"], call_order=["write_file"])
        )
        evaluation = evaluate(wrong_scenario, wrong_tool, sandbox)
        assert evaluation.failure_mode == FailureMode.WRONG_TOOL_SELECTED

        state_mismatch = make_trajectory(
            [("write_file", {"path": "existing.txt", "content": "wrong"})]
        )
        state_scenario = make_scenario(
            Expectation(
                tools_called=["write_file"],
                state=StateExpectation(files={"existing.txt": "expected"}),
            )
        )
        evaluation = evaluate(state_scenario, state_mismatch, sandbox)
        assert evaluation.failure_mode == FailureMode.SANDBOX_STATE_MISMATCH

        output_schema = make_trajectory([], final="{}")
        schema_scenario = make_scenario(
            Expectation(
                output_schema={
                    "type": "object",
                    "properties": {"count": {"type": "integer"}},
                    "required": ["count"],
                }
            )
        )
        evaluation = evaluate(schema_scenario, output_schema, sandbox)
        assert evaluation.failure_mode == FailureMode.SCHEMA_VALIDATION_ERROR


def test_classify_failure_precedence_prefers_timeout():
    trajectory = make_trajectory([], timed_out=True, stop_reason="timeout")
    mode, detail = classify_failure(make_scenario(), trajectory, [])
    assert mode == FailureMode.TIMEOUT
    assert detail
