from __future__ import annotations

import sys
import types
from importlib.resources import files
from pathlib import Path

import pytest

from toolpath_eval.loaders import (
    BFCL_REPO,
    GLAIVE_REPO,
    PACKAGED_SUITE_SOURCE,
    LoaderError,
    load_bfcl,
    load_glaive,
    load_packaged_suite,
    load_suite,
    scenario_from_bfcl,
    scenario_from_glaive,
)


def test_core_suite_loads_fifteen_scenarios(suite):
    assert suite.suite_id == "core-ops"
    assert len(suite.scenarios) == 15
    assert len({scenario.id for scenario in suite.scenarios}) == 15
    by_id = {scenario.id: scenario for scenario in suite.scenarios}
    assert by_id["sqlite-add-column"].tool_names == ["sqlite_query", "sqlite_execute"]
    assert by_id["api-health-triage"].expect.state is not None
    api_state = by_id["api-health-triage"].expect.state
    assert api_state.files == {}
    assert api_state.files_contain_all["incident.md"] == [
        "cache",
        "850",
        "12",
        "errors",
    ]
    assert api_state.files_max_lines["incident.md"] == 1
    assert api_state.http is not None
    assert api_state.http.min_calls == 2
    assert api_state.http.max_calls == 2
    assert api_state.http.paths == ["/health", "/metrics"]
    assert by_id["api-health-triage"].expect.call_order == [
        "http_request",
        "http_request",
        "write_file",
    ]
    assert by_id["inspect-then-fix"].user_turns[1].startswith("Great.")
    assert len(by_id["api-retry-recovery"].mock_turns) == 2
    assert by_id["api-retry-recovery"].sandbox.http_routes[0].responses[0].status == 500
    assert by_id["cfg-disable-debug"].expect.state is not None


def test_packaged_suite_matches_repository_copy():
    repository = Path(__file__).resolve().parents[1] / "scenarios" / "core_ops.yaml"
    packaged = files("toolpath_eval").joinpath("scenarios/core_ops.yaml")
    assert packaged.read_bytes() == repository.read_bytes()

    suite = load_packaged_suite()
    assert suite.suite_id == "core-ops"
    assert len(suite.scenarios) == 15
    assert suite.source == PACKAGED_SUITE_SOURCE


def test_suite_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(
        """
suite_id: bad
scenarios:
  - id: same
    prompt: one
  - id: same
    prompt: two
""",
        encoding="utf-8",
    )
    with pytest.raises(LoaderError, match="duplicate scenario ids"):
        load_suite(path)


def test_suite_rejects_unknown_tool_and_alignment(tmp_path):
    unknown = tmp_path / "unknown.yaml"
    unknown.write_text(
        """
suite_id: bad
scenarios:
  - id: one
    prompt: hello
    tools: [not_a_tool]
""",
        encoding="utf-8",
    )
    with pytest.raises(LoaderError, match="unknown tool"):
        load_suite(unknown)

    misaligned = tmp_path / "misaligned.yaml"
    misaligned.write_text(
        """
suite_id: bad
scenarios:
  - id: one
    prompts: [one, two]
    mock_turns:
      - - content: done
""",
        encoding="utf-8",
    )
    with pytest.raises(LoaderError, match="mock_turns"):
        load_suite(misaligned)


def test_bfcl_scenario_conversion():
    record = {
        "id": "simple_0",
        "question": [
            [
                {
                    "role": "user",
                    "content": "Find the area of a triangle with base 10 and height 5.",
                }
            ]
        ],
        "function": [
            {
                "name": "calculate_triangle_area",
                "description": "Calculate area.",
                "parameters": {
                    "type": "dict",
                    "properties": {
                        "base": {"type": "integer"},
                        "height": {"type": "integer"},
                        "unit": {"type": "string"},
                    },
                    "required": ["base", "height"],
                },
            }
        ],
    }
    answer = {
        "id": "simple_0",
        "ground_truth": [{"calculate_triangle_area": {"base": [10], "height": [5]}}],
    }
    scenario = scenario_from_bfcl(record, answer, split="simple")
    assert scenario.id == "bfcl-simple_0"
    assert scenario.tools[0].name == "calculate_triangle_area"
    assert scenario.tools[0].parameters["type"] == "object"
    assert scenario.user_turns[0].startswith("Find the area")
    assert scenario.expect.expected_calls[0].arguments["base"] == [10]
    assert scenario.mock_turns[0][0].tool == "calculate_triangle_area"
    assert scenario.sandbox.allow_unknown_tools is True


def test_glaive_scenario_conversion():
    system = (
        "SYSTEM: You are a helpful assistant with access to functions - "
        '{"name": "get_news", "description": "Get headlines", '
        '"parameters": {"type": "object", "properties": '
        '{"country": {"type": "string"}}, "required": ["country"]}}'
    )
    chat = (
        "USER: What is the news?\n\n\n"
        'ASSISTANT: <functioncall> {"name": "get_news", "arguments": '
        '\'{"country": "US"}\'} <|endoftext|>\n\n\n'
        'FUNCTION RESPONSE: {"headlines": []}\n\n\n'
        "ASSISTANT: Here are the headlines. <|endoftext|>\n\n\n"
        "USER: And France?\n\n\n"
        'ASSISTANT: <functioncall> {"name": "get_news", "arguments": '
        '\'{"country": "France"}\'} <|endoftext|>\n\n\n'
        'FUNCTION RESPONSE: {"headlines": []}\n\n\n'
        "ASSISTANT: France is quiet. <|endoftext|>"
    )
    scenario = scenario_from_glaive({"system": system, "chat": chat}, index=3)
    assert scenario.id == "glaive-3"
    assert scenario.tool_names == ["get_news"]
    assert scenario.user_turns == ["What is the news?", "And France?"]
    assert [call.name for call in scenario.expect.expected_calls] == [
        "get_news",
        "get_news",
    ]
    assert scenario.expect.expected_calls[1].arguments["country"] == ["France"]
    assert len(scenario.mock_turns) == 2
    assert scenario.mock_turns[0][0].tool == "get_news"
    assert scenario.mock_turns[0][-1].content == "Here are the headlines."


def test_bfcl_loader_streams(monkeypatch):
    record = {
        "id": "simple_0",
        "question": [[{"role": "user", "content": "hello"}]],
        "function": [{"name": "f", "parameters": {"type": "dict", "properties": {}}}],
    }
    answer = {"id": "simple_0", "ground_truth": [{"f": {}}]}
    calls: list[dict] = []

    def fake_load_dataset(repo, **kwargs):
        calls.append({"repo": repo, **kwargs})
        filename = kwargs["data_files"]["train"]
        return iter([answer] if filename.startswith("possible_answer") else [record])

    fake_module = types.SimpleNamespace(load_dataset=fake_load_dataset)
    monkeypatch.setitem(sys.modules, "datasets", fake_module)

    scenarios = load_bfcl(split="simple", limit=1)
    assert len(scenarios) == 1
    assert all(call["repo"] == BFCL_REPO for call in calls)
    assert all(call["streaming"] is True for call in calls)
    assert calls[0]["data_files"] == {"train": "BFCL_v3_simple.json"}
    assert calls[1]["data_files"] == {"train": "possible_answer/BFCL_v3_simple.json"}


def test_bfcl_split_without_answers_skips_answer_file(monkeypatch):
    record = {
        "id": "irrelevance_0",
        "question": [[{"role": "user", "content": "Tell me a joke."}]],
        "function": [{"name": "f", "parameters": {"type": "dict", "properties": {}}}],
    }
    calls: list[dict] = []

    def fake_load_dataset(repo, **kwargs):
        calls.append({"repo": repo, **kwargs})
        return iter([record])

    fake_module = types.SimpleNamespace(load_dataset=fake_load_dataset)
    monkeypatch.setitem(sys.modules, "datasets", fake_module)

    scenarios = load_bfcl(split="irrelevance", limit=1)
    assert len(scenarios) == 1
    assert scenarios[0].expect.expected_calls == []
    assert scenarios[0].expect.max_tool_calls == 0
    assert len(calls) == 1


def test_glaive_loader_streams(monkeypatch):
    record = {
        "system": 'SYSTEM: { "name": "f", "parameters": {"type": "object"} }',
        "chat": "USER: hi\n\n\nASSISTANT: hello <|endoftext|>",
    }
    calls: list[dict] = []

    def fake_load_dataset(repo, **kwargs):
        calls.append({"repo": repo, **kwargs})
        return iter([record])

    fake_module = types.SimpleNamespace(load_dataset=fake_load_dataset)
    monkeypatch.setitem(sys.modules, "datasets", fake_module)

    scenarios = load_glaive(limit=1)
    assert len(scenarios) == 1
    assert scenarios[0].user_turns == ["hi"]
    assert calls[0]["repo"] == GLAIVE_REPO
    assert calls[0]["streaming"] is True
    assert calls[0]["data_files"] == {"train": "glaive-function-calling-v2.json"}


def test_invalid_bfcl_split():
    with pytest.raises(LoaderError, match="unknown BFCL split"):
        load_bfcl(split="not-a-split")
