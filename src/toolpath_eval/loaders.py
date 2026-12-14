"""Scenario loaders for local YAML suites and verified Hugging Face datasets.

Three sources are supported:

* Local YAML files (the zero-download path, used by ``scenarios/core_ops.yaml``).
* BFCL v3 from ``gorilla-llm/Berkeley-Function-Calling-Leaderboard``.
* Glaive Function Calling v2 from ``glaiveai/glaive-function-calling-v2``.

Hugging Face sources are streamed by default. Only one record is materialized at a
time, so evaluating a split does not load it into RAM.
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Iterator
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .sandbox import (
    BUILTIN_TOOL_SPECS,
    SandboxConfig,
    ToolSpec,
)

JSONDict = dict[str, Any]

BFCL_REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
BFCL_SPLITS = (
    "simple",
    "multiple",
    "parallel",
    "parallel_multiple",
    "irrelevance",
    "live_simple",
    "live_multiple",
    "live_parallel",
    "live_parallel_multiple",
    "live_irrelevance",
    "live_relevance",
    "rest",
    "sql",
    "java",
    "javascript",
    "chatable",
    "exec_simple",
    "exec_multiple",
    "exec_parallel",
    "exec_parallel_multiple",
    "multi_turn_base",
    "multi_turn_composite",
    "multi_turn_long_context",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
)
# Only these splits ship a possible_answer file in the verified repository layout.
BFCL_ANSWER_SPLITS = frozenset(
    {
        "simple",
        "multiple",
        "parallel",
        "parallel_multiple",
        "live_simple",
        "live_multiple",
        "live_parallel",
        "live_parallel_multiple",
        "sql",
        "java",
        "javascript",
        "multi_turn_base",
        "multi_turn_composite",
        "multi_turn_long_context",
        "multi_turn_miss_func",
        "multi_turn_miss_param",
    }
)
GLAIVE_REPO = "glaiveai/glaive-function-calling-v2"
GLAIVE_FILE = "glaive-function-calling-v2.json"
PACKAGED_SUITE_SOURCE = "package:toolpath_eval/scenarios/core_ops.yaml"


class LoaderError(RuntimeError):
    """Raised for invalid suites or unreadable dataset sources."""


# ---------------------------------------------------------------------------
# Expectations
# ---------------------------------------------------------------------------


class ExpectedCall(BaseModel):
    """A call with accepted values per argument (used by dataset adapters)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    arguments: dict[str, list[Any]] = Field(default_factory=dict)


class SqlExpectation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    db: str = "app.db"
    sql: str
    rows: list[list[Any]] | None = None
    min_rows: int | None = None


class HttpExpectation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_calls: int = 0
    max_calls: int | None = None
    paths: list[str] = Field(default_factory=list)


class StateExpectation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    files: dict[str, str] = Field(default_factory=dict)
    files_contain: dict[str, str] = Field(default_factory=dict)
    files_contain_all: dict[str, list[str]] = Field(default_factory=dict)
    files_max_lines: dict[str, int] = Field(default_factory=dict)
    files_absent: list[str] = Field(default_factory=list)
    sqlite: list[SqlExpectation] = Field(default_factory=list)
    http: HttpExpectation | None = None


class Expectation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tools_called: list[str] = Field(default_factory=list)
    call_order: list[str] = Field(default_factory=list)
    no_loop: int = 3
    max_tool_calls: int | None = None
    output_schema: JSONDict | None = None
    expected_calls: list[ExpectedCall] = Field(default_factory=list)
    state: StateExpectation | None = None


class MockStep(BaseModel):
    """One scripted assistant response used by the offline mock model."""

    model_config = ConfigDict(extra="forbid")

    tool: str | None = None
    args: JSONDict = Field(default_factory=dict)
    content: str | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> MockStep:
        if (self.tool is None) == (self.content is None):
            raise ValueError("mock step must define exactly one of 'tool' or 'content'")
        return self


# ---------------------------------------------------------------------------
# Scenario and suite
# ---------------------------------------------------------------------------


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str = ""
    description: str = ""
    system: str = "You are a careful tool-using agent. Use tools when needed."
    user_turns: list[str]
    tools: list[ToolSpec] = Field(default_factory=list)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    expect: Expectation = Field(default_factory=Expectation)
    mock_turns: list[list[MockStep]] = Field(default_factory=list)
    max_steps: int = 8
    timeout_s: float = 30.0
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_turns(self) -> Scenario:
        if not self.user_turns:
            raise ValueError(f"scenario {self.id!r} must define at least one user turn")
        if self.mock_turns and len(self.mock_turns) != len(self.user_turns):
            raise ValueError(
                f"scenario {self.id!r}: mock_turns must align 1:1 with user_turns"
            )
        if self.max_steps < 1:
            raise ValueError(f"scenario {self.id!r}: max_steps must be >= 1")
        return self

    @property
    def tool_names(self) -> list[str]:
        return [tool.name for tool in self.tools]


class Suite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    suite_id: str
    name: str = ""
    description: str = ""
    system: str | None = None
    scenarios: list[Scenario]
    source: str | None = None
    metadata: JSONDict = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate(self) -> Suite:
        if not self.scenarios:
            raise ValueError("suite must contain at least one scenario")
        ids = [scenario.id for scenario in self.scenarios]
        duplicates = sorted({item for item in ids if ids.count(item) > 1})
        if duplicates:
            raise ValueError(f"duplicate scenario ids: {duplicates}")
        return self


# ---------------------------------------------------------------------------
# YAML loading
# ---------------------------------------------------------------------------


def _resolve_tools(
    names: list[str] | None,
    inline_specs: list[ToolSpec] | list[JSONDict] | None,
    *,
    suite_default: list[str] | None,
) -> list[ToolSpec]:
    specs: dict[str, ToolSpec] = {}
    for raw in inline_specs or []:
        spec = raw if isinstance(raw, ToolSpec) else ToolSpec.model_validate(raw)
        specs[spec.name] = spec
    selected = names if names is not None else (suite_default or [])
    resolved: list[ToolSpec] = []
    for name in selected:
        if name in specs:
            resolved.append(specs[name])
        elif name in BUILTIN_TOOL_SPECS:
            resolved.append(BUILTIN_TOOL_SPECS[name])
        else:
            raise LoaderError(f"unknown tool reference: {name!r}")
    return resolved


def load_suite(path: str | Path) -> Suite:
    """Load and validate a YAML scenario suite."""

    source = Path(path)
    if not source.exists():
        raise LoaderError(f"suite file not found: {source}")
    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise LoaderError(f"invalid YAML in {source}: {exc}") from exc
    if not isinstance(raw, dict):
        raise LoaderError(f"suite file must contain a mapping: {source}")

    suite_id = raw.get("suite_id") or raw.get("suite") or source.stem
    suite_system = raw.get("system")
    default_tools = raw.get("default_tools")
    if default_tools is not None and not isinstance(default_tools, list):
        raise LoaderError("default_tools must be a list of tool names")

    scenarios: list[Scenario] = []
    for index, item in enumerate(raw.get("scenarios") or []):
        if not isinstance(item, dict):
            raise LoaderError(f"scenario #{index} must be a mapping")
        data = dict(item)
        prompts = data.pop("prompts", None)
        prompt = data.pop("prompt", None)
        if prompts is not None and prompt is not None:
            raise LoaderError(f"scenario #{index}: use either prompt or prompts, not both")
        if prompts is not None:
            data["user_turns"] = prompts
        elif prompt is not None:
            data["user_turns"] = [prompt]
        elif "user_turns" not in data:
            raise LoaderError(f"scenario #{index}: prompt or prompts is required")

        inline_specs = data.pop("tool_specs", None)
        tool_names = data.pop("tools", None)
        data["tools"] = _resolve_tools(
            tool_names, inline_specs, suite_default=default_tools
        )
        if suite_system and not data.get("system"):
            data["system"] = suite_system

        try:
            scenarios.append(Scenario.model_validate(data))
        except Exception as exc:
            raise LoaderError(f"invalid scenario #{index}: {exc}") from exc

    try:
        return Suite.model_validate(
            {
                "suite_id": suite_id,
                "name": raw.get("name", ""),
                "description": raw.get("description", ""),
                "system": suite_system,
                "scenarios": scenarios,
                "source": str(source),
                "metadata": raw.get("metadata") or {},
            }
        )
    except Exception as exc:
        raise LoaderError(f"invalid suite {source}: {exc}") from exc


# ---------------------------------------------------------------------------
# BFCL v3
# ---------------------------------------------------------------------------


def _normalize_json_types(value: Any) -> Any:
    """BFCL uses Python type names; OpenAI tools use JSON Schema names."""

    if isinstance(value, dict):
        mapping = {
            "dict": "object",
            "float": "number",
            "bool": "boolean",
            "str": "string",
            "list": "array",
            "tuple": "array",
        }
        normalized: JSONDict = {}
        for key, item in value.items():
            if key == "type" and isinstance(item, str):
                normalized[key] = mapping.get(item, item)
            else:
                normalized[key] = _normalize_json_types(item)
        return normalized
    if isinstance(value, list):
        return [_normalize_json_types(item) for item in value]
    return value


def _bfcl_tools(record: JSONDict) -> list[ToolSpec]:
    tools: list[ToolSpec] = []
    for function in record.get("function") or []:
        if not isinstance(function, dict):
            continue
        parameters = _normalize_json_types(function.get("parameters") or {})
        if not isinstance(parameters, dict):
            parameters = {"type": "object", "properties": {}}
        tools.append(
            ToolSpec(
                name=str(function.get("name", "unknown")),
                description=str(function.get("description", "")),
                parameters=parameters,
            )
        )
    return tools


def _bfcl_messages(record: JSONDict) -> tuple[str, list[str]]:
    system_parts: list[str] = []
    user_turns: list[str] = []
    question = record.get("question") or []
    if not isinstance(question, list):
        question = [question]
    for turn in question:
        messages = turn if isinstance(turn, list) else [turn]
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            content = str(message.get("content", ""))
            if role == "system" and content:
                system_parts.append(content)
            elif role == "user" and content:
                user_turns.append(content)
    system = "\n".join(system_parts) or "You are a function-calling agent. Call the correct tool."
    return system, user_turns or ["Complete the task with the available tools."]


def _accepted_values(params: JSONDict) -> dict[str, list[Any]]:
    accepted: dict[str, list[Any]] = {}
    for key, value in params.items():
        values = value if isinstance(value, list) else [value]
        accepted[str(key)] = values
    return accepted


def scenario_from_bfcl(
    record: JSONDict,
    answer: JSONDict | None = None,
    *,
    split: str = "simple",
) -> Scenario:
    """Convert one BFCL v3 record (and optional answer record) to a Scenario."""

    system, user_turns = _bfcl_messages(record)
    tools = _bfcl_tools(record)
    expected: list[ExpectedCall] = []
    if answer:
        for group in answer.get("ground_truth") or []:
            if not isinstance(group, dict):
                continue
            for name, params in group.items():
                expected.append(
                    ExpectedCall(
                        name=str(name),
                        arguments=_accepted_values(params if isinstance(params, dict) else {}),
                    )
                )
    mock_turns: list[list[MockStep]] = []
    if expected:
        first_turn: list[MockStep] = []
        for call in expected:
            args = {key: values[0] for key, values in call.arguments.items() if values}
            first_turn.append(MockStep(tool=call.name, args=args))
        first_turn.append(MockStep(content="Done."))
        mock_turns.append(first_turn)
        for _ in user_turns[1:]:
            mock_turns.append([MockStep(content="Done.")])

    record_id = str(record.get("id", "unknown")).replace("/", "-")
    scenario_id = (
        f"bfcl-{record_id}"
        if record_id.startswith(split)
        else f"bfcl-{split}-{record_id}"
    )
    expectations = Expectation(
        tools_called=[call.name for call in expected],
        call_order=[call.name for call in expected],
        expected_calls=expected,
    )
    if "irrelevance" in split:
        expectations.max_tool_calls = 0
    return Scenario(
        id=scenario_id,
        name=f"BFCL v3 {split}: {record_id}",
        description="Berkeley Function Calling Leaderboard v3 task",
        system=system,
        user_turns=user_turns,
        tools=tools,
        sandbox=SandboxConfig(allow_unknown_tools=True),
        expect=expectations,
        mock_turns=mock_turns,
        max_steps=6,
        timeout_s=60.0,
        tags=["bfcl", split],
    )


def load_packaged_suite() -> Suite:
    """Load the bundled core suite from package data.

    This is the fallback used by the installed CLI when no repository checkout is
    available. The returned source is a stable package identifier, not a temp path.
    """

    resource = files("toolpath_eval").joinpath("scenarios/core_ops.yaml")
    try:
        with as_file(resource) as path:
            suite = load_suite(path)
    except (FileNotFoundError, ModuleNotFoundError) as exc:
        raise LoaderError(
            "packaged scenarios/core_ops.yaml is missing from the installation"
        ) from exc
    suite.source = PACKAGED_SUITE_SOURCE
    return suite


def _iter_dataset(
    repo: str,
    data_files: str,
    *,
    split: str = "train",
    streaming: bool = True,
) -> Iterator[JSONDict]:
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise LoaderError("datasets is required for Hugging Face sources") from exc
    try:
        dataset = load_dataset(
            repo,
            data_files={split: data_files},
            split=split,
            streaming=streaming,
        )
    except Exception as exc:
        raise LoaderError(f"failed to load {repo}/{data_files}: {exc}") from exc
    yield from dataset


def load_bfcl(
    *,
    split: str = "simple",
    limit: int | None = None,
    streaming: bool = True,
    with_answers: bool = True,
) -> list[Scenario]:
    """Load BFCL v3 tasks as scenarios.

    BFCL files are JSON Lines. File names use ``BFCL_v3_<split>.json``. Ground truth
    lives under ``possible_answer/``. Both streams are walked in lockstep, so no split
    is loaded into memory.
    """

    if split not in BFCL_SPLITS:
        raise LoaderError(f"unknown BFCL split: {split!r}")
    use_answers = with_answers and split in BFCL_ANSWER_SPLITS
    questions = _iter_dataset(
        BFCL_REPO, f"BFCL_v3_{split}.json", streaming=streaming
    )
    answers: Iterator[JSONDict]
    if use_answers:
        answers = _iter_dataset(
            BFCL_REPO,
            f"possible_answer/BFCL_v3_{split}.json",
            streaming=streaming,
        )
    else:
        answers = iter(())

    scenarios: list[Scenario] = []
    for index, record in enumerate(questions):
        if limit is not None and index >= limit:
            break
        answer = next(answers, None) if use_answers else None
        if (
            answer is not None
            and answer.get("id") is not None
            and record.get("id") is not None
            and answer["id"] != record["id"]
        ):
            answer = None
        scenarios.append(scenario_from_bfcl(record, answer, split=split))
    if not scenarios:
        raise LoaderError(f"BFCL split {split!r} produced no scenarios")
    return scenarios


# ---------------------------------------------------------------------------
# Glaive Function Calling v2
# ---------------------------------------------------------------------------

_JSON_DECODER = json.JSONDecoder()
_CHAT_MARKERS = re.compile(r"(?:^|\n)(USER|ASSISTANT|FUNCTION RESPONSE):\s*")


def _extract_tool_specs(system: str) -> list[ToolSpec]:
    specs: list[ToolSpec] = []
    index = 0
    seen: set[str] = set()
    while True:
        start = system.find("{", index)
        if start < 0:
            break
        try:
            value, end = _JSON_DECODER.raw_decode(system, start)
        except json.JSONDecodeError:
            index = start + 1
            continue
        if isinstance(value, dict) and value.get("name") and "parameters" in value:
            name = str(value["name"])
            if name not in seen:
                seen.add(name)
                specs.append(
                    ToolSpec(
                        name=name,
                        description=str(value.get("description", "")),
                        parameters=_normalize_json_types(value.get("parameters") or {}),
                    )
                )
        index = end
    return specs


def _clean_chat_text(text: str) -> str:
    return text.replace("<|endoftext|>", "").strip()


def _parse_function_calls(text: str) -> list[tuple[str, JSONDict]]:
    """Parse Glaive's pseudo-JSON function call format.

    The dataset writes calls as ``{"name": "x", "arguments": '{"a": 1}'}``. The outer
    object uses double quotes but the arguments value is a single-quoted JSON string,
    which is not valid JSON as a whole. Parse the fields separately.
    """

    calls: list[tuple[str, JSONDict]] = []
    for match in re.finditer(r"<functioncall>\s*", text):
        tail = text[match.end():]
        name_match = re.search(r'"name"\s*:\s*"([^"]+)"', tail)
        if name_match is None:
            continue
        name = name_match.group(1)
        arguments: JSONDict = {}
        args_match = re.search(r'"arguments"\s*:\s*', tail)
        if args_match is not None:
            value_text = tail[args_match.end():].lstrip()
            parsed: Any = None
            try:
                if value_text.startswith("'"):
                    # Try every closing single quote until the inner payload parses.
                    # Values may legitimately contain apostrophes.
                    for end in range(1, len(value_text)):
                        if value_text[end] != "'":
                            continue
                        inner = value_text[1:end]
                        try:
                            parsed = json.loads(inner)
                        except json.JSONDecodeError:
                            try:
                                parsed = ast.literal_eval(inner)
                            except (ValueError, SyntaxError):
                                continue
                        break
                elif value_text.startswith('"'):
                    raw_string, _ = _JSON_DECODER.raw_decode(value_text)
                    parsed = json.loads(raw_string) if isinstance(raw_string, str) else raw_string
                else:
                    parsed, _ = _JSON_DECODER.raw_decode(value_text)
            except (json.JSONDecodeError, ValueError, SyntaxError):
                parsed = None
            if isinstance(parsed, dict):
                arguments = parsed
        calls.append((name, arguments))
    return calls


def _glaive_turns(chat: str) -> list[tuple[str, str]]:
    markers = list(_CHAT_MARKERS.finditer(chat))
    segments: list[tuple[str, str]] = []
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(chat)
        segments.append((marker.group(1), _clean_chat_text(chat[marker.end():end])))
    return segments


def scenario_from_glaive(record: JSONDict, *, index: int = 0) -> Scenario:
    """Convert one Glaive v2 record to a Scenario."""

    system = str(record.get("system", ""))
    chat = str(record.get("chat", ""))
    tools = _extract_tool_specs(system)
    segments = _glaive_turns(chat)

    user_turns: list[str] = []
    expected: list[ExpectedCall] = []
    mock_turns: list[list[MockStep]] = []
    current_plan: list[MockStep] | None = None

    for role, text in segments:
        if role == "USER":
            user_turns.append(text)
            if current_plan is not None:
                mock_turns.append(current_plan)
            current_plan = []
        elif role == "ASSISTANT" and current_plan is not None:
            calls = _parse_function_calls(text)
            for name, arguments in calls:
                current_plan.append(MockStep(tool=name, args=arguments))
                expected.append(
                    ExpectedCall(
                        name=name,
                        arguments={key: [value] for key, value in arguments.items()},
                    )
                )
            remainder = re.sub(r"<functioncall>.*?(?=\n|$)", "", text, flags=re.S)
            remainder = _clean_chat_text(remainder)
            if remainder:
                current_plan.append(MockStep(content=remainder))
        elif role == "FUNCTION RESPONSE" and current_plan is not None:
            # Tool results are produced by the sandbox during replay, so only the
            # assistant messages shape the scripted plan.
            continue

    if current_plan is not None:
        mock_turns.append(current_plan)
    if not user_turns:
        user_turns = ["Use the available functions to answer the request."]
        mock_turns = [[MockStep(content="Done.")]]
    for plan in mock_turns:
        if plan and plan[-1].tool is not None:
            plan.append(MockStep(content="Done."))
    if len(mock_turns) != len(user_turns):
        mock_turns = [[] for _ in user_turns]

    return Scenario(
        id=f"glaive-{index}",
        name=f"Glaive function calling #{index}",
        description="Glaive Function Calling v2 task",
        system=system or "You are a helpful function-calling assistant.",
        user_turns=user_turns,
        tools=tools,
        sandbox=SandboxConfig(allow_unknown_tools=True),
        expect=Expectation(
            tools_called=sorted({call.name for call in expected}),
            call_order=[call.name for call in expected],
            expected_calls=expected,
        ),
        mock_turns=mock_turns,
        max_steps=6,
        timeout_s=60.0,
        tags=["glaive"],
    )


def load_glaive(
    *,
    limit: int | None = None,
    streaming: bool = True,
) -> list[Scenario]:
    """Stream Glaive v2 records and convert each one to a Scenario."""

    scenarios: list[Scenario] = []
    for index, record in enumerate(
        _iter_dataset(GLAIVE_REPO, GLAIVE_FILE, streaming=streaming)
    ):
        if limit is not None and index >= limit:
            break
        scenarios.append(scenario_from_glaive(record, index=index))
    if not scenarios:
        raise LoaderError("Glaive dataset produced no scenarios")
    return scenarios


def load_dataset_suite(
    kind: Literal["bfcl", "glaive"],
    *,
    split: str = "simple",
    limit: int | None = None,
    streaming: bool = True,
) -> Suite:
    if kind == "bfcl":
        scenarios = load_bfcl(split=split, limit=limit, streaming=streaming)
        return Suite(
            suite_id=f"bfcl-{split}",
            name=f"BFCL v3 {split}",
            description="Streamed BFCL v3 tasks",
            scenarios=scenarios,
            metadata={"dataset": BFCL_REPO, "split": split, "streaming": streaming},
        )
    scenarios = load_glaive(limit=limit, streaming=streaming)
    return Suite(
        suite_id="glaive-v2",
        name="Glaive Function Calling v2",
        description="Streamed Glaive function-calling tasks",
        scenarios=scenarios,
        metadata={"dataset": GLAIVE_REPO, "streaming": streaming},
    )


def suite_from_scenarios(
    suite_id: str,
    scenarios: list[Scenario],
    *,
    name: str = "",
    description: str = "",
) -> Suite:
    return Suite(
        suite_id=suite_id,
        name=name or suite_id,
        description=description,
        scenarios=scenarios,
    )


__all__ = [
    "BFCL_REPO",
    "BFCL_SPLITS",
    "GLAIVE_REPO",
    "Expectation",
    "ExpectedCall",
    "HttpExpectation",
    "LoaderError",
    "MockStep",
    "Scenario",
    "SqlExpectation",
    "StateExpectation",
    "Suite",
    "load_bfcl",
    "load_dataset_suite",
    "load_glaive",
    "load_packaged_suite",
    "load_suite",
    "scenario_from_bfcl",
    "scenario_from_glaive",
    "suite_from_scenarios",
]
