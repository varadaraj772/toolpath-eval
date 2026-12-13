"""Offline mock model: scripted backend and OpenAI-compatible HTTP server.

Both paths replay the ``mock_turns`` script attached to a scenario. The HTTP server
exists so the full OpenAI SDK call path (JSON serialization, headers, timeouts, error
mapping) is exercised in tests and in ``benchmarks/run_local_eval.py --offline``.

Fault injection is used by the benchmark to produce every failure mode deterministically.
It is never enabled for normal runs unless ``--fault-profile degraded`` is requested.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast

from .loaders import MockStep, Scenario, Suite
from .runner import (
    LLMResponse,
    RawToolCall,
    Usage,
    estimate_message_tokens,
    estimate_tokens,
)

JSONDict = dict[str, Any]

# Fault assignment for the bundled core ops suite. Each entry targets a scenario that
# can express the failure without corrupting unrelated assertions.
DEFAULT_FAULT_MAP: dict[str, str] = {
    "cfg-disable-debug": "state",
    "sqlite-add-column": "schema",
    "api-health-triage": "wrong_tool",
    "missing-file-recovery": "loop",
    "log-rotate": "premature",
    "http-ticket-create": "timeout",
}

FAULT_MODES = ("schema", "wrong_tool", "loop", "premature", "state", "timeout")


class MockHTTPError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _completion_payload(
    *,
    content: str | None,
    tool_calls: list[JSONDict],
    model: str,
    usage: JSONDict,
) -> JSONDict:
    message: JSONDict = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
        "usage": usage,
    }


def _tool_payload(name: str, arguments: JSONDict, step: int) -> JSONDict:
    return {
        "id": f"call_{step}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments, sort_keys=True),
        },
    }


class SuiteResponder:
    """Deterministic model script keyed by user prompt."""

    def __init__(
        self,
        suite: Suite,
        *,
        faults: dict[str, str] | None = None,
        timeout_delay_s: float = 0.6,
        default_content: str = "Done.",
    ) -> None:
        self.suite = suite
        self.faults = dict(faults or {})
        self.timeout_delay_s = timeout_delay_s
        self.default_content = default_content
        self._exact: dict[str, tuple[Scenario, int]] = {}
        for scenario in suite.scenarios:
            for turn_index, prompt in enumerate(scenario.user_turns):
                self._exact[prompt.strip()] = (scenario, turn_index)

    # -- routing -----------------------------------------------------------

    def _locate(self, messages: list[JSONDict]) -> tuple[Scenario | None, int, int]:
        user_entries = [
            (index, str(message.get("content", "")))
            for index, message in enumerate(messages)
            if message.get("role") == "user"
        ]
        if not user_entries:
            return None, 0, 0
        last_index, last_content = user_entries[-1]
        key = last_content.strip()
        if key in self._exact:
            scenario, turn_index = self._exact[key]
            return scenario, turn_index, last_index
        for prompt, value in self._exact.items():
            if prompt and (prompt in key or key in prompt):
                return value[0], value[1], last_index
        return None, max(0, len(user_entries) - 1), last_index

    @staticmethod
    def _assistant_steps(messages: list[JSONDict], last_user_index: int) -> int:
        return sum(
            1
            for message in messages[last_user_index + 1:]
            if message.get("role") == "assistant"
        )

    # -- response construction --------------------------------------------

    def _first_tool(self, plan: list[MockStep]) -> MockStep | None:
        return next((step for step in plan if step.tool is not None), None)

    def _normal_step(self, plan: list[MockStep], step_index: int) -> tuple[str | None, JSONDict | None]:
        if not plan or step_index >= len(plan):
            content = plan[-1].content if plan and plan[-1].content else self.default_content
            return content, None
        step = plan[step_index]
        if step.tool is None:
            return step.content, None
        return None, {"name": step.tool, "arguments": step.args, "step": step_index}

    def _respond(
        self,
        plan: list[MockStep],
        step_index: int,
        fault: str | None,
    ) -> tuple[str | None, JSONDict | None]:
        if fault == "premature":
            return "All done.", None
        if fault == "loop":
            first = self._first_tool(plan)
            if first is None:
                return "Loop cannot start without a tool.", None
            if step_index < 4:
                return None, {
                    "name": first.tool,
                    "arguments": first.args,
                    "step": step_index,
                }
            return "Loop guard tripped.", None
        content, call = self._normal_step(plan, step_index)
        if call is None:
            return content, None
        if fault == "schema":
            # At least one required field is invalid for every built-in tool.
            call = {
                "name": call["name"],
                "arguments": {
                    "path": {"invalid": True},
                    "db": [],
                    "sql": 123,
                    "content": 5,
                    "src": [],
                    "dst": 3,
                    "method": 7,
                },
                "step": call["step"],
            }
        elif fault == "wrong_tool":
            if call["step"] == 0:
                call = {
                    "name": "list_files",
                    "arguments": {"path": "."},
                    "step": call["step"],
                }
        elif fault == "state" and call["name"] == "write_file":
            arguments = dict(call["arguments"])
            arguments["content"] = "BROKEN\n"
            call = {**call, "arguments": arguments}
        return None, call

    def __call__(self, request: JSONDict) -> JSONDict:
        messages = list(request.get("messages") or [])
        model = str(request.get("model") or "mock")
        scenario, turn_index, last_user_index = self._locate(messages)
        fault = self.faults.get(scenario.id) if scenario else None

        if fault == "timeout":
            time.sleep(self.timeout_delay_s)

        if scenario is None:
            content: str | None = self.default_content
            call = None
        else:
            plan = scenario.mock_turns[turn_index] if scenario.mock_turns else []
            step_index = self._assistant_steps(messages, last_user_index)
            content, call = self._respond(plan, step_index, fault)

        tool_calls: list[JSONDict] = []
        if call is not None:
            tool_calls.append(_tool_payload(call["name"], call["arguments"], call["step"]))

        prompt_tokens = estimate_message_tokens(messages)
        completion_tokens = estimate_tokens(content or "") + sum(
            estimate_tokens(call_json["function"]["arguments"]) for call_json in tool_calls
        )
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        return _completion_payload(
            content=content,
            tool_calls=tool_calls,
            model=model,
            usage=usage,
        )


class ScriptedBackend:
    """In-process backend implementing the runner protocol."""

    profile = "offline"
    base_url = "offline"

    def __init__(
        self,
        suite: Suite | None = None,
        *,
        responder: SuiteResponder | None = None,
        faults: dict[str, str] | None = None,
    ) -> None:
        if responder is None:
            if suite is None:
                raise ValueError("ScriptedBackend requires a suite or responder")
            responder = SuiteResponder(suite, faults=faults)
        self.responder = responder

    def complete(
        self,
        messages: list[JSONDict],
        tools: list[Any],
        *,
        model: str,
        timeout: float,
    ) -> LLMResponse:
        started = time.perf_counter()
        payload = self.responder({"model": model, "messages": messages})
        elapsed = time.perf_counter() - started
        if timeout is not None and elapsed > timeout:
            raise TimeoutError(f"scripted call took {elapsed:.2f}s, limit {timeout:.2f}s")
        choice = payload["choices"][0]
        message = choice["message"]
        calls = [
            RawToolCall(
                id=call["id"],
                name=call["function"]["name"],
                arguments=call["function"]["arguments"],
            )
            for call in message.get("tool_calls") or []
        ]
        usage = payload.get("usage") or {}
        return LLMResponse(
            content=message.get("content"),
            tool_calls=calls,
            usage=Usage(
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                total_tokens=int(usage.get("total_tokens", 0)),
            ),
            latency_ms=0.0,
            finish_reason=choice.get("finish_reason"),
            usage_estimated=True,
        )


# ---------------------------------------------------------------------------
# OpenAI-compatible HTTP server
# ---------------------------------------------------------------------------


class _MockHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "ToolpathMock/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send(self, status: int, payload: JSONDict) -> None:
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
        except (BrokenPipeError, ConnectionResetError):
            # The client timed out and closed the socket. That is the expected path for
            # the injected timeout fault, so do not emit a server traceback.
            self.close_connection = True

    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/").endswith("/models"):
            self._send(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": getattr(self.server, "mock_model", "mock"),
                            "object": "model",
                            "created": 0,
                            "owned_by": "toolpath",
                        }
                    ],
                },
            )
            return
        self._send(404, {"error": {"message": "not found"}})

    def do_POST(self) -> None:  # noqa: N802
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._send(404, {"error": {"message": "not found"}})
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            request = json.loads(raw)
            responder = cast(Any, self.server).responder
            payload = responder(request)
        except MockHTTPError as exc:
            self._send(exc.status, {"error": {"message": str(exc)}})
            return
        except Exception as exc:  # pragma: no cover - defensive
            self._send(500, {"error": {"message": f"{type(exc).__name__}: {exc}"}})
            return
        self._send(200, payload)


class MockOpenAIServer:
    """Threaded local OpenAI-compatible server on an ephemeral port."""

    def __init__(
        self,
        responder: Callable[[JSONDict], JSONDict],
        *,
        model: str = "mock",
        host: str = "127.0.0.1",
    ) -> None:
        self.responder = responder
        self.model = model
        self._httpd = ThreadingHTTPServer((host, 0), _MockHandler)
        self._httpd.daemon_threads = True
        self._httpd.responder = responder  # type: ignore[attr-defined]
        self._httpd.mock_model = model  # type: ignore[attr-defined]
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self._thread.start()

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def __enter__(self) -> MockOpenAIServer:
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2.0)


__all__ = [
    "DEFAULT_FAULT_MAP",
    "FAULT_MODES",
    "MockHTTPError",
    "MockOpenAIServer",
    "ScriptedBackend",
    "SuiteResponder",
]
