"""Deterministic mock environments for tool-calling agents.

Every sandbox owns an in-memory filesystem, one or more SQLite databases, and an
in-process HTTP router. Nothing touches the public network, no wall-clock value is
embedded in state, and directory listings and SQLite dumps are canonicalized before
hashing. Given the same starting configuration and the same tool calls, two sandboxes
always produce the same ``SandboxState.sha256`` value.

The sandbox is intentionally *not* a security boundary. It is a reproducibility tool
for evaluation workloads, not a hostile-code runtime.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

JSONDict = dict[str, Any]


class SandboxError(RuntimeError):
    """Raised when a sandbox operation cannot be completed."""


# ---------------------------------------------------------------------------
# Tool specifications and argument schemas
# ---------------------------------------------------------------------------


class ToolSpec(BaseModel):
    """An OpenAI-compatible function tool definition."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    parameters: JSONDict = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )

    def as_openai_tool(self) -> JSONDict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ListFilesArgs(BaseModel):
    path: str = "."


class ReadFileArgs(BaseModel):
    path: str


class WriteFileArgs(BaseModel):
    path: str
    content: str


class DeleteFileArgs(BaseModel):
    path: str


class MoveFileArgs(BaseModel):
    src: str
    dst: str


class SqliteQueryArgs(BaseModel):
    db: str
    sql: str = Field(min_length=1)


class SqliteExecuteArgs(BaseModel):
    db: str
    sql: str = Field(min_length=1)


class HttpRequestArgs(BaseModel):
    method: Literal["GET", "POST", "PUT", "PATCH", "DELETE"] = "GET"
    path: str
    body: JSONDict | None = None


BUILTIN_TOOL_SPECS: dict[str, ToolSpec] = {
    "list_files": ToolSpec(
        name="list_files",
        description="List immediate children of a directory in the sandbox workspace.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory path. Defaults to '.'."}
            },
        },
    ),
    "read_file": ToolSpec(
        name="read_file",
        description="Read a UTF-8 text file from the sandbox workspace.",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    ),
    "write_file": ToolSpec(
        name="write_file",
        description="Create or overwrite a UTF-8 text file. Parent directories are created.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    ),
    "delete_file": ToolSpec(
        name="delete_file",
        description="Delete a file from the sandbox workspace.",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    ),
    "move_file": ToolSpec(
        name="move_file",
        description="Move or rename a file inside the sandbox workspace.",
        parameters={
            "type": "object",
            "properties": {
                "src": {"type": "string"},
                "dst": {"type": "string"},
            },
            "required": ["src", "dst"],
        },
    ),
    "sqlite_query": ToolSpec(
        name="sqlite_query",
        description="Run a read-only SELECT/WITH/PRAGMA query against a sandbox SQLite database.",
        parameters={
            "type": "object",
            "properties": {
                "db": {"type": "string", "description": "Database name, for example app.db."},
                "sql": {"type": "string"},
            },
            "required": ["db", "sql"],
        },
    ),    "sqlite_execute": ToolSpec(
        name="sqlite_execute",
        description="Execute one mutating SQL statement against a sandbox SQLite database.",
        parameters={
            "type": "object",
            "properties": {
                "db": {"type": "string"},
                "sql": {"type": "string"},
            },
            "required": ["db", "sql"],
        },
    ),
    "http_request": ToolSpec(
        name="http_request",
        description="Call a mocked HTTP route registered in the sandbox environment.",
        parameters={
            "type": "object",
            "properties": {
                "method": {
                    "type": "string",
                    "enum": ["GET", "POST", "PUT", "PATCH", "DELETE"],
                },
                "path": {"type": "string"},
                "body": {"type": "object"},
            },
            "required": ["path"],
        },
    ),
}

BUILTIN_ARG_MODELS: dict[str, type[BaseModel]] = {
    "list_files": ListFilesArgs,
    "read_file": ReadFileArgs,
    "write_file": WriteFileArgs,
    "delete_file": DeleteFileArgs,
    "move_file": MoveFileArgs,
    "sqlite_query": SqliteQueryArgs,
    "sqlite_execute": SqliteExecuteArgs,
    "http_request": HttpRequestArgs,
}


# ---------------------------------------------------------------------------
# Sandbox configuration
# ---------------------------------------------------------------------------


class HttpResponseSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: int = 200
    body: Any = None
    headers: dict[str, str] = Field(default_factory=dict)
    delay_ms: int = 0


class HttpRoute(BaseModel):
    """A mocked route. ``responses`` is consumed in order; the last entry repeats."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["GET", "POST", "PUT", "PATCH", "DELETE"] = "GET"
    path: str
    responses: list[HttpResponseSpec] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _shorthand(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "responses" in data:
            return data
        item = dict(data)
        spec: JSONDict = {"status": item.pop("status", 200), "body": item.pop("body", None)}
        for key in ("headers", "delay_ms"):
            if key in item:
                spec[key] = item.pop(key)
        item["responses"] = [spec]
        return item


class SandboxConfig(BaseModel):
    """Declarative starting state for a deterministic sandbox."""

    model_config = ConfigDict(extra="forbid")

    files: dict[str, str] = Field(default_factory=dict)
    sqlite: dict[str, list[str]] = Field(default_factory=dict)
    http_routes: list[HttpRoute] = Field(default_factory=list)
    allow_unknown_tools: bool = False
    http_stub: JSONDict = Field(
        default_factory=lambda: {
            "status": 200,
            "body": {"ok": True},
        }
    )


# ---------------------------------------------------------------------------
# State snapshot
# ---------------------------------------------------------------------------


class SandboxState(BaseModel):
    """Canonical, hashable snapshot of a sandbox."""

    files: dict[str, str] = Field(default_factory=dict)
    sqlite: dict[str, list[JSONDict]] = Field(default_factory=dict)
    http: list[JSONDict] = Field(default_factory=list)

    def canonical_json(self) -> str:
        return json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


class SandboxDiff(BaseModel):
    """Human-readable difference between two snapshots."""

    files_added: dict[str, str] = Field(default_factory=dict)
    files_changed: dict[str, str] = Field(default_factory=dict)
    files_removed: list[str] = Field(default_factory=list)
    sqlite_changed: list[str] = Field(default_factory=list)
    http_requests: int = 0


def diff_states(before: SandboxState, after: SandboxState) -> SandboxDiff:
    added = {k: v for k, v in after.files.items() if k not in before.files}
    changed = {
        k: v for k, v in after.files.items() if k in before.files and before.files[k] != v
    }
    removed = sorted(k for k in before.files if k not in after.files)
    sqlite_changed = sorted(
        db for db in after.sqlite if before.sqlite.get(db) != after.sqlite[db]
    )
    return SandboxDiff(
        files_added=added,
        files_changed=changed,
        files_removed=removed,
        sqlite_changed=sqlite_changed,
        http_requests=len(after.http),
    )


# ---------------------------------------------------------------------------
# JSON-schema to pydantic helper (used for external tools and output checks)
# ---------------------------------------------------------------------------


def _annotation_for(schema: JSONDict) -> Any:
    kind = schema.get("type")
    if isinstance(kind, list):
        non_null = [k for k in kind if k != "null"]
        kind = non_null[0] if non_null else None
    if kind == "string":
        return str
    if kind == "integer":
        return int
    if kind == "number":
        return float
    if kind == "boolean":
        return bool
    if kind == "array":
        item = schema.get("items")
        return (
            list[_annotation_for(item)]  # type: ignore[misc]
            if isinstance(item, dict)
            else list[Any]
        )
    if kind == "object" and isinstance(schema.get("properties"), dict):
        return build_pydantic_model("Nested", schema)
    if kind == "object":
        return dict[str, Any]
    return Any


def build_pydantic_model(
    name: str,
    schema: JSONDict,
    *,
    extra: Literal["allow", "forbid", "ignore"] = "ignore",
) -> type[BaseModel]:
    """Build a pydantic model from a practical subset of JSON Schema.

    Supported: object properties, required, enums (lossy to the primitive type),
    arrays, nested objects, and the usual scalar types. Unknown keywords are ignored.
    """

    from pydantic import create_model

    properties = schema.get("properties") or {}
    required = set(schema.get("required") or [])
    fields: dict[str, tuple[Any, Any]] = {}
    for field_name, field_schema in properties.items():
        if not isinstance(field_schema, dict):
            field_schema = {}
        annotation = _annotation_for(field_schema)
        if field_name in required:
            fields[field_name] = (annotation, ...)
        else:
            # Optional[...] keeps this importable on Python 3.10, where Any | None is
            # not supported by typing.Any.
            fields[field_name] = (Optional[annotation], None)  # noqa: UP045
    valid_name = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name) or "Model"
    if valid_name[0].isdigit():
        valid_name = f"M_{valid_name}"
    return create_model(
        valid_name,
        __config__=ConfigDict(extra=extra),
        **fields,
    )


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def normalize_path(raw: str) -> str:
    """Normalize a workspace-relative path and reject escapes."""

    if not isinstance(raw, str) or not raw.strip():
        raise SandboxError("path must be a non-empty string")
    pure = PurePosixPath(raw.replace("\\", "/"))
    if pure.is_absolute():
        raise SandboxError(f"absolute paths are not allowed: {raw!r}")
    if ".." in pure.parts:
        raise SandboxError(f"parent traversal is not allowed: {raw!r}")
    parts = [part for part in pure.parts if part not in ("", ".")]
    return "/".join(parts) if parts else "."


def _validate_db_name(name: str) -> str:
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        raise SandboxError(f"invalid database name: {name!r}")
    return name


# Read-only queries may use SELECT, CTEs, and a small set of introspection pragmas.
_QUERY_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    }
)
_SAFE_QUERY_PRAGMAS = frozenset(
    {
        "collation_list",
        "compile_options",
        "database_list",
        "foreign_key_check",
        "foreign_key_list",
        "freelist_count",
        "function_list",
        "index_info",
        "index_list",
        "index_xinfo",
        "integrity_check",
        "module_list",
        "page_count",
        "page_size",
        "pragma_list",
        "quick_check",
        "schema_version",
        "table_info",
        "table_list",
        "table_xinfo",
        "user_version",
    }
)
_DENIED_SQL_FUNCTIONS = frozenset({"load_extension", "readfile", "writefile"})


def _sql_function_name(arg1: Any, arg2: Any) -> str:
    value = arg2 if arg2 is not None else arg1
    return str(value or "").lower()


def _query_authorizer(
    action: int,
    arg1: Any,
    arg2: Any,
    dbname: Any,
    trigger: Any,
) -> int:
    del dbname, trigger
    if action in _QUERY_ACTIONS:
        if action == sqlite3.SQLITE_FUNCTION and _sql_function_name(arg1, arg2) in (
            _DENIED_SQL_FUNCTIONS
        ):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_PRAGMA and str(arg1 or "").lower() in _SAFE_QUERY_PRAGMAS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _execute_authorizer(
    action: int,
    arg1: Any,
    arg2: Any,
    dbname: Any,
    trigger: Any,
) -> int:
    del dbname, trigger
    if action in {sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH, sqlite3.SQLITE_PRAGMA}:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and _sql_function_name(
        arg1, arg2
    ) in _DENIED_SQL_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


# ---------------------------------------------------------------------------
# Sandbox
# ---------------------------------------------------------------------------


class Sandbox:
    """Isolated deterministic environment with mock FS, SQLite, and HTTP."""

    def __init__(
        self,
        config: SandboxConfig | None = None,
        tool_specs: list[ToolSpec] | None = None,
        *,
        workdir: str | Path | None = None,
    ) -> None:
        self.config = config or SandboxConfig()
        self.workdir = Path(workdir) if workdir is not None else Path(
            tempfile.mkdtemp(prefix="toolpath-sandbox-")
        )
        self.workdir.mkdir(parents=True, exist_ok=True)
        self._owns_workdir = workdir is None
        self.tool_specs: dict[str, ToolSpec] = {}
        for spec in tool_specs or []:
            self.tool_specs[spec.name] = spec
        for name, spec in BUILTIN_TOOL_SPECS.items():
            self.tool_specs.setdefault(name, spec)
        self._external_models: dict[str, type[BaseModel] | None] = {}
        self._http_counters: dict[str, int] = {}
        self.files: dict[str, str] = {}
        for raw_path, content in self.config.files.items():
            self.files[normalize_path(raw_path)] = content
        self._db_paths: dict[str, Path] = {}
        self._init_databases()
        self.http_log: list[JSONDict] = []
        self._initial_state = self.snapshot()

    # -- lifecycle ---------------------------------------------------------

    def __enter__(self) -> Sandbox:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_workdir:
            shutil.rmtree(self.workdir, ignore_errors=True)

    @property
    def initial_state(self) -> SandboxState:
        return self._initial_state

    # -- state -------------------------------------------------------------

    def snapshot(self) -> SandboxState:
        sqlite_state = {
            name: self._dump_database(path)
            for name, path in sorted(self._db_paths.items())
            if path.exists()
        }
        return SandboxState(
            files=dict(sorted(self.files.items())),
            sqlite=sqlite_state,
            http=[dict(entry) for entry in self.http_log],
        )

    def state_hash(self) -> str:
        return self.snapshot().sha256()

    def diff(self) -> SandboxDiff:
        return diff_states(self._initial_state, self.snapshot())

    # -- filesystem --------------------------------------------------------

    def list_files(self, path: str = ".") -> list[JSONDict]:
        normalized = normalize_path(path)
        if (
            normalized != "."
            and normalized not in self.files
            and not any(p.startswith(f"{normalized}/") for p in self.files)
        ):
            raise SandboxError(f"directory not found: {normalized}")
        prefix = "" if normalized == "." else f"{normalized}/"
        children: dict[str, str] = {}
        for existing in self.files:
            if not existing.startswith(prefix):
                continue
            remainder = existing[len(prefix):]
            if not remainder:
                continue
            head = remainder.split("/", 1)[0]
            children[head] = "dir" if "/" in remainder else "file"
        return [
            {"path": f"{prefix}{head}", "type": kind}
            for head, kind in sorted(children.items())
        ]

    def read_file(self, path: str) -> str:
        normalized = normalize_path(path)
        if normalized not in self.files:
            raise SandboxError(f"file not found: {normalized}")
        return self.files[normalized]

    def write_file(self, path: str, content: str) -> None:
        normalized = normalize_path(path)
        if normalized == ".":
            raise SandboxError("cannot write to the workspace root")
        self.files[normalized] = content

    def delete_file(self, path: str) -> None:
        normalized = normalize_path(path)
        if normalized not in self.files:
            raise SandboxError(f"file not found: {normalized}")
        del self.files[normalized]

    def move_file(self, src: str, dst: str) -> None:
        src_n = normalize_path(src)
        dst_n = normalize_path(dst)
        if src_n not in self.files:
            raise SandboxError(f"file not found: {src_n}")
        if dst_n in self.files:
            raise SandboxError(f"destination already exists: {dst_n}")
        self.files[dst_n] = self.files.pop(src_n)

    # -- SQLite ------------------------------------------------------------

    def _init_databases(self) -> None:
        for name, statements in self.config.sqlite.items():
            safe = _validate_db_name(name)
            path = self.workdir / safe
            connection = sqlite3.connect(path)
            try:
                if statements:
                    script = ";\n".join(
                        statement.strip().rstrip(";") for statement in statements
                    )
                    connection.executescript(script)
                connection.commit()
            finally:
                connection.close()
            self._db_paths[safe] = path

    def _db_path(self, name: str) -> Path:
        safe = _validate_db_name(name)
        if safe not in self._db_paths:
            path = self.workdir / safe
            self._db_paths[safe] = path
        return self._db_paths[safe]

    def _dump_database(self, path: Path) -> list[JSONDict]:
        connection = sqlite3.connect(path)
        try:
            objects = connection.execute(
                "SELECT type, name, tbl_name, sql FROM sqlite_master "
                "WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name"
            ).fetchall()
            dumped: list[JSONDict] = []
            for object_type, name, table_name, sql in objects:
                if object_type == "table":
                    escaped = str(name).replace('"', '""')
                    cursor = connection.execute(f'SELECT * FROM "{escaped}"')
                    columns = [
                        description[0] for description in cursor.description or []
                    ]
                    rows = [
                        dict(zip(columns, row, strict=False))
                        for row in cursor.fetchall()
                    ]
                    rows.sort(
                        key=lambda row: json.dumps(
                            row, sort_keys=True, default=str
                        )
                    )
                    dumped.append(
                        {
                            "type": "table",
                            "name": name,
                            "columns": columns,
                            "rows": rows,
                            "sql": sql,
                        }
                    )
                else:
                    dumped.append(
                        {
                            "type": object_type,
                            "name": name,
                            "table": table_name,
                            "sql": sql,
                        }
                    )
            return dumped
        finally:
            connection.close()

    def sqlite_query(self, db: str, sql: str) -> JSONDict:
        statement = sql.lstrip().split(None, 1)[0].upper() if sql.strip() else ""
        if statement not in {"SELECT", "WITH", "PRAGMA", "EXPLAIN"}:
            raise SandboxError("sqlite_query only accepts read-only statements")
        path = self._db_path(db)
        if not path.exists():
            raise SandboxError(f"database not found: {db}")
        connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            connection.execute("PRAGMA query_only = ON")
            connection.set_authorizer(_query_authorizer)
            cursor = connection.execute(sql)
            columns = [description[0] for description in cursor.description or []]
            rows = [list(row) for row in cursor.fetchall()]
            return {"columns": columns, "rows": rows, "row_count": len(rows)}
        except sqlite3.DatabaseError as exc:
            raise SandboxError(f"query rejected: {exc}") from exc
        finally:
            connection.close()

    def sqlite_execute(self, db: str, sql: str) -> JSONDict:
        path = self._db_path(db)
        connection = sqlite3.connect(path)
        try:
            connection.set_authorizer(_execute_authorizer)
            cursor = connection.execute(sql)
            connection.commit()
            return {
                "rows_affected": cursor.rowcount,
                "lastrowid": cursor.lastrowid,
            }
        except sqlite3.DatabaseError as exc:
            connection.rollback()
            raise SandboxError(f"statement rejected: {exc}") from exc
        finally:
            connection.close()

    # -- HTTP --------------------------------------------------------------

    def http_request(self, method: str, path: str, body: Any = None) -> JSONDict:
        method = method.upper()
        route = next(
            (
                candidate
                for candidate in self.config.http_routes
                if candidate.method == method and candidate.path == path
            ),
            None,
        )
        if route is None:
            response = {
                "status": 404,
                "body": {"error": "no matching mock route", "path": path},
            }
        else:
            key = f"{route.method} {route.path}"
            index = self._http_counters.get(key, 0)
            spec = route.responses[min(index, len(route.responses) - 1)] if route.responses else (
                HttpResponseSpec()
            )
            self._http_counters[key] = index + 1
            if spec.delay_ms:
                time.sleep(spec.delay_ms / 1000.0)
            response = {
                "status": spec.status,
                "body": spec.body,
                "headers": spec.headers,
            }
        self.http_log.append(
            {
                "method": method,
                "path": path,
                "body": body,
                "status": response["status"],
            }
        )
        return response

    # -- tool invocation ---------------------------------------------------

    def _validate_arguments(self, tool: str, arguments: JSONDict) -> JSONDict:
        model = BUILTIN_ARG_MODELS.get(tool)
        if model is None:
            model = self._external_models.get(tool)
            if tool not in self._external_models:
                spec = self.tool_specs.get(tool)
                if spec is None or not spec.parameters.get("properties"):
                    model = None
                else:
                    try:
                        model = build_pydantic_model("Args", spec.parameters)
                    except Exception:  # pragma: no cover - defensive for odd schemas
                        model = None
                self._external_models[tool] = model
        if model is None:
            return arguments
        validated = model.model_validate(arguments)
        return validated.model_dump(exclude_none=True)

    def invoke(self, tool: str, raw_arguments: str | JSONDict | None) -> JSONDict:
        """Invoke a tool and return a structured record.

        The return value is deliberately JSON-only so it can be persisted without
        keeping sandbox objects alive.
        """

        started = time.perf_counter()
        if isinstance(raw_arguments, dict):
            raw = json.dumps(raw_arguments, sort_keys=True)
        else:
            raw = raw_arguments or "{}"

        record: JSONDict = {
            "tool": tool,
            "raw_arguments": raw,
            "arguments": None,
            "parse_error": None,
            "schema_error": None,
            "result": "",
            "is_error": False,
        }

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            record["parse_error"] = f"arguments are not valid JSON: {exc}"
            record["result"] = json.dumps(
                {"error": record["parse_error"], "error_type": "argument_parse_error"},
                sort_keys=True,
            )
            record["is_error"] = True
            record["latency_ms"] = (time.perf_counter() - started) * 1000.0
            return record

        if not isinstance(parsed, dict):
            record["parse_error"] = "arguments must be a JSON object"
            record["result"] = json.dumps(
                {"error": record["parse_error"], "error_type": "argument_parse_error"},
                sort_keys=True,
            )
            record["is_error"] = True
            record["latency_ms"] = (time.perf_counter() - started) * 1000.0
            return record

        record["arguments"] = parsed
        try:
            arguments = self._validate_arguments(tool, parsed)
        except ValidationError as exc:
            record["schema_error"] = exc.errors(include_url=False).__repr__()
            record["result"] = json.dumps(
                {
                    "error": "invalid tool arguments",
                    "error_type": "schema_validation_error",
                    "details": exc.errors(include_url=False),
                },
                sort_keys=True,
                default=str,
            )
            record["is_error"] = True
            record["latency_ms"] = (time.perf_counter() - started) * 1000.0
            return record

        try:
            result = self._dispatch(tool, arguments)
            record["result"] = json.dumps(result, sort_keys=True, default=str)
        except SandboxError as exc:
            record["is_error"] = True
            record["result"] = json.dumps(
                {"error": str(exc), "error_type": "sandbox_error"}, sort_keys=True
            )
        except Exception as exc:  # pragma: no cover - defensive
            record["is_error"] = True
            record["result"] = json.dumps(
                {"error": str(exc), "error_type": type(exc).__name__}, sort_keys=True
            )
        record["latency_ms"] = (time.perf_counter() - started) * 1000.0
        return record

    def _dispatch(self, tool: str, arguments: JSONDict) -> Any:
        if tool == "list_files":
            return self.list_files(arguments.get("path", "."))
        if tool == "read_file":
            return {"path": arguments["path"], "content": self.read_file(arguments["path"])}
        if tool == "write_file":
            self.write_file(arguments["path"], arguments["content"])
            return {"path": normalize_path(arguments["path"]), "bytes": len(arguments["content"])}
        if tool == "delete_file":
            self.delete_file(arguments["path"])
            return {"deleted": normalize_path(arguments["path"])}
        if tool == "move_file":
            self.move_file(arguments["src"], arguments["dst"])
            return {"src": normalize_path(arguments["src"]), "dst": normalize_path(arguments["dst"])}
        if tool == "sqlite_query":
            return self.sqlite_query(arguments["db"], arguments["sql"])
        if tool == "sqlite_execute":
            return self.sqlite_execute(arguments["db"], arguments["sql"])
        if tool == "http_request":
            return self.http_request(
                arguments.get("method", "GET"),
                arguments["path"],
                arguments.get("body"),
            )
        if tool in self.tool_specs or self.config.allow_unknown_tools:
            return {
                "status": "ok",
                "tool": tool,
                "arguments": arguments,
                "note": "external tool stub",
            }
        raise SandboxError(f"unknown tool: {tool}")
