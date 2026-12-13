from __future__ import annotations

import json

import pytest

from toolpath_eval.sandbox import (
    HttpRoute,
    Sandbox,
    SandboxConfig,
    SandboxError,
    diff_states,
    normalize_path,
)


def test_filesystem_operations_and_path_safety(tmp_path):
    config = SandboxConfig(files={"a.txt": "alpha", "dir/b.txt": "beta"})
    with Sandbox(config, workdir=tmp_path / "sandbox") as sandbox:
        listing = sandbox.list_files(".")
        assert [item["path"] for item in listing] == ["a.txt", "dir"]
        assert [item["path"] for item in sandbox.list_files("dir")] == ["dir/b.txt"]
        assert sandbox.read_file("a.txt") == "alpha"

        sandbox.write_file("dir/c.txt", "gamma")
        assert sandbox.read_file("dir/c.txt") == "gamma"
        sandbox.move_file("dir/c.txt", "moved.txt")
        assert sandbox.read_file("moved.txt") == "gamma"
        sandbox.delete_file("a.txt")
        with pytest.raises(SandboxError):
            sandbox.read_file("a.txt")

        with pytest.raises(SandboxError):
            sandbox.read_file("../outside.txt")
        with pytest.raises(SandboxError):
            sandbox.write_file("/etc/passwd", "nope")
        with pytest.raises(SandboxError):
            sandbox.move_file("moved.txt", "moved.txt")


def test_state_hash_is_deterministic(tmp_path):
    config = SandboxConfig(
        files={"a.txt": "alpha", "b.txt": "beta"},
        sqlite={"app.db": ["CREATE TABLE t (id INTEGER)", "INSERT INTO t VALUES (1)"]},
    )
    with (
        Sandbox(config, workdir=tmp_path / "one") as first,
        Sandbox(config, workdir=tmp_path / "two") as second,
    ):
        assert first.state_hash() == second.state_hash()
        first.write_file("c.txt", "gamma")
        second.write_file("c.txt", "gamma")
        first.sqlite_execute("app.db", "INSERT INTO t VALUES (2)")
        second.sqlite_execute("app.db", "INSERT INTO t VALUES (2)")
        assert first.state_hash() == second.state_hash()
        second.write_file("c.txt", "different")
        assert first.state_hash() != second.state_hash()


def test_sqlite_query_execute_and_read_only_guard(tmp_path):
    config = SandboxConfig(
        sqlite={
            "app.db": [
                "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT)",
                "INSERT INTO users (name) VALUES ('Ada')",
            ]
        }
    )
    with Sandbox(config, workdir=tmp_path / "db") as sandbox:
        result = sandbox.sqlite_query("app.db", "SELECT name FROM users ORDER BY id")
        assert result["columns"] == ["name"]
        assert result["rows"] == [["Ada"]]
        assert result["row_count"] == 1

        executed = sandbox.sqlite_execute(
            "app.db", "INSERT INTO users (name) VALUES ('Grace')"
        )
        assert executed["rows_affected"] == 1
        rows = sandbox.sqlite_query("app.db", "SELECT name FROM users ORDER BY id")
        assert rows["rows"] == [["Ada"], ["Grace"]]

        with pytest.raises(SandboxError):
            sandbox.sqlite_query("app.db", "DELETE FROM users")
        with pytest.raises(SandboxError):
            sandbox.sqlite_query("../escape.db", "SELECT 1")


def test_http_sequenced_routes_and_log(tmp_path):
    config = SandboxConfig(
        http_routes=[
            HttpRoute(
                method="GET",
                path="/flaky",
                responses=[
                    {"status": 500, "body": {"error": "down"}},
                    {"status": 200, "body": {"status": "ok"}},
                ],
            ),
            HttpRoute(method="POST", path="/tickets", body={"id": 42}),
        ]
    )
    with Sandbox(config, workdir=tmp_path / "http") as sandbox:
        first = sandbox.http_request("GET", "/flaky")
        second = sandbox.http_request("GET", "/flaky")
        third = sandbox.http_request("GET", "/flaky")
        assert first["status"] == 500
        assert second["status"] == 200
        assert third["status"] == 200
        created = sandbox.http_request("POST", "/tickets", {"title": "Disk full"})
        assert created["body"] == {"id": 42}
        missing = sandbox.http_request("GET", "/missing")
        assert missing["status"] == 404
        assert len(sandbox.http_log) == 5
        assert sandbox.http_log[0]["path"] == "/flaky"
        assert sandbox.http_log[-1]["status"] == 404


def test_tool_invocation_schema_and_parse_errors(tmp_path):
    with Sandbox(SandboxConfig(), workdir=tmp_path / "tools") as sandbox:
        bad_json = sandbox.invoke("read_file", "{not json")
        assert bad_json["parse_error"]
        assert bad_json["is_error"]

        bad_schema = sandbox.invoke("read_file", {"path": 123})
        assert bad_schema["schema_error"]
        assert bad_schema["is_error"]
        assert json.loads(bad_schema["result"])["error_type"] == "schema_validation_error"

        missing = sandbox.invoke("read_file", {"path": "nope.txt"})
        assert missing["is_error"]
        assert "file not found" in missing["result"]

        unknown = sandbox.invoke("rm_rf", {"path": "."})
        assert unknown["is_error"]
        assert "unknown tool" in unknown["result"]

        valid = sandbox.invoke("write_file", {"path": "x.txt", "content": "hello"})
        assert not valid["is_error"]
        assert sandbox.read_file("x.txt") == "hello"


def test_external_tool_stub(tmp_path):
    config = SandboxConfig(allow_unknown_tools=True)
    with Sandbox(config, workdir=tmp_path / "external") as sandbox:
        result = sandbox.invoke("lookup_weather", {"city": "Paris"})
        assert not result["is_error"]
        payload = json.loads(result["result"])
        assert payload["status"] == "ok"
        assert payload["arguments"] == {"city": "Paris"}


def test_state_hash_includes_schema_objects(tmp_path):
    config = SandboxConfig(
        sqlite={
            "app.db": [
                "CREATE TABLE t (id INTEGER PRIMARY KEY, value TEXT)",
                "INSERT INTO t (value) VALUES ('initial')",
            ]
        }
    )
    with Sandbox(config, workdir=tmp_path / "schema") as sandbox:
        table_only = sandbox.state_hash()
        sandbox.sqlite_execute("app.db", "CREATE INDEX idx_t_value ON t(value)")
        with_index = sandbox.state_hash()
        sandbox.sqlite_execute("app.db", "CREATE VIEW v AS SELECT value FROM t")
        with_view = sandbox.state_hash()
        sandbox.sqlite_execute(
            "app.db",
            "CREATE TRIGGER tr AFTER INSERT ON t "
            "BEGIN UPDATE t SET value = value; END",
        )
        with_trigger = sandbox.state_hash()
        assert len({table_only, with_index, with_view, with_trigger}) == 4


def test_snapshot_diff(tmp_path):
    config = SandboxConfig(files={"keep.txt": "one", "drop.txt": "gone"})
    with Sandbox(config, workdir=tmp_path / "diff") as sandbox:
        before = sandbox.snapshot()
        sandbox.write_file("keep.txt", "two")
        sandbox.write_file("new.txt", "new")
        sandbox.delete_file("drop.txt")
        after = sandbox.snapshot()
        diff = diff_states(before, after)
        assert diff.files_added == {"new.txt": "new"}
        assert diff.files_changed == {"keep.txt": "two"}
        assert diff.files_removed == ["drop.txt"]
        assert not diff.sqlite_changed


def test_sqlite_query_blocks_mutating_cte_and_pragmas(tmp_path):
    config = SandboxConfig(
        sqlite={
            "app.db": [
                "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT)",
                "INSERT INTO users (name) VALUES ('Ada')",
            ]
        }
    )
    with Sandbox(config, workdir=tmp_path / "readonly") as sandbox:
        assert sandbox.sqlite_query(
            "app.db", "SELECT COUNT(*) FROM users"
        )["rows"] == [[1]]
        assert sandbox.sqlite_query(
            "app.db", "WITH x AS (SELECT 1) SELECT COUNT(*) FROM users"
        )["rows"] == [[1]]
        pragma = sandbox.sqlite_query("app.db", "PRAGMA table_info(users)")
        assert [row[1] for row in pragma["rows"]] == ["id", "name"]
        assert sandbox.sqlite_query(
            "app.db", "EXPLAIN SELECT * FROM users"
        )["row_count"] >= 1

        with pytest.raises(SandboxError):
            sandbox.sqlite_query(
                "app.db", "WITH x AS (SELECT 1) DELETE FROM users"
            )
        with pytest.raises(SandboxError):
            sandbox.sqlite_query("app.db", "PRAGMA user_version = 7")
        with pytest.raises(SandboxError):
            sandbox.sqlite_query("app.db", "PRAGMA journal_mode = DELETE")
        before_missing = sandbox.state_hash()
        with pytest.raises(SandboxError):
            sandbox.sqlite_query("missing.db", "SELECT 1")
        assert sandbox.state_hash() == before_missing
        assert sandbox.sqlite_query(
            "app.db", "SELECT COUNT(*) FROM users"
        )["rows"] == [[1]]


def test_sqlite_execute_blocks_filesystem_escapes(tmp_path):
    config = SandboxConfig(
        sqlite={
            "app.db": [
                "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT)",
                "INSERT INTO users (name) VALUES ('Ada')",
            ]
        }
    )
    outside = tmp_path / "outside.db"
    with Sandbox(config, workdir=tmp_path / "escape") as sandbox:
        with pytest.raises(SandboxError):
            sandbox.sqlite_execute(
                "app.db", f"ATTACH DATABASE '{outside}' AS escaped"
            )
        assert not outside.exists()

        with pytest.raises(SandboxError):
            sandbox.sqlite_execute("app.db", f"VACUUM INTO '{outside}'")
        assert not outside.exists()

        with pytest.raises(SandboxError):
            sandbox.sqlite_execute("app.db", "PRAGMA user_version = 7")
        assert sandbox.sqlite_query("app.db", "PRAGMA user_version")["rows"] == [[0]]

        updated = sandbox.sqlite_execute(
            "app.db", "UPDATE users SET name = 'Grace' WHERE id = 1"
        )
        assert updated["rows_affected"] == 1
        assert sandbox.sqlite_query(
            "app.db", "SELECT name FROM users"
        )["rows"] == [["Grace"]]


def test_normalize_path():
    assert normalize_path(".") == "."
    assert normalize_path("./a//b.txt") == "a/b.txt"
    assert normalize_path("a\\b.txt") == "a/b.txt"
    with pytest.raises(SandboxError):
        normalize_path("a/../../b")
