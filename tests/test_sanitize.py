from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

from toolpath_eval.memory import BoundedTrajectoryStore, RunSummary
from toolpath_eval.mockllm import ScriptedBackend
from toolpath_eval.reporter import load_report, save_report, summarize
from toolpath_eval.runner import ToolCallRecord, Trajectory, run_suite
from toolpath_eval.sandbox import SandboxDiff
from toolpath_eval.sanitize import (
    reset_extra_secret_patterns,
    sanitize_base_url,
    sanitize_nested,
    sanitize_suite_reference,
    sanitize_text,
    set_extra_secret_patterns,
)


def test_sanitize_base_url_removes_credentials_query_and_fragment():
    assert (
        sanitize_base_url("http://user:pass@localhost:11434/v1?api_key=secret#frag")
        == "http://localhost:11434/v1"
    )
    assert (
        sanitize_base_url("https://token@example.test/v1?token=abc#section")
        == "https://example.test/v1"
    )
    assert sanitize_base_url("http://localhost:8080/v1") == "http://localhost:8080/v1"
    assert sanitize_base_url("http://[::1]:11434/v1?x=1") == "http://[::1]:11434/v1"
    assert (
        sanitize_base_url("localhost:11434/v1?api_key=secret#frag")
        == "localhost:11434/v1"
    )
    assert (
        sanitize_base_url("user:pass@localhost:11434/v1?api_key=secret")
        == "localhost:11434/v1"
    )
    assert sanitize_base_url("offline") == "offline"
    assert sanitize_base_url(None) == ""


def test_sanitize_base_url_redacts_token_like_path_segments():
    assert (
        sanitize_base_url("http://localhost:11434/v1/sk-ABCDEFGH1234")
        == "http://localhost:11434/v1/[redacted]"
    )
    assert (
        sanitize_base_url(
            "http://localhost:11434/v1/%73%6b-ABCDEFGH1234"
        )
        == "http://localhost:11434/v1/[redacted]"
    )


def test_sanitize_text_preserves_normal_text_and_public_urls():
    assert sanitize_text("This is normal text.") == "This is normal text."
    assert (
        sanitize_text("See https://api.example.com/v1?foo=bar for details.")
        == "See https://api.example.com/v1?foo=bar for details."
    )
    redacted = sanitize_text(
        "token=sk-ABCDEFGH1234 path=/Users/alice/private/file.txt"
    )
    assert "sk-ABCDEFGH1234" not in redacted
    assert "/Users/alice" not in redacted
    assert "file.txt" in redacted


def test_sanitize_expanded_secret_patterns():
    text = (
        "github=ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ012345 "
        "aws=AKIAABCDEFGHIJKLMNOP "
        "jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0In0.signature123456 "
        "auth=Bearer abcdefghijklmnop"
    )
    redacted = sanitize_text(text)
    assert "ghp_" not in redacted
    assert "AKIA" not in redacted
    assert "eyJhbGci" not in redacted
    assert "abcdefghijklmnop" not in redacted
    assert "Bearer [redacted]" in redacted


def test_custom_redaction_patterns():
    set_extra_secret_patterns([r"CUSTOM-[0-9]{6}"])
    try:
        redacted = sanitize_text("value=CUSTOM-123456")
        assert "CUSTOM-123456" not in redacted
        assert redacted == "value=[redacted]"
        nested = sanitize_nested({"note": "value=CUSTOM-654321"})
        assert nested["note"] == "value=[redacted]"
    finally:
        reset_extra_secret_patterns()


def test_high_entropy_unknown_secret_is_redacted():
    secret = "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    redacted = sanitize_text(f"unknown={secret}")
    assert secret not in redacted
    assert redacted == "unknown=[redacted]"


def test_legitimate_task_identifiers_are_not_redacted():
    for value in ("api-health-triage", "api-retry-recovery", "sk-health-triage"):
        assert sanitize_text(value) == value


def test_modern_provider_key_formats_are_redacted():
    keys = (
        "sk-proj-" + "A" * 40,
        "sk-svcacct-" + "b" * 40,
        "sk-ant-api03-" + "c" * 40,
        "sk-admin-" + "d" * 40,
    )
    for key in keys:
        redacted = sanitize_text(f"key={key}")
        assert key not in redacted
        assert redacted == "key=[redacted]"


def test_generic_assignment_secret_detection_and_allowlists():
    assert sanitize_text('api_key = "hunter2hunter2"') == (
        'api_key = "[redacted]"'
    )
    assert sanitize_text("password: abcdefghijklmnop") == (
        "password: [redacted]"
    )
    assert sanitize_text("token = ${TOKEN}") == "token = ${TOKEN}"
    assert sanitize_text("token = {{ vault_token }}") == (
        "token = {{ vault_token }}"
    )
    assert sanitize_text("token_version = v1.2.3") == "token_version = v1.2.3"


def test_short_sensitive_assignments_are_redacted():
    cases = {
        "password=hunter2": "password=[redacted]",
        "token=abc123": "token=[redacted]",
        "api_key: short": "api_key: [redacted]",
        "db_password = short": "db_password = [redacted]",
        "x-api-key: short": "x-api-key: [redacted]",
        "db.password = short": "db.password = [redacted]",
        '{"apiKey": "short"}': '{"apiKey":"[redacted]"}',
        "clientSecret=short": "clientSecret=[redacted]",
        "accessToken: abc123": "accessToken: [redacted]",
        'password="hunter2";': 'password="[redacted]";',
        "password=hunter2,": "password=[redacted],",
        "secret: 'abc'": "secret: '[redacted]'",
        "Authorization: Basic dXNlcjpwYXNz": "Authorization: [redacted]",
    }
    for text, expected in cases.items():
        assert sanitize_text(text) == expected


def test_quoted_escaped_and_nested_json_are_redacted():
    assert sanitize_text('{"password": "hunter2"}') == (
        '{"password":"[redacted]"}'
    )
    assert sanitize_text('{\\"password\\":\\"hunter2\\"}') == (
        '{\\"password\\":\\"[redacted]\\"}'
    )
    assert sanitize_text('{"payload":"{\\"token\\":\\"abc123\\"}"}') == (
        '{"payload":"{\\"token\\":\\"[redacted]\\"}"}'
    )
    nested = sanitize_text(
        '{"outer": {"client_secret": "s3cr3t", "ok": true}}'
    )
    assert "s3cr3t" not in nested
    assert '"ok":true' in nested


def test_encoded_and_punctuated_secrets_are_redacted():
    assert sanitize_text("password=%68%75%6e%74%65%72%32") == (
        "password=[redacted]"
    )
    assert sanitize_text("value=%73%6b-ABCDEFGH1234") == "value=[redacted]"
    assert sanitize_text("https://example.com/v1?password=hunter2") == (
        "https://example.com/v1"
    )


def test_placeholders_and_literals_are_preserved():
    for text in (
        "password = ${DB_PASSWORD}",
        "password = {{ vault_password }}",
        "token = null",
        "token = false",
        'password = ""',
        '{"password": ""}',
        '{"token": null}',
    ):
        assert sanitize_text(text) == text


def test_trajectory_redacts_raw_arguments_outputs_errors_and_diff():
    secret = "hunter2"
    trajectory = Trajectory(
        task_id="raw-and-diff",
        run_id="raw-and-diff",
        model="mock",
        started_at=datetime.now(timezone.utc).isoformat(),
        tool_calls=[
            ToolCallRecord(
                turn=0,
                step=0,
                name="write_file",
                raw_arguments='{\\"password\\":\\"hunter2\\"}',
                arguments={"password": secret},
                result="token=abc123",
                parse_error="password=hunter2",
                schema_error="token=abc123",
            )
        ],
        sandbox_diff=SandboxDiff(
            files_added={
                "/Users/alice/private/secret.txt": "password=hunter2",
            },
            files_changed={"relative.txt": "token=abc123"},
            files_removed=["/Users/alice/private/old.txt"],
            sqlite_changed=["/Users/alice/private/db.sqlite"],
        ),
    )
    serialized = trajectory.model_dump_json()
    assert secret not in serialized
    assert "abc123" not in serialized
    assert "/Users/alice" not in serialized
    assert "relative.txt" in serialized


def test_nested_dict_keys_are_sanitized():
    sanitized = sanitize_nested(
        {"/Users/alice/private/secret.txt": "plain content"}
    )
    assert "/Users/alice" not in repr(sanitized)
    assert sanitized["[local-path]/secret.txt"] == "plain content"


def test_nested_dict_key_collisions_do_not_drop_values():
    sanitized = sanitize_nested(
        {
            "/Users/alice/a/file.txt": "first",
            "/Users/bob/b/file.txt": "second",
        }
    )
    assert "/Users/alice" not in repr(sanitized)
    assert "/Users/bob" not in repr(sanitized)
    assert len(sanitized) == 2
    assert set(sanitized.values()) == {"first", "second"}


def test_secret_negative_cases_are_not_redacted():
    cases = (
        "This is normal debugging text.",
        "task id api-health-triage",
        "commit 9f3a0e5b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f",
        "uuid 123e4567-e89b-12d3-a456-426614174000",
        "checksum sha256:9f3a0e5b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f",
        "https://api.example.com/v1?foo=bar",
        "max_tokens = 4096",
        "token_version = v1.2.3",
        "secretary = hello",
        "password_hint = use a passphrase",
        "debug_token_count = 5",
        "secret_name = prod-db",
        '{"path": "docs/x", "status": "ok"}',
        '{"error": "file not found"}',
        "tokenizer = bpe",
        "passwordless = true",
        "maxTokens = 4096",
        "tokenCount = 5",
        "apiVersion = 2",
        "See https://example.com/docs?page=2 for details.",
    )
    for text in cases:
        assert sanitize_text(text) == text


def test_sanitize_nested_redacts_nested_config_and_sensitive_keys():
    sanitized = sanitize_nested(
        {
            "suite": "/Users/alice/private/scenarios/core_ops.yaml",
            "nested": {
                "base_url": "http://user:pass@host/v1?api_key=secret",
                "paths": ["/Users/alice/private", "C:\\Users\\alice\\private"],
            },
            "items": [
                "https://api.example.com/v1?token=secret",
                {"token": "sk-ABCDEFGH1234"},
            ],
            "normal": "plain text",
        }
    )
    serialized = repr(sanitized)
    assert "/Users/alice" not in serialized
    assert "C:\\Users\\alice" not in serialized
    assert "sk-ABCDEFGH1234" not in serialized
    assert "user:pass" not in serialized
    assert sanitized["suite"] == "core_ops.yaml"
    assert sanitized["normal"] == "plain text"
    assert sanitized["nested"]["base_url"] == "http://host/v1"
    assert sanitized["items"][1]["token"] == "[redacted]"


def test_trajectory_sanitizes_messages_tool_outputs_and_base_url():
    secret = "sk-ABCDEFGH1234"
    trajectory = Trajectory(
        task_id="sanitize",
        run_id="run",
        model="mock",
        base_url="http://user:pass@host/v1?api_key=secret",
        started_at=datetime.now(timezone.utc).isoformat(),
        messages=[
            {
                "role": "tool",
                "name": "read_file",
                "content": f"token={secret} path=/Users/alice/private/file.txt",
            }
        ],
        tool_calls=[
            ToolCallRecord(
                turn=0,
                step=0,
                name="read_file",
                raw_arguments='{"path": "/Users/alice/private/file.txt"}',
                arguments={"path": "/Users/alice/private/file.txt"},
                result=f"token={secret}",
            )
        ],
    )
    serialized = trajectory.model_dump_json()
    assert secret not in serialized
    assert "/Users/alice" not in serialized
    assert "file.txt" in serialized
    assert trajectory.base_url == "http://host/v1"
    assert trajectory.tool_calls[0].arguments["path"].endswith("file.txt")


def test_report_loading_sanitizes_nested_config(suite, tmp_path):
    backend = ScriptedBackend(suite)
    trajectory = run_suite(
        [suite.scenarios[0]], backend, "mock", "sanitize-load"
    )[0]
    report = summarize(
        [trajectory],
        run_id="sanitize-load",
        suite_id=suite.suite_id,
        model="mock",
        config={
            "suite": "/Users/alice/private/scenarios/core_ops.yaml",
            "nested": {
                "base_url": "http://user:pass@host/v1?api_key=secret",
                "paths": ["/Users/alice/private", "C:\\Users\\alice\\private"],
            },
            "items": [{"token": "sk-ABCDEFGH1234"}],
        },
    )
    path = tmp_path / "report.json"
    path.write_text(report.model_dump_json(), encoding="utf-8")
    loaded = load_report(path)
    serialized = loaded.model_dump_json()
    assert "/Users/alice" not in serialized
    assert "C:\\Users\\alice" not in serialized
    assert "sk-ABCDEFGH1234" not in serialized
    assert loaded.config["suite"] == "core_ops.yaml"
    assert loaded.config["nested"]["base_url"] == "http://host/v1"
    assert loaded.config["items"][0]["token"] == "[redacted]"


def test_save_report_sanitizes_post_validation_mutation(suite, tmp_path):
    secret = "sk-ABCDEFGH1234"
    trajectory = run_suite(
        [suite.scenarios[0]], ScriptedBackend(suite), "mock", "post-mutation"
    )[0]
    report = summarize(
        [trajectory],
        run_id="post-mutation",
        suite_id=suite.suite_id,
        model="mock",
    )
    report.config["nested"] = {
        "token": secret,
        "path": "/Users/alice/private/file.txt",
    }
    report.trajectories[0].messages = [
        {"role": "tool", "content": f"token={secret}"}
    ]
    path = tmp_path / "post-mutation.json"
    save_report(report, path)
    serialized = path.read_text(encoding="utf-8")
    assert secret not in serialized
    assert "/Users/alice" not in serialized


def test_trajectory_direct_dump_sanitizes_after_mutation():
    secret = "sk-ABCDEFGH1234"
    trajectory = Trajectory(
        task_id="direct-dump",
        run_id="direct-dump",
        model="mock",
        started_at=datetime.now(timezone.utc).isoformat(),
    )
    trajectory.messages = [
        {"role": "tool", "content": f"token={secret} path=/Users/alice/private"}
    ]
    serialized = trajectory.model_dump_json()
    assert secret not in serialized
    assert "/Users/alice" not in serialized


def test_report_direct_dump_sanitizes_after_mutation(suite):
    secret = "sk-ABCDEFGH1234"
    trajectory = run_suite(
        [suite.scenarios[0]], ScriptedBackend(suite), "mock", "direct-report"
    )[0]
    report = summarize(
        [trajectory],
        run_id="direct-report",
        suite_id=suite.suite_id,
        model="mock",
    )
    report.config["nested"] = {"token": secret}
    report.trajectories[0].messages = [
        {"role": "tool", "content": f"token={secret}"}
    ]
    serialized = report.model_dump_json()
    assert secret not in serialized


def test_store_sanitizes_post_validation_mutation(tmp_path):
    secret = "sk-ABCDEFGH1234"
    trajectory = Trajectory(
        task_id="post-mutation",
        run_id="post-mutation",
        model="mock",
        started_at=datetime.now(timezone.utc).isoformat(),
    )
    trajectory.messages = [
        {"role": "tool", "content": f"token={secret} path=/Users/alice/private"}
    ]
    path = tmp_path / "post-mutation.sqlite3"
    with BoundedTrajectoryStore(path, batch_size=1) as store:
        store.add(trajectory)
        store.flush()
    connection = sqlite3.connect(path)
    try:
        payload = connection.execute(
            "SELECT payload_json FROM trajectories"
        ).fetchone()[0]
    finally:
        connection.close()
    assert secret not in payload
    assert "/Users/alice" not in payload


def test_sqlite_metadata_sanitizes_nested_config(tmp_path):
    path = tmp_path / "metadata.sqlite3"
    secret = "sk-ABCDEFGH1234"
    with BoundedTrajectoryStore(path) as store:
        store.start_run(
            RunSummary(
                run_id="metadata",
                model="mock",
                suite_id="core-ops",
                config={
                    "nested": {
                        "token": secret,
                        "path": "/Users/alice/private",
                    },
                    "items": [secret],
                    "normal": "plain text",
                },
            )
        )
    connection = sqlite3.connect(path)
    try:
        config_json = connection.execute(
            "SELECT config_json FROM runs"
        ).fetchone()[0]
    finally:
        connection.close()
    assert secret not in config_json
    assert "/Users/alice" not in config_json
    assert "plain text" in config_json


def test_sanitize_suite_reference_keeps_safe_identifiers():
    assert (
        sanitize_suite_reference("/Users/alice/project/scenarios/core_ops.yaml")
        == "core_ops.yaml"
    )
    assert (
        sanitize_suite_reference("C:\\Users\\alice\\scenarios\\core_ops.yaml")
        == "core_ops.yaml"
    )
    assert sanitize_suite_reference("scenarios/core_ops.yaml") == (
        "scenarios/core_ops.yaml"
    )
    assert sanitize_suite_reference(
        "package:toolpath_eval/scenarios/core_ops.yaml"
    ) == "package:toolpath_eval/scenarios/core_ops.yaml"
    assert sanitize_suite_reference("../private/suite.yaml") == "suite.yaml"
    assert sanitize_suite_reference(None, "core-ops") == "core-ops"


def test_summarize_sanitizes_report_and_trajectory_base_urls(suite, tmp_path):
    backend = ScriptedBackend(suite)
    backend.base_url = "http://user:pass@localhost:11434/v1?api_key=secret#frag"
    trajectories = run_suite(
        [suite.scenarios[0]], backend, "mock", "sanitize-report"
    )
    suite_path = tmp_path / "private" / "scenarios" / "core_ops.yaml"
    report = summarize(
        trajectories,
        run_id="sanitize-report",
        suite_id=suite.suite_id,
        model="mock",
        base_url=backend.base_url,
        config={"suite": str(suite_path)},
    )
    assert report.base_url == "http://localhost:11434/v1"
    assert report.trajectories[0].base_url == "http://localhost:11434/v1"
    assert report.config["suite"] == "core_ops.yaml"
