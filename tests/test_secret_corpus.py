"""Synthetic secret-redaction corpus with measured false positives and negatives.

The corpus is intentionally small and hand-curated. It exercises explicit
sensitive assignments, provider tokens, JSON (plain, escaped, nested), encoded
values, punctuation, and common non-secret identifiers. In this build the corpus
contains 25 positive cases and 23 negative cases with 0 measured false negatives
and 0 measured false positives (run ``pytest -q tests/test_secret_corpus.py -s``).

This is not a claim of complete secret detection.
"""

from __future__ import annotations

from toolpath_eval.sanitize import sanitize_text

POSITIVE_CASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("password=hunter2", ("hunter2",)),
    ("token=abc123", ("abc123",)),
    ("api_key: short", ("short",)),
    ("db_password = short", ("short",)),
    ("x-api-key: short", ("short",)),
    ('password="hunter2"', ("hunter2",)),
    ("password=hunter2,", ("hunter2",)),
    ("secret: 'abc'", ("abc",)),
    ("client_secret: s3cr3t", ("s3cr3t",)),
    ('{"apiKey": "short"}', ("short",)),
    ("clientSecret=short", ("short",)),
    ("accessToken: abc123", ("abc123",)),
    ("db.password = short", ("short",)),
    ('{"password": "hunter2"}', ("hunter2",)),
    ('{\\"password\\":\\"hunter2\\"}', ("hunter2",)),
    ('{"payload":"{\\"token\\":\\"abc123\\"}"}', ("abc123",)),
    ('{"outer": {"refresh_token": "r3fr3sh"}}', ("r3fr3sh",)),
    ("Authorization: Bearer abcdefghijkl", ("abcdefghijkl",)),
    ("Authorization: Basic dXNlcjpwYXNz", ("dXNlcjpwYXNz",)),
    ("password=%68%75%6e%74%65%72%32", ("hunter2",)),
    ("value=%73%6b-ABCDEFGH1234", ("sk-ABCDEFGH1234",)),
    ("token=ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ012345", ("ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ012345",)),
    ("token=sk-ABCDEFGH1234", ("sk-ABCDEFGH1234",)),
    ("tool output: password=hunter2", ("hunter2",)),
    ('{\n  "password": "hunter2"\n}', ("hunter2",)),
)

NEGATIVE_CASES: tuple[str, ...] = (
    "This is normal debugging text.",
    "task id api-health-triage",
    "task id api-retry-recovery",
    "commit 9f3a0e5b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f",
    "uuid 123e4567-e89b-12d3-a456-426614174000",
    "checksum sha256:9f3a0e5b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f",
    "https://api.example.com/v1?foo=bar",
    "See https://example.com/docs?page=2 for details.",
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
    '{"password": ""}',
    "token = null",
)


def _false_negatives() -> list[str]:
    failures: list[str] = []
    for text, secrets in POSITIVE_CASES:
        redacted = sanitize_text(text) or ""
        for secret in secrets:
            if secret in redacted:
                failures.append(f"{text!r} leaked {secret!r}")
    return failures


def _false_positives() -> list[str]:
    return [
        text
        for text in NEGATIVE_CASES
        if sanitize_text(text) != text
    ]


def test_synthetic_secret_corpus_has_no_false_negatives():
    failures = _false_negatives()
    assert not failures, failures


def test_synthetic_secret_corpus_has_no_false_positives():
    failures = _false_positives()
    assert not failures, failures


def test_corpus_metrics_are_reported(capsys):
    false_negatives = _false_negatives()
    false_positives = _false_positives()
    print(
        f"corpus_positives={len(POSITIVE_CASES)} "
        f"false_negatives={len(false_negatives)} "
        f"corpus_negatives={len(NEGATIVE_CASES)} "
        f"false_positives={len(false_positives)}"
    )
    assert len(false_negatives) == 0
    assert len(false_positives) == 0
