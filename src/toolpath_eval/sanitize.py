"""Sanitize identifiers before they are persisted in reports or benchmark results."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlsplit, urlunsplit

_SECRET_PATTERNS = (
    re.compile(
        r"(?i)\b(?:sk|hf|api)[-_](?=[A-Za-z0-9_-]{8,}\b)"
        r"(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{8,}\b"
    ),
    re.compile(r"(?i)\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"(?i)\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\bsk-proj-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bsk-svcacct-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bsk-admin-[A-Za-z0-9_-]{20,}\b"),
)
_BEARER_PATTERN = re.compile(
    r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/-]{10,}=*"
)
_AUTH_SCHEME_PATTERN = re.compile(
    r"(?i)\b(authorization\s*[:=]\s*)(?:basic|digest)\s+[A-Za-z0-9._~+/-]{4,}=*"
)
_ASSIGNMENT_KEY = (
    r"(?:private[._-]?key|privatekey|client[._-]?secret|clientsecret|"
    r"access[._-]?token|accesstoken|auth[._-]?token|authtoken|"
    r"refresh[._-]?token|refreshtoken|id[._-]?token|idtoken|"
    r"api[._-]?key|apikey|access[._-]?key|accesskey|"
    r"secret[._-]?key|secretkey|authorization|credentials?|"
    r"password|passwd|credential|creds|secret|token|bearer|auth)"
)
_KEY_PREFIX = r"(?:(?:[A-Za-z0-9]+)[._-])*"
_KEY_EXPRESSION = r"\\*[\"']?" + _KEY_PREFIX + _ASSIGNMENT_KEY + r"\\*[\"']?"
_SEPARATOR = r"\s*[:=]\s*"
_QUOTED_ASSIGNMENT_PATTERN = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(?P<prefix>" + _KEY_EXPRESSION + _SEPARATOR + r")"
    r"(?P<quote>\\*[\"'])(?P<value>.*?)(?P=quote)"
)
_BARE_ASSIGNMENT_PATTERN = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(?P<prefix>" + _KEY_EXPRESSION + _SEPARATOR + r")"
    r"(?P<value>(?![\\\"'])[^\s,;&)\]}]+)"
)
_ENCODED_TOKEN = re.compile(
    r"(?<![A-Za-z0-9._~%-])[A-Za-z0-9._~%-]*(?:%[0-9A-Fa-f]{2})+"
    r"[A-Za-z0-9._~%-]*"
)
_HIGH_ENTROPY_CANDIDATE = re.compile(
    r"(?<![A-Za-z0-9_-])[A-Za-z0-9_-]{32,128}(?![A-Za-z0-9_-])"
)
_WINDOWS_ABSOLUTE = re.compile(r"^[A-Za-z]:[\\/]")
_EXTRA_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = ()


def set_extra_secret_patterns(patterns: Iterable[str]) -> None:
    """Register additional regex patterns for this process.

    This covers organization-specific secret formats without weakening the
    conservative defaults.
    """

    compiled: list[re.Pattern[str]] = []
    for pattern in patterns:
        try:
            compiled.append(re.compile(pattern))
        except re.error as exc:
            raise ValueError(f"invalid redaction regex {pattern!r}: {exc}") from exc
    global _EXTRA_SECRET_PATTERNS
    _EXTRA_SECRET_PATTERNS = tuple(compiled)


def reset_extra_secret_patterns() -> None:
    global _EXTRA_SECRET_PATTERNS
    _EXTRA_SECRET_PATTERNS = ()


def _entropy(value: str) -> float:
    counts = Counter(value)
    length = len(value)
    return -sum(
        (count / length) * math.log2(count / length)
        for count in counts.values()
    )


def _looks_like_high_entropy_secret(value: str) -> bool:
    if len(value) < 32:
        return False
    if re.fullmatch(r"[0-9a-fA-F]+", value):
        return False
    if re.fullmatch(r"[0-9a-fA-F-]{36}", value):
        return False
    if not (
        any(char.islower() for char in value)
        and any(char.isupper() for char in value)
        and any(char.isdigit() for char in value)
    ):
        return False
    return _entropy(value) >= 4.5


_LITERAL_VALUES = frozenset(
    {
        "",
        "true",
        "false",
        "null",
        "none",
        "undefined",
        "nil",
        "~",
        "bearer",
        "basic",
        "digest",
    }
)
_PLACEHOLDER_PATTERN = re.compile(
    r"^(?:\$\{[^}]*\}|\{\{[^}]*\}\}|<[^>]*>|"
    r"%[A-Za-z_][A-Za-z0-9_]*%|\$[A-Za-z_][A-Za-z0-9_]*|"
    r"env:[A-Za-z_][A-Za-z0-9_]*)$"
)
_TRAILING_PUNCTUATION = re.compile(r"[.,;:!?]+$")


def _is_placeholder_or_literal(value: str) -> bool:
    candidate = value.strip()
    if candidate.lower() in _LITERAL_VALUES:
        return True
    if candidate.startswith("[redacted"):
        return True
    return bool(_PLACEHOLDER_PATTERN.fullmatch(candidate))


def _replace_quoted_assignment(match: re.Match[str]) -> str:
    if _is_placeholder_or_literal(match.group("value")):
        return match.group(0)
    quote = match.group("quote")
    return f"{match.group('prefix')}{quote}[redacted]{quote}"


def _replace_bare_assignment(match: re.Match[str]) -> str:
    value = match.group("value")
    if not value.strip(".,;:!?"):
        return match.group(0)
    if value.startswith(("${", "{{")):
        return match.group(0)
    if _is_placeholder_or_literal(value):
        return match.group(0)
    trailing_match = _TRAILING_PUNCTUATION.search(value)
    trailing = trailing_match.group(0) if trailing_match else ""
    return f"{match.group('prefix')}[redacted]{trailing}"


def _replace_high_entropy(match: re.Match[str]) -> str:
    value = match.group(0)
    return "[redacted]" if _looks_like_high_entropy_secret(value) else value


def _redact_secrets(text: str) -> str:
    text = _BEARER_PATTERN.sub(r"\1 [redacted]", text)
    text = _AUTH_SCHEME_PATTERN.sub(r"\1[redacted]", text)
    text = _QUOTED_ASSIGNMENT_PATTERN.sub(_replace_quoted_assignment, text)
    text = _BARE_ASSIGNMENT_PATTERN.sub(_replace_bare_assignment, text)
    for pattern in (*_SECRET_PATTERNS, *_EXTRA_SECRET_PATTERNS):
        text = pattern.sub("[redacted]", text)
    return _HIGH_ENTROPY_CANDIDATE.sub(_replace_high_entropy, text)


def _contains_secret(text: str) -> bool:
    return _redact_secrets(text) != text


def _replace_encoded_token(match: re.Match[str]) -> str:
    token = match.group(0)
    decoded = token
    for _ in range(2):
        candidate = unquote(decoded)
        if candidate == decoded:
            break
        decoded = candidate
    if _contains_secret(decoded) or _contains_secret(token):
        return "[redacted]"
    return token


_URL_IN_TEXT = re.compile(r"https?://[^\s'\"<>]+")
_UNIX_LOCAL_PATH = re.compile(
    r"(?<![\w:/])/(?:Users|home|private|var|tmp|opt|mnt|Volumes)/[^\s'\"<>]+"
)
_WINDOWS_LOCAL_PATH = re.compile(r"(?<!\w)[A-Za-z]:\\[^\s'\"<>]+")
_PARENT_PATH = re.compile(r"(?:\.\./)+[^\s'\"<>]+")

_SENSITIVE_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "access_token",
        "accesstoken",
        "auth",
        "authorization",
        "bearer",
        "client_secret",
        "clientsecret",
        "credential",
        "credentials",
        "id_token",
        "idtoken",
        "private_key",
        "privatekey",
        "password",
        "passwd",
        "refresh_token",
        "refreshtoken",
        "secret",
        "secretkey",
        "accesskey",
        "token",
        "authtoken",
        "bearertoken",
    }
)
_SENSITIVE_KEY_SUFFIXES = (
    "_api_key",
    "_credential",
    "_password",
    "_secret",
    "_token",
)
_URL_KEYS = frozenset(
    {
        "api_base",
        "api_url",
        "base_url",
        "endpoint",
        "server_url",
        "url",
    }
)
_SUITE_KEYS = frozenset(
    {
        "scenario_path",
        "scenario_source",
        "source",
        "suite",
        "suite_path",
        "suite_source",
    }
)


def _normalize_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")


def _is_sensitive_key(key: str) -> bool:
    normalized = _normalize_key(key)
    return normalized in _SENSITIVE_KEYS or normalized.endswith(
        _SENSITIVE_KEY_SUFFIXES
    )


def _decoded_path(path: str) -> str:
    decoded = path
    for _ in range(2):
        candidate = unquote(decoded)
        if candidate == decoded:
            break
        decoded = candidate
    return decoded


def _sanitize_path(path: str) -> str:
    decoded = _decoded_path(path)
    redacted = _redact_secrets(decoded)
    if redacted != decoded:
        return redacted
    return _redact_secrets(path)


def sanitize_base_url(url: str | None) -> str:
    """Drop credentials, query strings, and fragments from a base URL.

    Scheme, host, port, and path are preserved so reports remain useful for
    identifying the endpoint without storing secrets. Token-like path segments
    are redacted after percent-decoding.
    """

    if not url:
        return ""
    text = str(url).strip()
    if not text:
        return ""

    try:
        parsed = urlsplit(text)
    except ValueError:
        return _sanitize_path(text.split("#", 1)[0].split("?", 1)[0])

    if not parsed.scheme or not parsed.netloc:
        base = text.split("#", 1)[0].split("?", 1)[0]
        if "@" in base and "://" not in base:
            authority, separator, remainder = base.partition("/")
            if "@" in authority:
                authority = authority.rsplit("@", 1)[-1]
                base = authority + separator + remainder
        return _sanitize_path(base)

    host = parsed.hostname
    if not host:
        return f"{parsed.scheme}://"

    host_text = f"[{host}]" if ":" in host and not host.startswith("[") else host
    try:
        port = parsed.port
    except ValueError:
        port = None
    netloc = host_text + (f":{port}" if port is not None else "")
    path = _sanitize_path(parsed.path or "")
    return urlunsplit((parsed.scheme, netloc, path, "", ""))


def sanitize_suite_reference(
    value: str | Path | None,
    suite_id: str = "",
) -> str:
    """Keep a useful suite identifier without persisting an absolute local path."""

    if value is None:
        return suite_id
    text = str(value).strip()
    if not text:
        return suite_id
    if text.startswith("package:"):
        return text
    if text.startswith(("http://", "https://")):
        return sanitize_base_url(text)

    normalized = text.replace("\\", "/")
    is_absolute = (
        normalized.startswith("/")
        or normalized.startswith("~")
        or bool(_WINDOWS_ABSOLUTE.match(text))
    )
    parts = [part for part in normalized.split("/") if part]
    if is_absolute or ".." in parts:
        return parts[-1] if parts else suite_id
    return "/".join(parts) if parts else suite_id


def _query_has_secret(query: str) -> bool:
    for key, value in parse_qsl(query, keep_blank_values=True):
        if _is_sensitive_key(key):
            return True
        if _contains_secret(unquote(value)):
            return True
    return False


def _sanitize_url_in_text(url: str) -> str:
    try:
        parsed = urlsplit(url)
    except ValueError:
        return url
    sensitive = bool(parsed.username or parsed.password)
    if not sensitive and parsed.query:
        sensitive = _query_has_secret(parsed.query)
    if not sensitive and _contains_secret(_decoded_path(parsed.path)):
        sensitive = True
    if not sensitive and parsed.fragment:
        sensitive = _contains_secret(unquote(parsed.fragment))
    return sanitize_base_url(url) if sensitive else url


def _basename_path(raw: str) -> str:
    cleaned = raw.rstrip(".,;:)")
    suffix = raw[len(cleaned):]
    parts = [part for part in re.split(r"[/\\]", cleaned.rstrip("/\\")) if part]
    basename = parts[-1] if parts else "path"
    return f"[local-path]/{basename}{suffix}"


def _redact_paths_and_tokens(text: str) -> str:
    text = _UNIX_LOCAL_PATH.sub(lambda match: _basename_path(match.group(0)), text)
    text = _WINDOWS_LOCAL_PATH.sub(lambda match: _basename_path(match.group(0)), text)
    text = _PARENT_PATH.sub(lambda match: _basename_path(match.group(0)), text)
    text = _ENCODED_TOKEN.sub(_replace_encoded_token, text)
    return _redact_secrets(text)


def _sanitize_serialized_json(text: str, depth: int) -> str | None:
    if depth >= 5:
        return None
    stripped = text.strip()
    if not stripped or stripped[0] not in '{["':
        return None
    try:
        parsed = json.loads(stripped)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(parsed, (dict, list, str)):
        return None
    sanitized = sanitize_nested(parsed, _depth=depth + 1)
    if sanitized == parsed:
        return None
    if isinstance(parsed, str):
        return json.dumps(sanitized, ensure_ascii=False)
    return json.dumps(sanitized, ensure_ascii=False, separators=(",", ":"))


def sanitize_text(value: str | None, *, _depth: int = 0) -> str | None:
    """Redact secrets and machine-specific paths from free-form text.

    Public URLs without credentials or sensitive query parameters are preserved.
    Normal prose is left unchanged. Serialized JSON, including escaped and nested
    JSON, is sanitized by key before falling back to text matching.
    """

    if not isinstance(value, str) or not value:
        return value
    embedded = _sanitize_serialized_json(value, _depth)
    if embedded is not None:
        return embedded
    parts: list[str] = []
    last = 0
    for match in _URL_IN_TEXT.finditer(value):
        parts.append(_redact_paths_and_tokens(value[last:match.start()]))
        parts.append(_sanitize_url_in_text(match.group(0)))
        last = match.end()
    parts.append(_redact_paths_and_tokens(value[last:]))
    return "".join(parts)


def sanitize_nested(value, key: str | None = None, *, _depth: int = 0):
    """Recursively sanitize dictionaries, lists, and strings.

    Sensitive keys are replaced entirely. Suite and URL keys receive structural
    sanitization. Other strings receive targeted text sanitization, so normal
    content and useful debugging text are preserved.
    """

    if isinstance(value, dict):
        sanitized_dict: dict[str, object] = {}
        for item_key, item_value in value.items():
            original_key = str(item_key)
            sanitized_key = sanitize_text(original_key, _depth=_depth) or original_key
            candidate = sanitized_key
            suffix = 2
            while candidate in sanitized_dict:
                candidate = f"{sanitized_key}#{suffix}"
                suffix += 1
            sanitized_dict[candidate] = sanitize_nested(
                item_value, key=original_key, _depth=_depth
            )
        return sanitized_dict
    if isinstance(value, (list, tuple)):
        return [sanitize_nested(item, key=key, _depth=_depth) for item in value]
    if isinstance(value, str):
        if key is not None:
            normalized = _normalize_key(key)
            if _is_sensitive_key(key):
                if _is_placeholder_or_literal(value):
                    return value
                return "[redacted]"
            if normalized in _SUITE_KEYS:
                return sanitize_suite_reference(value)
            if normalized in _URL_KEYS:
                return sanitize_base_url(value)
        return sanitize_text(value, _depth=_depth)
    return value


__all__ = [
    "reset_extra_secret_patterns",
    "sanitize_base_url",
    "sanitize_nested",
    "sanitize_suite_reference",
    "sanitize_text",
    "set_extra_secret_patterns",
]
