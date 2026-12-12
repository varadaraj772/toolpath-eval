"""Sanitize identifiers before they are persisted in reports or benchmark results."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlsplit, urlunsplit

_TOKEN_PATTERN = re.compile(r"(?i)\b(?:sk|hf|api)[-_][A-Za-z0-9_-]{8,}\b")
_WINDOWS_ABSOLUTE = re.compile(r"^[A-Za-z]:[\\/]")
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
        "credential",
        "credentials",
        "id_token",
        "idtoken",
        "password",
        "passwd",
        "private_key",
        "refresh_token",
        "refreshtoken",
        "secret",
        "token",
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
    if _TOKEN_PATTERN.search(decoded):
        return _TOKEN_PATTERN.sub("[redacted]", decoded)
    return _TOKEN_PATTERN.sub("[redacted]", path)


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
        if _TOKEN_PATTERN.search(unquote(value)):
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
    if not sensitive and _TOKEN_PATTERN.search(_decoded_path(parsed.path)):
        sensitive = True
    if not sensitive and parsed.fragment:
        sensitive = bool(_TOKEN_PATTERN.search(unquote(parsed.fragment)))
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
    redacted = _TOKEN_PATTERN.sub("[redacted]", text)
    if redacted != text:
        return redacted
    if "%" in text:
        decoded = unquote(text)
        if _TOKEN_PATTERN.search(decoded):
            return _TOKEN_PATTERN.sub("[redacted]", decoded)
    return text


def sanitize_text(value: str | None) -> str | None:
    """Redact secrets and machine-specific paths from free-form text.

    Public URLs without credentials or sensitive query parameters are preserved.
    Normal prose is left unchanged.
    """

    if not isinstance(value, str) or not value:
        return value
    parts: list[str] = []
    last = 0
    for match in _URL_IN_TEXT.finditer(value):
        parts.append(_redact_paths_and_tokens(value[last:match.start()]))
        parts.append(_sanitize_url_in_text(match.group(0)))
        last = match.end()
    parts.append(_redact_paths_and_tokens(value[last:]))
    return "".join(parts)


def sanitize_nested(value, key: str | None = None):
    """Recursively sanitize dictionaries, lists, and strings.

    Sensitive keys are replaced entirely. Suite and URL keys receive structural
    sanitization. Other strings receive targeted text sanitization, so normal
    content and useful debugging text are preserved.
    """

    if isinstance(value, dict):
        return {
            str(item_key): sanitize_nested(item_value, key=str(item_key))
            for item_key, item_value in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [sanitize_nested(item, key=key) for item in value]
    if isinstance(value, str):
        if key is not None:
            normalized = _normalize_key(key)
            if _is_sensitive_key(key):
                return "[redacted]"
            if normalized in _SUITE_KEYS:
                return sanitize_suite_reference(value)
            if normalized in _URL_KEYS:
                return sanitize_base_url(value)
        return sanitize_text(value)
    return value


__all__ = [
    "sanitize_base_url",
    "sanitize_nested",
    "sanitize_suite_reference",
    "sanitize_text",
]
