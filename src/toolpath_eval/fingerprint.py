"""Stable identifiers for suites and runs."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .loaders import Suite

SCHEMA_VERSION = 1

NON_EVALUATION_CONFIG_KEYS = frozenset(
    {
        "mean_llm_latency_ms",
        "offline_plan_hash",
        "suite",
        "suite_hash",
        "suite_id",
        "suite_source",
    }
)


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def compute_suite_hash(suite: Suite) -> str:
    """Hash live evaluation content, excluding presentation and offline plans."""

    scenarios = [
        scenario.model_dump(
            mode="json",
            exclude={"name", "description", "tags", "mock_turns"},
        )
        for scenario in suite.scenarios
    ]
    payload = {
        "suite_id": suite.suite_id,
        "system": suite.system,
        "scenarios": scenarios,
    }
    return sha256_json(payload)


def compute_offline_plan_hash(suite: Suite) -> str:
    """Hash scripted offline plans separately from live suite content."""

    payload = {
        "suite_id": suite.suite_id,
        "plans": [
            {
                "id": scenario.id,
                "mock_turns": [
                    [step.model_dump(mode="json") for step in turn]
                    for turn in scenario.mock_turns
                ],
            }
            for scenario in suite.scenarios
        ],
    }
    return sha256_json(payload)


def evaluation_config(config: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in config.items()
        if key not in NON_EVALUATION_CONFIG_KEYS
    }


def compute_run_fingerprint(
    *,
    schema_version: int,
    suite_id: str,
    suite_hash: str,
    offline_plan_hash: str = "",
    model: str,
    profile: str,
    base_url: str,
    config: dict[str, Any],
) -> str:
    return sha256_json(
        {
            "schema_version": schema_version,
            "suite_id": suite_id,
            "suite_hash": suite_hash,
            "offline_plan_hash": offline_plan_hash,
            "model": model,
            "profile": profile,
            "base_url": base_url,
            "config": evaluation_config(config),
        }
    )


__all__ = [
    "NON_EVALUATION_CONFIG_KEYS",
    "SCHEMA_VERSION",
    "canonical_json",
    "compute_offline_plan_hash",
    "compute_run_fingerprint",
    "compute_suite_hash",
    "evaluation_config",
    "sha256_json",
]
