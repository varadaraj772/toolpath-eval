from __future__ import annotations

from toolpath_eval.fingerprint import (
    SCHEMA_VERSION,
    compute_offline_plan_hash,
    compute_run_fingerprint,
    compute_suite_hash,
)


def test_suite_hash_ignores_presentation_metadata(suite):
    baseline = compute_suite_hash(suite)
    renamed = suite.model_copy(deep=True)
    renamed.name = "Renamed suite"
    renamed.description = "Different description"
    renamed.scenarios[0].name = "Renamed scenario"
    renamed.scenarios[0].description = "Different scenario description"
    renamed.scenarios[0].tags = ["different"]
    assert compute_suite_hash(renamed) == baseline


def test_suite_hash_tracks_scenario_content(suite):
    baseline = compute_suite_hash(suite)
    changed = suite.model_copy(deep=True)
    changed.scenarios[0].user_turns = ["A changed prompt"]
    assert compute_suite_hash(changed) != baseline


def test_offline_plan_hash_is_separate_from_live_suite_hash(suite):
    baseline_suite = compute_suite_hash(suite)
    baseline_plan = compute_offline_plan_hash(suite)
    changed = suite.model_copy(deep=True)
    changed.scenarios[0].mock_turns[0][-1].content = "Changed scripted response"
    assert compute_suite_hash(changed) == baseline_suite
    assert compute_offline_plan_hash(changed) != baseline_plan


def test_run_fingerprint_tracks_custom_config_and_identity():
    common = {
        "schema_version": SCHEMA_VERSION,
        "suite_id": "core-ops",
        "suite_hash": "suite-hash",
        "model": "mock",
        "profile": "offline",
        "base_url": "http://localhost:11434/v1",
    }
    first = compute_run_fingerprint(
        **common, config={"custom_setting": "A", "limit": 1}
    )
    same = compute_run_fingerprint(
        **common, config={"custom_setting": "A", "limit": 1}
    )
    different = compute_run_fingerprint(
        **common, config={"custom_setting": "B", "limit": 1}
    )
    other_suite = compute_run_fingerprint(
        **{**common, "suite_hash": "other"},
        config={"custom_setting": "A", "limit": 1},
    )
    assert first == same
    assert first != different
    assert first != other_suite
