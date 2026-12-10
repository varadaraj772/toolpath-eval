from __future__ import annotations

from pathlib import Path

import pytest

from toolpath_eval.loaders import Suite, load_suite
from toolpath_eval.mockllm import MockOpenAIServer, SuiteResponder

ROOT = Path(__file__).resolve().parents[1]
SUITE_PATH = ROOT / "scenarios" / "core_ops.yaml"


@pytest.fixture(scope="session")
def suite() -> Suite:
    return load_suite(SUITE_PATH)


@pytest.fixture(scope="session")
def suite_path() -> Path:
    return SUITE_PATH


@pytest.fixture
def mock_server(suite: Suite):
    with MockOpenAIServer(SuiteResponder(suite)) as server:
        yield server
