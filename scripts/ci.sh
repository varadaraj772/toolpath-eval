#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BUILD_DIR="$(mktemp -d)"
SMOKE_DIR="$(mktemp -d)"
trap 'rm -rf "$BUILD_DIR" "$SMOKE_DIR"' EXIT

ruff check src benchmarks tests
mypy src/toolpath_eval
pip check
pytest -q --cov=toolpath_eval --cov-report=term-missing

python -m build --outdir "$BUILD_DIR"
python -m venv "$SMOKE_DIR/venv"
"$SMOKE_DIR/venv/bin/pip" install --quiet "$BUILD_DIR"/*.whl
"$SMOKE_DIR/venv/bin/pip" check
cd "$SMOKE_DIR"
"$SMOKE_DIR/venv/bin/toolpath-eval" --version
"$SMOKE_DIR/venv/bin/toolpath-eval" run --offline --limit 1 --out report.json --quiet \
  --min-free-ram-mb 0 --max-swap-percent 100
"$SMOKE_DIR/venv/bin/toolpath-eval" inspect report.json --task cfg-disable-debug
