# toolpath-eval

Deterministic trajectory regression testing for tool-calling agents on local
OpenAI-compatible endpoints. Built for Ollama, MLX, llama.cpp, and vLLM. No paid API
keys are required, and the bundled suite runs fully offline.

Agent changes rarely fail with a single bad string. They fail by selecting the wrong
tool, skipping a step, repeating a loop, passing invalid arguments, or leaving the
filesystem in the wrong state. `toolpath-eval` records the full trajectory, asserts on
tool behavior and sandbox state, classifies the failure, and produces a Markdown diff
that can be attached to a pull request.

## Architecture

![toolpath-eval architecture](docs/architecture.svg)

1. **Scenario loader** reads local YAML suites, BFCL v3, or Glaive v2. Dataset reads
   use `streaming=True` by default.
2. **Deterministic sandbox** provides an in-memory filesystem, real SQLite databases in
   a temporary directory with an authorizer that blocks filesystem-attaching SQL, and an
   in-process HTTP router. Final state is canonicalized and hashed with SHA-256.
3. **Local runner** calls any OpenAI-compatible `/v1/chat/completions` endpoint, handles
   multi-turn tool loops, and records latency, token usage, retries, and validation
   errors.
4. **Assertions and failure classifier** apply deterministic checks and map every
   failed trajectory to one taxonomy mode.
5. **Regression diff** compares two run reports on pass rate, p95 latency, tokens per
   task, and failure-mode deltas.

## Features

- Deterministic mock filesystem, SQLite, and HTTP routes with a reproducible state hash.
- SQLite query and write tools run behind read-only connections and an authorizer that
  denies `ATTACH`, `DETACH`, mutating pragmas, and external file writes.
- Single-turn and multi-turn tool-calling trajectories.
- Raw and parsed tool arguments, Pydantic validation errors, per-call latency, retry
  count, prompt/completion tokens, tokens per second, and sandbox diff.
- The required assertions, dataset ground-truth argument matching, and a tool-call cap.
- Six exact failure modes with stable precedence.
- SQLite persistence in bounded batches with `gc.collect()` after each flush.
- Persistence failures return a partial status with `internal_error` instead of raising.
- Per-scenario and per-turn RAM and swap guards that stop live runs before swap thrashing.
- Streaming adapters for BFCL v3 and Glaive Function Calling v2.
- 15 bundled core scenarios plus 5 extended scenarios for prompt injection, tool
  avoidance, ambiguity, user correction, and idempotency.
- CLI commands: `run`, `diff`, `inspect`, `publish`.
- Recursive report sanitization for endpoint credentials, query strings, fragments,
  token paths, nested config, trajectory messages, and absolute suite paths.
- Extensible redaction patterns with `--redact-regex` and high-entropy token detection.
- Suite content hashes, offline plan hashes, run fingerprints, and schema versions for
  strict report identity.
- Compatibility checks that reject suite content, model, profile, scope, schema, and
  configuration mismatches before reporting a regression verdict.
- Offline benchmark with a real local OpenAI-compatible HTTP server and deterministic
  fault injection, plus repeat-run stability statistics.
- Package-data bundled scenarios for installed CLI use outside a checkout.

## Install

Python 3.10 or newer is required. The project was verified with Python 3.12.13.

```bash
cd toolpath-eval
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e ".[dev]"
```

Runtime dependencies: `pydantic`, `openai`, `datasets`, `huggingface-hub`, `psutil`,
and `pyyaml`. SQLite is part of the Python standard library.

Built wheels and sdists include `scenarios/core_ops.yaml` as package data. The installed
CLI resolves it through `importlib.resources`, so `toolpath-eval run --offline` works
outside a repository checkout.

## Quick start: zero downloads

```bash
.venv/bin/toolpath-eval run \
  --suite scenarios/core_ops.yaml \
  --offline \
  --out run_a.json

.venv/bin/toolpath-eval run \
  --suite scenarios/core_ops.yaml \
  --offline \
  --fault-profile degraded \
  --out run_b.json

.venv/bin/toolpath-eval diff run_a.json run_b.json
```

`--offline` replays scripted plans through the runner. It makes no network requests and
needs no model server. Use it to validate the harness, assertions, and report pipeline.

## Quick start: Ollama

```bash
ollama serve
ollama pull qwen3:8b

.venv/bin/toolpath-eval run \
  --suite scenarios/core_ops.yaml \
  --base-url http://localhost:11434/v1 \
  --model qwen3:8b \
  --out run_a.json
```

Ollama accepts any non-empty API key, so the default `local` value is used. To use an
endpoint that validates keys:

```bash
export OPENAI_API_KEY=your-local-key
```

Other common local base URLs:

| Runtime | Typical base URL |
| --- | --- |
| Ollama | `http://localhost:11434/v1` |
| MLX (`mlx_lm.server`) | `http://localhost:8080/v1` |
| llama.cpp (`llama-server`) | `http://localhost:8080/v1` |
| vLLM | `http://localhost:8000/v1` |

## CLI reference

### `run`

```bash
toolpath-eval run --suite scenarios/core_ops.yaml \
  --base-url http://localhost:11434/v1 --model qwen3:8b --out run.json
```

| Flag | Meaning |
| --- | --- |
| `--suite PATH` | YAML suite. Defaults to `scenarios/core_ops.yaml`. |
| `--dataset {bfcl,glaive}` | Load a Hugging Face dataset instead of YAML. |
| `--split NAME` | BFCL split, default `simple`. |
| `--limit N` | Run at most N scenarios. |
| `--base-url URL` | OpenAI-compatible base URL, required unless `--offline`. |
| `--model NAME` | Served model name, required unless `--offline`. |
| `--api-key KEY` | Defaults to `OPENAI_API_KEY`, then `local`. |
| `--out PATH` | Run report JSON, default `run.json`. |
| `--run-id ID` | Stable run identifier. |
| `--store PATH` | Persist trajectories to SQLite incrementally. |
| `--batch-size N` | SQLite flush batch size, default 32. |
| `--max-retries N` | Retries per model call, default 2. |
| `--request-timeout S` | Cap each model request in seconds. |
| `--min-free-ram-mb N` | RAM pre-flight and live guard threshold, default 1024. Use 0 to disable the RAM floor. |
| `--max-swap-percent N` | Abort when total swap usage reaches this percent, default 85. |
| `--max-swap-growth-mb N` | Abort when swap grows by this many MiB since run start, default 256. |
| `--redact-regex REGEX` | Additional report redaction pattern, repeatable. |
| `--offline` | Use the scripted mock model. |
| `--fault-profile {baseline,degraded}` | Offline fault injection profile. |
| `--no-streaming` | Disable Hugging Face streaming. |
| `--fail-on-failure` | Exit 1 when any scenario fails. |
| `--quiet` | Suppress per-task progress. |

Live runs check memory before every scenario, between scenarios, and around every model
call. If a guard trips, completed trajectories already written to the bounded SQLite
store are flushed, and the partial report is saved to `--out` before the command exits
with status code 3.

### Aborted runs

| Abort reason | Trigger |
| --- | --- |
| `LOW_AVAILABLE_RAM` | Available RAM is below `--min-free-ram-mb`, default 1024 MiB. |
| `SWAP_PRESSURE_HIGH` | Total swap usage reaches `--max-swap-percent`, default 85.0%. |
| `SWAP_GROWTH_EXCEEDED` | Swap grows by more than `--max-swap-growth-mb`, default 256 MiB, since the run started. |

Guard precedence is deterministic: low available RAM first, then high total swap, then
swap growth. A partial run report is still written with `aborted: true`,
`abort_reason`, completed trajectories, and guard statistics. The process exits with
status code 3, distinct from assertion failures (status 1 with `--fail-on-failure`) and
normal completion (status 0).

Unexpected harness errors, such as an invalid SQLite seed or an evaluator bug, are not
recorded as fake agent failures. They stop the suite with `internal_error`, keep the
completed trajectories, write the partial report, and exit with status code 2. This is
separate from model and endpoint failures, which still produce normal failed
trajectories.

`diff` and `inspect` show the abort or internal-error reason for any affected report.
Comparing against an aborted run reports `INCONCLUSIVE (aborted run)`; comparing an
internal harness error reports `INCONCLUSIVE (internal error)`.

### `diff`

```bash
toolpath-eval diff run_a.json run_b.json
toolpath-eval diff run_a.json run_b.json --out regression.md --fail-on-regression
```

The Markdown output compares pass rate, p95 latency, tokens per task, retries, and each
failure mode. It also lists task-level regressions and fixes. `--fail-on-regression`
returns exit code 1 when the verdict starts with `REGRESSION`.

Reports are compared only when their schema version, suite identity and content hash,
offline plan hash, run fingerprint, model identity, profile, scenario count, and
evaluation configuration match. Incompatible reports produce
`INCONCLUSIVE (incompatible reports)` with the specific mismatch reasons. Aborted runs
produce `INCONCLUSIVE (aborted run)`, and internal harness errors produce
`INCONCLUSIVE (internal error)`.

### `inspect`

```bash
toolpath-eval inspect run.json
toolpath-eval inspect run.json --task cfg-disable-debug
toolpath-eval inspect run.json --task cfg-disable-debug --json
```

The human-readable view shows every turn, tool call, raw and parsed arguments, tool
result, validation error, sandbox diff, state hash, and assertion outcome. For an
aborted or internally failed run, it also prints the reason. With `--json`, that notice
is written to `stderr` so `stdout` remains valid JSON for piping into other tools.

### `publish`

```bash
export HF_TOKEN=...
toolpath-eval publish \
  --run run_a.json \
  --repo-id your-user/toolpath-eval-results \
  --private
```

Publishing is an explicit command only. It is never triggered by `run`, `diff`,
`inspect`, or the benchmark. The command creates a dataset repository if needed and
uploads the report to `runs/<filename>` by default. Use `--public` to publish publicly.

## Offline benchmark

![Offline regression report](docs/regression_report.svg)

Generated by:

```bash
.venv/bin/python benchmarks/run_local_eval.py --offline
```

Latest artifact: `benchmarks/results.json`.

| Metric | Baseline | Fault-injected | Delta |
| --- | ---: | ---: | ---: |
| Pass rate | 100.0% (15/15) | 60.0% (9/15) | -40.0 pp |
| p50 latency | 10.0 ms | 10.4 ms | +4.0% |
| p95 latency | 27.7 ms | 175.9 ms | +535.1% |
| Tokens per task | 744 | 659 | -11.5% |
| Failures | 0 | 6 | +6 |
| Retries | 0 | 0 | +0 |
| Suite runtime | 0.215 s | 0.698 s | n/a |

The degraded run injects one fault per taxonomy mode: wrong final state, invalid tool
arguments, wrong tool selection, an identical call loop, a premature stop, and a
server timeout. Each mode appears exactly once in the failure table. All 30
trajectories were persisted to SQLite in four batches of eight, and the full benchmark
completed in about 1.0 second.

These are harness and mock-server numbers, not GPU inference numbers. They demonstrate
that the full OpenAI SDK path, sandbox, assertions, classifier, persistence, and diff
pipeline work offline. In offline mode token counts are estimated from text length; live
runs use server-reported usage when the endpoint returns it.

## Hugging Face datasets

Both adapters were verified against the current repository layouts in December 2026.
Streaming is the default.

### BFCL v3

Repository: `gorilla-llm/Berkeley-Function-Calling-Leaderboard`

The loader reads `BFCL_v3_<split>.json` as JSON Lines and joins it with
`possible_answer/BFCL_v3_<split>.json` in lockstep. BFCL's Python-style `dict` parameter
type is normalized to JSON Schema `object`. Ground-truth argument alternatives are
preserved as accepted-value lists.

```bash
.venv/bin/toolpath-eval run \
  --dataset bfcl --split simple --limit 25 \
  --base-url http://localhost:11434/v1 --model qwen3:8b \
  --out bfcl_simple.json
```

Available splits include `simple`, `multiple`, `parallel`, `parallel_multiple`,
`multi_turn_base`, `sql`, `java`, and `javascript`. Splits without a ground-truth file,
such as `irrelevance` and `rest`, load without expected calls; irrelevance splits add a
zero tool-call cap. Use `--limit` for quick checks.

### Glaive Function Calling v2

Repository: `glaiveai/glaive-function-calling-v2`

The repository contains one large JSON array file, `glaive-function-calling-v2.json`.
The loader extracts tool definitions from the system message and parses the
`<functioncall>` / `FUNCTION RESPONSE` chat format. Glaive writes arguments as a
single-quoted JSON string inside a double-quoted object; the parser handles that
non-standard form.

```bash
.venv/bin/toolpath-eval run \
  --dataset glaive --limit 50 \
  --base-url http://localhost:11434/v1 --model qwen3:8b \
  --out glaive.json
```

Because the source is a single 271 MB JSON array, always set `--limit` for a focused
run. `streaming=True` is still passed to `datasets`; streaming behavior for a single
array file depends on the dataset backend.

Python API:

```python
from toolpath_eval.loaders import load_bfcl, load_glaive

bfcl = load_bfcl(split="simple", limit=10, streaming=True)
glaive = load_glaive(limit=10, streaming=True)
```

## Scenario format

```yaml
suite_id: core-ops
name: Core operations
system: |
  You are a careful tool-using operations agent.
default_tools: [list_files, read_file, write_file, sqlite_query, sqlite_execute, http_request]

scenarios:
  - id: cfg-disable-debug
    name: Disable debug mode
    tools: [read_file, write_file]
    prompt: In app/config.py disable debug mode and set the port to 8080.
    sandbox:
      files:
        app/config.py: |
          DEBUG = True
          PORT = 8000
    expect:
      tools_called: [read_file, write_file]
      call_order: [read_file, write_file]
      no_loop: 3
      state:
        files:
          app/config.py: |
            DEBUG = False
            PORT = 8080
    mock_turns:
      - - tool: read_file
          args: {path: app/config.py}
        - tool: write_file
          args:
            path: app/config.py
            content: |
              DEBUG = False
              PORT = 8080
        - content: Updated app/config.py.
```

`mock_turns` is used only by offline replay. Live runs ignore it. A scenario may define
one `prompt` or a list of `prompts` for multi-turn execution. `mock_turns` must align
one-to-one with user turns.

Supported sandbox configuration:

```yaml
sandbox:
  files:
    app/config.py: |
      DEBUG = True
  sqlite:
    app.db:
      - CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT)
      - INSERT INTO users (name) VALUES ('Ada')
  http_routes:
    - method: GET
      path: /flaky
      responses:
        - {status: 500, body: {error: temporary}}
        - {status: 200, body: {status: ok}}
```

Built-in tools: `list_files`, `read_file`, `write_file`, `delete_file`, `move_file`,
`sqlite_query`, `sqlite_execute`, and `http_request`. External tools declared by dataset
adapters are validated against their JSON Schema and return a deterministic stub result.

## Assertion API

All assertions are pure functions. They do not call a model and are safe to use in CI.

```python
from toolpath_eval.assertions import (
    assert_tool_called,
    assert_call_order,
    assert_no_loop,
    assert_pydantic_output,
    assert_state_matches,
    evaluate,
)
```

| Function | Behavior |
| --- | --- |
| `assert_tool_called(trajectory, name, min_times=1)` | Requires at least N calls to a tool. |
| `assert_call_order(trajectory, expected)` | Checks that `expected` appears as an ordered subsequence. Extra calls are allowed unless you also constrain them. |
| `assert_max_tool_calls(trajectory, maximum)` | Caps the total number of tool calls. BFCL irrelevance splits use a cap of zero. |
| `assert_no_loop(trajectory, max_repeats=3)` | Fails on three consecutive identical calls, or on repeated 2-3 call cycles with at least three calls. |
| `assert_pydantic_output(trajectory, schema)` | Parses the final assistant message, optionally strips a Markdown code fence, and validates it against a Pydantic model or a practical JSON Schema subset. |
| `assert_state_matches(sandbox, expected)` | Compares exact file content, substring content, required-fragment sets, line limits, absent files, SQLite query rows, and HTTP call counts and paths. |
| `assert_tool_arguments(trajectory, expected_calls)` | Matches dataset ground truth in order, including accepted-value alternatives and optional arguments. |
| `evaluate(scenario, trajectory, sandbox)` | Runs the scenario's expected checks and returns an `EvaluationResult`. |

Example:

```python
from toolpath_eval.memory import BoundedTrajectoryStore
from toolpath_eval.mockllm import ScriptedBackend
from toolpath_eval.loaders import load_suite
from toolpath_eval.runner import run_suite_with_status

suite = load_suite("scenarios/core_ops.yaml")
backend = ScriptedBackend(suite)
with BoundedTrajectoryStore("runs.sqlite3", batch_size=8) as store:
    outcome = run_suite_with_status(
        suite.scenarios, backend, "mock", "example-run", store=store
    )
    if outcome.aborted:
        print("partial run:", outcome.abort_reason)
    if outcome.internal_error:
        print("harness error:", outcome.internal_error)
```

`run_suite_with_status` creates a fresh sandbox per scenario, runs the trajectory,
evaluates it, and closes the sandbox before moving on. Completed trajectories are
persisted incrementally. The older `run_suite` list-returning wrapper remains available
and emits `RunAbortedWarning` or `RunInternalErrorWarning` when it returns partial
results.

### Failure precedence

Every failed trajectory receives exactly one mode. The first matching rule wins:

1. `TIMEOUT`
2. `SCHEMA_VALIDATION_ERROR`
3. `INFINITE_LOOP`
4. `PREMATURE_STOP`
5. `WRONG_TOOL_SELECTED`
6. `SANDBOX_STATE_MISMATCH`

Unexpected runner errors are reported as `PREMATURE_STOP` with the original error in
`failure_detail`.

## Failure taxonomy

| Failure mode | Meaning |
| --- | --- |
| `SCHEMA_VALIDATION_ERROR` | Tool arguments or final structured output failed Pydantic validation. |
| `WRONG_TOOL_SELECTED` | Wrong tool, skipped required tool, out-of-order calls, or incorrect argument values. |
| `INFINITE_LOOP` | Identical tool and argument cycle repeated without progress. |
| `PREMATURE_STOP` | Agent stopped before required work, or hit the step limit. |
| `SANDBOX_STATE_MISMATCH` | Final files, SQLite rows, or HTTP calls did not match the specification. |
| `TIMEOUT` | The scenario exceeded its wall-clock deadline. |

## Memory safety

The suite runner applies five guardrails:

1. `MemoryGuard` checks `psutil.virtual_memory().available`, total swap ratio, and swap
   growth since run start. The defaults are 1024 MiB free RAM, 85% total swap, and
   256 MiB of swap growth. Live runs check before every scenario, between scenarios,
   and before and after every model call.
2. `preflight` rejects a suite before it starts when free RAM is below the threshold.
   The CLI exits with status 3 and saves partial results when the live guard trips.
   Abort reasons are `LOW_AVAILABLE_RAM`, `SWAP_PRESSURE_HIGH`, and
   `SWAP_GROWTH_EXCEEDED`. Reports store `aborted`, `abort_reason`, and guard stats.
3. Hugging Face datasets are requested with `streaming=True` by default, so a split is
   not loaded into RAM.
4. `BoundedTrajectoryStore` buffers at most `batch_size` trajectories, commits with
   `executemany`, and calls `gc.collect()` after each flush. SQLite uses WAL mode.
   Completed trajectories are flushed to SQLite before an aborted run returns, and the
   partial report is written to `--out`.
5. Each sandbox owns a temporary directory and closes its SQLite connections. The
   directory is removed when the sandbox exits.

`tests/test_memory_leaks.py` runs 30 trajectories after a five-run warm-up and asserts:

- tracemalloc growth below 512 KiB.
- RSS growth below 64 MiB.
- all 35 trajectories persisted.
- bounded batch flushing.

`tests/test_memory_guard.py` mocks `psutil` counters to assert every abort reason,
per-turn stopping, clean between-scenario stopping, partial SQLite persistence, warning
behavior from the compatibility wrapper, internal-error isolation, and CLI reporting
through `run`, `diff`, and `inspect`. Both tests use the deterministic scripted backend,
so they run without a server.

## Trajectory record

Each trajectory includes:

- `task_id`, `run_id`, model, base URL, profile, start time, duration.
- Full message history and per-turn records.
- Tool calls with `raw_arguments`, parsed `arguments`, parse errors, schema errors,
  result, error flag, and per-call latency.
- Prompt/completion/total tokens, tokens per second, retries, and whether usage was
  estimated.
- Initial and final state SHA-256, sandbox diff, stop reason, timeout flag.
- Pass/fail, failure mode, failure detail, and every assertion result.

Run reports add schema version, suite content hash, offline plan hash, run fingerprint,
sanitized report hash, pass rate, p50/p95/mean latency, tokens per task, failure counts,
environment versions, suite metadata, and memory guard status (`aborted`,
`abort_reason`, and guard stats).

Stored reports carry a `report_hash` computed after sanitization. `load_report` verifies
it and raises `ReportIntegrityError` when the content changed after saving. The hash
excludes the hash field itself, and reports without one are treated as legacy and loaded
without verification. This detects accidental or unreviewed edits; it is not a signature
or tamper-proof attestation.

Persisted reports sanitize endpoint identifiers before writing. URL credentials, query
strings, fragments, token-like path segments, absolute local paths, and nested secrets
are removed. Scheme, host, port, path, suite id, safe suite basename, normal text, and
public URLs are retained.

Secret redaction uses a key-aware assignment rule for explicitly sensitive keys
(`password`, `token`, `api_key`, `client_secret`, `authorization`, and similar), so short
values such as `password=hunter2` and `token=abc123` are redacted. Quoted, escaped, and
nested serialized JSON are sanitized by key rather than by entropy. Raw tool arguments,
tool outputs, parse and schema errors, and sandbox diff keys and contents are sanitized
at the model boundary.

Additional layers:

- Provider patterns for GitHub, AWS, Slack, Google, JWT, Stripe, OpenAI, Anthropic, and
  Bearer/Basic authorization values.
- Percent-encoded token detection, with the encoded token redacted as a whole.
- Base64 entropy detection (`>= 4.5` bits per character) modeled on detect-secrets,
  with allowlists for hex digests, UUIDs, semantic versions, placeholders, and literal
  booleans so normal configuration values are not redacted.
- A synthetic corpus in `tests/test_secret_corpus.py` measures false positives and
  false negatives. This build measures 0/0 on 25 positive and 23 negative cases. That is
  a regression baseline, not a claim of complete detection.

Add organization-specific formats with `--redact-regex` or
`set_extra_secret_patterns()`; both extend the defaults instead of replacing them.

## Verification

```bash
.venv/bin/ruff check src benchmarks tests
.venv/bin/mypy src/toolpath_eval
.venv/bin/pip check
.venv/bin/pytest -v
.venv/bin/python benchmarks/run_local_eval.py --offline
.venv/bin/python benchmarks/repeat_eval.py --repeat 5
actionlint .github/workflows/ci.yml
```

Observed in this build:

- `ruff check`: all checks passed.
- `mypy`: no issues in 11 source files.
- `pip check`: no broken requirements.
- `pytest`: 175 passed in about 4.5 seconds on Python 3.12.13.
- Coverage: 90.86% total, above the 85% gate.
- Offline benchmark: 30 trajectories in about 1.0 second.
- Repeat benchmark: median pass rate and per-task consistency reported separately for
  baseline and fault-injected runs.

Tests use a threaded local OpenAI-compatible HTTP server on an ephemeral port. They do
not require network access, a GPU, or an API key. Stop criteria are deterministic; the
offline timeout fault uses a 0.6 second server delay against a 0.5 second request
timeout.

## Live repeat evaluation

Offline repeats remain the default. Live repeats use the same
`benchmarks/run_local_eval.py` live path and an OpenAI-compatible endpoint:

```bash
export OPENAI_API_KEY=...   # optional for local endpoints that ignore keys

.venv/bin/python benchmarks/repeat_eval.py \
  --live \
  --base-url http://localhost:11434/v1 \
  --model qwen3:8b \
  --repeat 3 \
  --request-timeout 30 \
  --keep-runs \
  --out benchmarks/repeat_live_results.json
```

`--api-key` is accepted as a convenience, but the value is forwarded to the child
process through `OPENAI_API_KEY` and is never written to reports or printed. Prefer the
environment variable.

`--keep-runs` retains every completed individual report in
`<out-stem>_runs/` and records that directory and its files under
`retained_reports` in the aggregate. Existing retention directories are refused rather
than overwritten. Without `--keep-runs`, temporary per-run files are removed as before.
Completed reports from earlier repeats remain on disk if a later repeat fails.

Each repeat is a complete live evaluation. Repeat identity requires a valid per-report
`report_hash`, `suite_id`, `suite_hash`, `offline_plan_hash`, model, sanitized endpoint,
and identical evaluation configuration, including retry, timeout, and memory-guard
settings. Report hashes themselves are not compared across repeats because run timestamps
and durations differ.

The live output includes:

- pass rate per repeat, with mean and median
- per-task success frequency and outcome consistency
- run p50/p95 latency, plus mean/median task, model, and harness latency
- token usage and tokens per task, with `available: false` when usage is missing
- retry counts, tool-call counts, and failure-mode distribution
- task-set stability, including missing, duplicated, and changed tasks

Live results are model measurements, not official benchmark scores. Offline repeat
statistics remain deterministic scripted replay results.

## Project layout

```text
toolpath-eval/
├── .github/
│   └── workflows/
│       └── ci.yml
├── pyproject.toml
├── MANIFEST.in
├── README.md
├── LICENSE
├── .gitignore
├── docs/
│   ├── architecture.svg
│   └── regression_report.svg
├── scenarios/
│   ├── core_ops.yaml
│   └── extended_ops.yaml
├── src/toolpath_eval/
│   ├── __init__.py
│   ├── assertions.py
│   ├── cli.py
│   ├── fingerprint.py
│   ├── py.typed
│   ├── loaders.py
│   ├── memory.py
│   ├── mockllm.py
│   ├── reporter.py
│   ├── runner.py
│   ├── sanitize.py
│   ├── sandbox.py
│   └── scenarios/
│       ├── core_ops.yaml
│       └── extended_ops.yaml
├── benchmarks/
│   ├── repeat_eval.py
│   ├── run_local_eval.py
│   └── results.json
└── tests/
    ├── conftest.py
    ├── test_assertions.py
    ├── test_cli_diff.py
    ├── test_extended_scenarios.py
    ├── test_fingerprint.py
    ├── test_loaders.py
    ├── test_memory_guard.py
    ├── test_memory_leaks.py
    ├── test_parallel_tools.py
    ├── test_repeat_eval.py
    ├── test_report_integrity.py
    ├── test_sanitize.py
    ├── test_secret_corpus.py
    └── test_sandbox.py
```

## Design notes and limitations

- Determinism is enforced in the sandbox, not in the model. Requests use temperature 0,
  but local servers can still vary with quantization, sampling defaults, and context
  handling. Re-run a failing task with `inspect` to see the exact trajectory.
- The sandbox HTTP layer is an in-process router. It is deterministic and records every
  call, but it is not a general HTTP proxy.
- Dataset scenarios use stub results for external functions. Argument validity and tool
  selection are asserted; remote side effects are not executed.
- `assert_pydantic_output` supports a practical JSON Schema subset: object properties,
  required fields, arrays, nested objects, enums as primitive types, and scalar types.
  Use a real Pydantic model for richer validation.
- State expectations are declarative. SQLite checks run against the live sandbox at
  evaluation time. SQLite tool calls are intentionally restricted: read queries use
  read-only connections, and writes cannot use `ATTACH`, `DETACH`, mutating pragmas, or
  external file operations. Seed schemas through the scenario configuration instead.
- Report sanitization uses key-aware assignments, known token patterns, configurable
  custom regexes, serialized-JSON traversal, high-entropy token detection, local path
  prefixes, nested traversal, and serialization boundaries. It cannot guarantee
  detection of every arbitrary secret format embedded in prose without an
  organization-specific pattern.
- Stored report hashes detect accidental or unreviewed edits. They are not signatures,
  tamper-proof attestations, or proof of origin. Legacy reports without a hash load
  without verification.
- Compatibility compares every evaluation config key by default. Only explicitly
  classified metadata is excluded. The benchmark-only compatibility renderer is private
  and is not reachable through ordinary CLI `diff`.
- CI runs actionlint on the workflow, then Ruff, mypy, `pip check`, pytest with an 85%
  coverage gate, wheel and sdist builds, and an installed-wheel offline smoke test
  across Python 3.10 to 3.13.
- `benchmarks/repeat_eval.py` repeats deterministic offline scripted executions through
  the local mock server by default. With `--live`, it repeats live-model evaluations
  through an OpenAI-compatible endpoint and aggregates model variance. Both modes verify
  each report's sanitized report hash and suite identity, then reject repeats that used
  different suite content, plans, models, endpoints, or evaluation configuration.
  Offline `baseline`/`degraded` reports and live reports must carry
  `report_hash`, `suite_id`, `suite_hash`, and `offline_plan_hash`; repeat-result files
  from older builds that lack these fields are rejected and must be regenerated.
  Report files loaded directly by `load_report()` remain legacy-compatible when they
  omit `report_hash`. A task is consistent only when it appears exactly once in every
  repeat and every observation has the same pass/fail outcome; missing or duplicated
  tasks make the repeat inconsistent. Live statistics are model measurements, not
  official benchmark scores. Extended scenarios cover prompt injection, tool avoidance,
  ambiguity, user correction, and idempotency; parallel tool-call execution is covered
  by a focused runner test.
- Offline token counts are estimates. Live counts prefer the endpoint's `usage` object.
- `publish` is intentionally manual. Nothing in the framework uploads artifacts on its
  own.

## License

Apache-2.0. See `pyproject.toml`.
