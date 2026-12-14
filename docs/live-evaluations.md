# Live Model Evaluation Notes

Persistent project memory for genuine live-model evaluations. Raw reports are evidence;
this file records context and findings that are not obvious from the JSON alone.

## 2026-12-14 — Qwen3:8b, six scenarios, three repeats

| Item | Value |
| --- | --- |
| Repository | `varadaraj772/toolpath-eval` |
| Commit | `195dd7176281df4e67d02ea58ccc5b20d27349be` |
| Model | `qwen3:8b` (`500a1f067a9f`, 5.2 GB, Q4_K_M) |
| Backend | Ollama OpenAI-compatible API, version `0.40.21` |
| Endpoint | `http://localhost:11434/v1` |
| Hardware | Apple M5 Pro, 24 GiB, macOS 26.7.3 |
| Python / SDK | Python 3.12.13, openai 3.66.0 |
| Model context | 40,960 tokens |
| Model capabilities | completion, tools, thinking (thinking default enabled) |
| Temperature | backend fixed `0.0` |
| Repeats | 3 |
| Scenarios | 6 (`cfg-disable-debug`, `sqlite-add-column`, `sqlite-active-users`, `api-health-triage`, `missing-file-recovery`, `log-rotate`) |
| Request timeout | 30 s |
| Max retries | 2 |
| Usage source | provider-reported (`usage_estimated=false`) |

### Commands

Official requested run:

```bash
.venv/bin/python benchmarks/repeat_eval.py \
  --live \
  --base-url http://localhost:11434/v1 \
  --model qwen3:8b \
  --repeat 3 \
  --limit 6 \
  --request-timeout 30 \
  --max-retries 2 \
  --out benchmarks/qwen3_8b_repeat3.json
```

The repeat CLI deletes its per-run temporary reports after aggregation. To retain the
individual trajectories, a second diagnostic sweep with identical settings was run with
a non-deleting `TemporaryDirectory` wrapper and copied to:

```text
benchmarks/qwen3_8b_repeat3_evidence.json
benchmarks/qwen3_8b_repeat3_runs/run-1.json
benchmarks/qwen3_8b_repeat3_runs/run-2.json
benchmarks/qwen3_8b_repeat3_runs/run-3.json
```

The second sweep is a diagnostic replicate, not the official aggregate. It is included
to inspect tool calls, argument errors, timeouts, and sandbox state. Its differing scores
illustrate live-model variance.

Historical single run (not overwritten):

```text
benchmarks/live_qwen3_8b_2026-12-14_run1.json
```

### Aggregate results

Official three-repeat aggregate:

```text
pass rates: 2/6 (33.33%), 2/6 (33.33%), 1/6 (16.67%)
mean 27.78%, median 33.33%, min 16.67%, max 33.33%
task set stable: true
all tasks consistent: false
failures: WRONG_TOOL_SELECTED 6, TIMEOUT 4, SANDBOX_STATE_MISMATCH 3
retries: 0 in every repeat
tool calls: 16 per repeat
```

Diagnostic three-repeat replicate:

```text
pass rates: 2/6 (33.33%), 1/6 (16.67%), 1/6 (16.67%)
mean 22.22%, median 16.67%, min 16.67%, max 33.33%
task set stable: true
all tasks consistent: false
failures: WRONG_TOOL_SELECTED 6, TIMEOUT 5, SANDBOX_STATE_MISMATCH 3
```

### Per-task outcomes

Official three-repeat per-task success:

| Task | Passes / 3 | Success |
| --- | ---: | ---: |
| `cfg-disable-debug` | 3 | 100.00% |
| `sqlite-active-users` | 2 | 66.67% |
| `sqlite-add-column` | 0 | 0.00% |
| `api-health-triage` | 0 | 0.00% |
| `missing-file-recovery` | 0 | 0.00% |
| `log-rotate` | 0 | 0.00% |

Diagnostic per-task success:

| Task | Passes / 3 | Success |
| --- | ---: | ---: |
| `cfg-disable-debug` | 3 | 100.00% |
| `sqlite-active-users` | 1 | 33.33% |
| `sqlite-add-column` | 0 | 0.00% |
| `api-health-triage` | 0 | 0.00% |
| `missing-file-recovery` | 0 | 0.00% |
| `log-rotate` | 0 | 0.00% |

### Failure patterns from the diagnostic trajectories

- `cfg-disable-debug`: stable pass. Correct `read_file` then `write_file`; final filesystem
  content and call order matched.
- `sqlite-add-column`: failed all repeats with `WRONG_TOOL_SELECTED`. The model issued
  `ALTER TABLE` and `UPDATE` correctly but skipped the expected `sqlite_query`
  (`PRAGMA table_info`) first. Final SQLite state matched; only `call_order` failed.
- `sqlite-active-users`: one pass, two timeouts in the diagnostic sweep. The model first
  queried a nonexistent `is_active` column, received a sandbox error, recovered by
  inspecting `PRAGMA table_info`, and issued the correct `active` query. In the timeout
  runs the three query results were present but the model did not produce final JSON
  before the 30 s deadline. This is both a recoverable tool error and insufficient time
  for completion.
- `api-health-triage`: all repeats reached `SANDBOX_STATE_MISMATCH`. It made the two
  HTTP requests and wrote an `incident.md` with a semantically valid cache diagnosis,
  but not the exact string expected by the scenario. No parse/schema/tool error.
- `missing-file-recovery`: all repeats timed out. The model listed the root, listed
  `src`, read `src/util.py`, but did not write the docstring before the deadline. It did
  not first attempt the expected nonexistent `src/utils.py`; the assertion's call order
  requires that wrong-path read. Final state was unchanged.
- `log-rotate`: all repeats failed `WRONG_TOOL_SELECTED` by deleting the two rotated
  logs without first calling `list_files`. Final filesystem state was correct.

No tool-argument parse or Pydantic schema errors occurred in these trajectories. No
infinite loops were reported. Tool-call counts were stable at 16 per repeat.

### Failure triage outcome

| Failure | Evidence | Classification | Action |
| --- | --- | --- | --- |
| `sqlite-add-column` | ALTER/UPDATE succeeded; expected PRAGMA query skipped; final state correct | Model workflow deviation against a strict procedural assertion | No scenario/assertion change; preserve intended inspection requirement |
| `log-rotate` | Deleted both named logs; expected `list_files` skipped; final state correct | Model workflow deviation against a strict procedural assertion | No scenario/assertion change; preserve intended inspection requirement |
| `api-health-triage` | Correct HTTP calls and semantically valid diagnosis; exact expected string differed | Over-specific exact-content assertion, not a tool/argument failure | Documented for separate assertion review; no benchmark change in this task |
| `missing-file-recovery` | Listed and read `src/util.py`; no write; request timed out at 30 s; no retry because budget was exhausted | Model latency/deadline exhaustion; scenario also expects a wrong-path read that the model skipped | Preserve failure; timeout budget and assertion are separate experiments |
| `sqlite-active-users` | Wrong `is_active` query, recovered via PRAGMA and correct query; final JSON absent in timeout runs | Recoverable model error plus model latency/deadline exhaustion | Preserve failure; no harness defect |
| `cfg-disable-debug` | Correct read/write, order, and final state in every repeat | Stable positive control | No change |

The framework correctly recorded `APITimeoutError` for the deadline-exhausted model requests, retained zero retries when the remaining budget was insufficient, and stopped at approximately 30.004 s. The harness latency was below 1 ms in every aggregate, so the observed task failures were not harness overhead.

No execution, tool-call parsing, sandbox-state, assertion-classification, report-hash, or identity defect was demonstrated by these six scenarios. The concrete framework/tooling issue found is evidence retention: the repeat CLI removed per-run reports after aggregation. This was subsequently fixed with `--keep-runs`, documented in the remediation section below.


### Runtime and tokens

Official aggregate:

```text
run p50 mean/median: 26,259.17 / 26,582.05 ms
run p95 mean/median: 29,845.37 / 29,806.03 ms
task duration mean/median/p50/p95: 23,516.99 / 26,349.73 / 26,349.73 / 30,004.59 ms
LLM latency mean/median/p50/p95: 21,662.23 / 24,631.36 / 24,631.36 / 28,997.97 ms
harness latency mean/median: 0.56 / 0.57 ms
total tokens mean/median: 12,477.00 / 12,758
prompt tokens mean: 5,743; completion tokens mean: 6,734
tokens/task mean/median: 2,079.50 / 2,126.33
retries: 0
```

Timeout durations cluster at `30,004.4–30,004.7 ms`, so deadline enforcement caps
wall-clock execution at approximately the configured 30 s plus small harness overhead.

### Comparison with historical run

Historical single run: 2/6 passed (33.33%), 3 retries, p95 36,770.54 ms. Its
`missing-file-recovery` reached 35,055.6 ms and retried after only 2.22 s remained.

The new runs have zero retries and timeout durations at approximately 30.004 s. The
deadline overshoot is gone: retries are no longer started when the remaining budget is
too small. This is a deadline-enforcement fix, not evidence of model improvement.
Pass rates remain low and vary (official 33.33/33.33/16.67; diagnostic
33.33/16.67/16.67). The sample is too small for a statistical improvement claim.

The historical report remains unchanged.

### 2026-12-14 remediation

Two evidence-backed corrections were implemented after this evaluation in commit
`4318888` (pushed to `origin/main`):

- `benchmarks/repeat_eval.py` now supports `--keep-runs`. Completed per-repeat reports are
  written to `<out-stem>_runs/`, the aggregate lists them under `retained_reports`, and an
  existing retention directory is refused. Prior completed reports survive a later repeat
  failure. Temp cleanup is unchanged when the option is absent.
- `api-health-triage` now uses `files_contain_all` plus a one-line limit instead of exact
  wording. The required facts are `cache`, `850`, `12`, and `errors`; HTTP route/count
  and tool-order expectations are unchanged. This fixes an assertion that rejected a
  semantically valid diagnosis. The model output was one line and contained every fact.
  The report’s `final_content` includes explanatory prose and a Markdown code fence, but
  the actual sandbox file (`sandbox_diff.files_added["incident.md"]`) is the one-line
  diagnosis; assertions correctly evaluate the file, not the assistant’s formatted
  message.

A focused live rerun of only `api-health-triage` was performed with the new assertion.
The first attempt aborted on `SWAP_GROWTH_EXCEEDED` before running a scenario because
Ollama loaded the model after the guard baseline. After a warm-up request, a second run
passed 1/1 with a valid report hash:

```text
benchmarks/qwen3_8b_api_assertion_fix_run1.json   (aborted guard evidence)
benchmarks/qwen3_8b_api_assertion_fix_run2.json   (1/1 PASS)
```

This is a single affected-scenario check, not a replacement for the historical
three-repeat aggregate. The premise of the original six-scenario pass rates remains
unchanged. The new assertion was also covered by unit tests for required fragments,
case-insensitive matching, line limits, and scenario loading.

### Post-correction three-repeat attempt

The official post-correction command was run:

```bash
.venv/bin/python benchmarks/repeat_eval.py \
  --live \
  --base-url http://localhost:11434/v1 \
  --model qwen3:8b \
  --repeat 3 \
  --limit 6 \
  --request-timeout 30 \
  --max-retries 2 \
  --keep-runs \
  --out benchmarks/qwen3_8b_repeat3_post_assertion_fix.json
```

The command exited 0, but the environment could not complete all three repeats:

```text
run 1: 1/2 completed, aborted: SWAP_GROWTH_EXCEEDED
run 2: 2/6 completed and passed, complete
run 3: 1/3 completed, aborted: SWAP_PRESSURE_HIGH
```

The host had approximately 3.1 GB available RAM and 89.6% swap usage during this attempt.
The default memory guards were not disabled or weakened, and the 30 s deadline, retry
limit, model, temperature, and thinking configuration were unchanged. These are
environmental aborts, not model scores.

The first aggregate written by the pre-abort-aware code reported pass rates
`50.0% / 33.33% / 33.33%` with mean `38.89%`; that aggregate did not identify the
completed/partial repeats and must not be treated as a completed evaluation.

The abort-aware aggregation fix is included in the follow-up source commit. Regenerating
the aggregate from the retained reports produces:

```text
complete: false
completed_repeat_count: 1
aborted_repeats: [1, 3]
internal_error_repeats: []
pass_rate values: [50.0, 33.33, 33.33]
```

Artifacts kept for this attempt:

```text
benchmarks/qwen3_8b_repeat3_post_assertion_fix.json
benchmarks/qwen3_8b_repeat3_post_assertion_fix_runs/run-1.json
benchmarks/qwen3_8b_repeat3_post_assertion_fix_runs/run-2.json
benchmarks/qwen3_8b_repeat3_post_assertion_fix_runs/run-3.json
benchmarks/qwen3_8b_repeat3_post_assertion_fix_partial_reaggregated.json
```

No full post-correction score exists yet.

### Known limitations and next steps

- The repeat CLI now can retain raw reports via `--keep-runs`; future repeat runs should
  use it. The existing official aggregate was created before this option and cannot
  recover its deleted per-run files.
- The 30 s scenario deadline is the dominant failure pressure for Qwen3:8b with thinking
  enabled. Raising it or reducing thinking would test reliability separately from speed,
  but must be a reviewed experiment, not a silent change.
- `sqlite-add-column` and `log-rotate` are strict call-order scenarios: final state is
  correct but the model skips an expected inspection step. Their intended procedural
  requirements were preserved; do not relax them without a separate benchmark decision.
- `missing-file-recovery` presupposes a wrong initial path but the model found the correct
  file directly; the scenario's call order and 30 s deadline interact. This remains an
  unresolved benchmark-design question.
- Three repeats are not statistically meaningful. Treat these as diagnostic reliability
  evidence for this model/runtime configuration only.
