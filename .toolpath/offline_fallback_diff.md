## Toolpath regression report

**Baseline:** `offline-baseline` on `toolpath-mock` (15/15 passed)
**Candidate:** `offline-fallback-degraded` on `scripted-mock` (9/15 passed)
**Verdict:** REGRESSION

| Metric | Baseline | Candidate | Delta |
| --- | ---: | ---: | ---: |
| Pass rate | 100.0% (15/15) | 60.0% (9/15) | -40.0 pp |
| p95 latency | 27.7 ms | 182.0 ms | +557.0% |
| Tokens / task | 744 | 659 | -11.5% |
| Failures | 0 | 6 | +6 |
| Retries | 0 | 0 | +0 |

### Failure mode deltas

| Failure mode | Baseline | Candidate | Delta |
| --- | ---: | ---: | ---: |
| `SCHEMA_VALIDATION_ERROR` | 0 | 1 | +1 |
| `WRONG_TOOL_SELECTED` | 0 | 1 | +1 |
| `INFINITE_LOOP` | 0 | 1 | +1 |
| `PREMATURE_STOP` | 0 | 1 | +1 |
| `SANDBOX_STATE_MISMATCH` | 0 | 1 | +1 |
| `TIMEOUT` | 0 | 1 | +1 |

### Task transitions

Newly failing:
- `api-health-triage`
- `cfg-disable-debug`
- `http-ticket-create`
- `log-rotate`
- `missing-file-recovery`
- `sqlite-add-column`
