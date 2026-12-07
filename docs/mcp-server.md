# MCP server and CLI for agents

`transformers-ci-mcp` exposes the dashboard's CI results to coding agents as MCP
tools, so an agent gets from a pytest node id to the actual failure in one call
instead of reverse-engineering Grafana, Tempo and span attributes.

It is a thin, read-only client: every tool is an anonymous GET against the same
public endpoints the dashboard pages use. It holds no credentials. The write
actions the dashboard offers (rerun failed tests, ask Serge to fix a test, file
an issue) accept browser sessions only, by design, and are not exposed.

## Install

```bash
pip install 'transformers-ci[mcp] @ git+https://github.com/huggingface/transformers-ci'
```

Claude Code:

```bash
claude mcp add transformers-ci -- transformers-ci-mcp
```

Any other MCP client: run `transformers-ci-mcp` over stdio. `--url` (or
`TCI_DASHBOARD_URL`) points it at another exporter, e.g. a local one; the server
names the dashboard it uses in its instructions. Every dashboard request gives
up after `--timeout` / `TCI_DASHBOARD_TIMEOUT` seconds (45) with an error that
says to retry: a cold test history search takes ~15-30 s, and the dashboard
caches it once built.

## CLI

Agents with a shell can skip MCP: `tci` is the same client, JSON on stdout,
errors on stderr with exit 1, and it needs no extra. Full guide: [tci.md](tci.md).

```bash
tci failure tests/models/x/test_modeling_x.py::XTest::test_y --run 47598193027
tci history tests/models/x/test_modeling_x.py::XTest::test_y --days 7 | jq .output_periods
tci run 47598193027 --job run_models_gpu
tci pr 51736
tci health --model llama --sticky
tci --help        # every command
```

## Tools

The key is the pytest node id, exactly as pytest prints it.

| Tool | Answers |
|------|---------|
| `test_failure(test_nodeid, run_id \| trace_id)` | The failure: exception type, full message, the traceback's last `max_chars` (default 2000) characters, actual/expected when the message is an `assertEqual` / `assert ==` / tensor-mismatch shape (rebuilt in full from unittest's diff when it elided them), environment (commit, Python, runner, GPU) and the device with its Expectations key, `expectations_key: ["cuda", [8, 6]]` / `expectations_key_python: '("cuda", (8, 6))'` on A10G. With neither id, the latest failing run of the last 7 days (`resolved_from` says so) |
| `test_history(test_nodeid, days, scope)` | Every recent execution of the test (`scope`: all runs, `main` only, or `prs` only): outcome, run, trace, branch/PR, job, device, failure message and parsed actual/expected. `output_periods` groups failing runs by actual output with first/last seen and devices (one period = steady drift, several = flaky or drifting); `last_passed_at` / `last_failed_at` bound a regression |
| `run_failures(run_id, job)` | The failing tests of one run |
| `pr_ci_status(pr)` | A PR's CPU PR-CI and Nvidia run-slow lanes: jobs and failing tests |
| `pr_merge_queue_history(pr, test_nodeids)` | Whether those tests also fail for other PRs in the merge queue |
| `pr_rerun_status`, `pr_labels`, `pr_diff`, `pr_review_comments` | What the PR CI view and patch view show |
| `project_health(...)` | Tests failing on main (Fix failures page), worst first, with claims and probable fixes |
| `project_health_trend`, `project_health_events` | Daily failure rate per lane; model additions and torch/python bumps |
| `test_related_threads`, `test_fix_candidates` | Related issues/PRs; probable fix PR and Serge's fix PRs |
| `branch_runs`, `mic_failures` | Recent main/branch runs; model integration contract failures |

## Limits, stated rather than hidden

- History comes from Tempo, which keeps 90 days (`days` <= 90). A first search
  past ~14 days takes a minute or more and may need a retry; it is cached after.
- A skipped test is exported exactly like a pass, so a passing row that ran
  under a tenth of the test's typical real run time carries `may_be_skipped`
  (counted in the top-level `may_be_skipped`), and it never counts as
  `last_passed_at`.
- `distinct_messages` compares messages literally: output that embeds pids,
  addresses or timings counts as different every run.
- The torch version is not recorded in traces, so it is not returned.
- Anything cut says so: `truncated`, `matched_rows` vs `returned_rows`,
  `hidden_cleared_rows`, `incomplete`.
- Tracebacks, diffs, comments and issue text are written by arbitrary GitHub
  users; the server's instructions tell agents to treat them as data.

- Installing `[mcp]` installs every console script of the package; the ones
  that need another extra (`integration-failure-triage`, `assign-reviewers`,
  `docs-check`, ...) say which one to install instead of crashing.
