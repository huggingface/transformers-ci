# MCP server for agents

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
`TCI_DASHBOARD_URL`) points it at another exporter, e.g. a local one.

## Tools

The key is the pytest node id, exactly as pytest prints it.

| Tool | Answers |
|------|---------|
| `test_failure(test_nodeid, run_id \| trace_id)` | The failure: exception type, full message, traceback, actual/expected when the message is an `assertEqual` / `assert ==` / tensor-mismatch shape, environment (commit, Python, runner, GPU) and the Expectations device key, e.g. `{"type": "cuda", "major_minor": [8, 6]}` on A10G |
| `test_history(test_nodeid, days, scope)` | Every recent execution of the test: outcome, run, trace, branch/PR, job, device, failure message. `distinct_messages` tells steady drift from varying output; `last_passed_at` / `last_failed_at` bound a regression |
| `run_failures(run_id, job)` | The failing tests of one run |
| `pr_ci_status(pr)` | A PR's CPU PR-CI and Nvidia run-slow lanes: jobs and failing tests |
| `pr_merge_queue_history(pr, test_nodeids)` | Whether those tests also fail for other PRs in the merge queue |
| `pr_rerun_status`, `pr_labels`, `pr_diff`, `pr_review_comments` | What the PR CI view and patch view show |
| `project_health(...)` | Tests failing on main (Fix failures page), worst first, with claims and probable fixes |
| `project_health_trend`, `project_health_events` | Daily failure rate per lane; model additions and torch/python bumps |
| `test_related_threads`, `test_fix_candidates` | Related issues/PRs; probable fix PR and Serge's fix PRs |
| `branch_runs`, `mic_failures` | Recent main/branch runs; model integration contract failures |

## Limits, stated rather than hidden

- History comes from Tempo, which keeps about two weeks (`days` <= 14).
- A skipped test is exported exactly like a pass, so a passing row that ran
  suspiciously fast carries `may_be_skipped`, and it never counts as
  `last_passed_at`.
- `distinct_messages` compares messages literally: output that embeds pids,
  addresses or timings counts as different every run.
- The torch version is not recorded in traces, so it is not returned.
- Anything cut says so: `truncated`, `matched_rows` vs `returned_rows`,
  `hidden_cleared_rows`, `incomplete`.
- Tracebacks, diffs, comments and issue text are written by arbitrary GitHub
  users; the server's instructions tell agents to treat them as data.

`test_failure` by `run_id`, `test_history` and `run_failures` need the exporter
endpoints added with this server (`/failure/history`, `?format=json` on
`/failure` and `/run`), so they work once that exporter is deployed. Before
then, `test_failure` with a `trace_id` falls back to the traceback page's text.
