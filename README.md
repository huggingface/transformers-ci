# transformers-ci

This project contains CI packages used for the `transformers` project.


## OpenTelemetry


`transformersci.otel`, contains the OpenTelemetry support for `pytest` tests,
that can be used from the main `transformers` repository.

The main pieces are:

- `transformersci.otel.cli`: configures OTEL env vars and launches pytest
- `transformersci.otel.resource_plugin`: optional per-test CPU, RSS, and CUDA memory sampling
- `transformersci.otel.trace_exporter`: converts recent Tempo traces into Prometheus metrics

## CLI Entry Points

Installing the package exposes:

- `configure-ci-otel`
- `pytest-trace-exporter`
- `assign-reviewers`

Example:

```sh
configure-ci-otel \
  --job local_smoke \
  --service-name transformers-tests \
  --protocol grpc \
  --otlp-endpoint http://localhost:5317 \
  -- python3 -m pytest tests/test_cli.py -q
```

## Pytest Plugin

The resource plugin is registered through `pytest11` and stays inert unless resource collection is explicitly enabled with one of:

- `--resource-metrics-file <path>`
- `PYTEST_RESOURCE_METRICS_FILE=<path>`
- `TRANSFORMERS_TEST_RESOURCE_METRICS_FILE=<path>`

Example:

```sh
configure-ci-otel \
  --job resource_demo \
  --service-name pytest-observability-demo \
  --protocol grpc \
  --otlp-endpoint http://localhost:5317 \
  -- \
  python3 -m pytest tests/test_demo_workload.py -q \
  --resource-metrics-file dashboard/data/pytest-resource-metrics.jsonl
```

## GitHub Actions Usage

To use `transformers-ci` in a GitHub Actions workflow:

1. **Add repository secrets:**
   - `OTEL_EXPORTER_OTLP_ENDPOINT` - The OTLP endpoint URL (e.g., `https://transformers-ci-traces.lor-e.huggingface.cool`)
   - `OTEL_EXPORTER_OTLP_TOKEN` - Raw bearer token, without the `Authorization=Bearer ` prefix

   `configure-ci-otel` can now set `OTEL_TRACES_EXPORTER`,
   `OTEL_EXPORTER_OTLP_PROTOCOL`, `OTEL_EXPORTER_OTLP_ENDPOINT`, and
   `OTEL_EXPORTER_OTLP_HEADERS` for you from CLI flags.
   Use the traces collector host here, not the Grafana UI host:
   `transformers-ci-traces.lor-e.huggingface.cool`, not `transformers-ci.huggingface.cool`.

2. **Update your workflow:**

```yaml
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Install transformers-ci
        run: pip install transformers-ci[otel]

      - name: Run tests with OpenTelemetry tracing
        run: >-
          configure-ci-otel
          --service-name transformers-tests
          --protocol http
          --otlp-endpoint "${OTEL_EXPORTER_OTLP_ENDPOINT}"
          --token "${OTEL_EXPORTER_OTLP_TOKEN}"
          -- pytest tests/ -v
        env:
          OTEL_EXPORTER_OTLP_ENDPOINT: ${{ secrets.OTEL_EXPORTER_OTLP_ENDPOINT }}
          OTEL_EXPORTER_OTLP_TOKEN: ${{ secrets.OTEL_EXPORTER_OTLP_TOKEN }}
```

### Mirroring to a staging backend

To send every span to a second (staging) backend in addition to the primary,
add `--staging-endpoint` (and `--staging-token` if staging uses its own auth).
This attaches a second span processor inside the pytest run, so each span is
exported to both backends; a flaky staging box does not affect the primary
export. Staging reuses the primary `--protocol` unless you override it with
`--staging-protocol` (e.g. prod over `http` but the stage box only speaks
`grpc`).

```yaml
      - name: Run tests with OpenTelemetry tracing (mirrored to staging)
        run: >-
          configure-ci-otel
          --service-name transformers-tests
          --protocol http
          --otlp-endpoint "${OTEL_EXPORTER_OTLP_ENDPOINT}"
          --token "${OTEL_EXPORTER_OTLP_TOKEN}"
          --staging-endpoint "${OTEL_STAGING_OTLP_ENDPOINT}"
          --staging-protocol grpc
          --staging-token "${OTEL_STAGING_OTLP_TOKEN}"
          -- pytest tests/ -v
        env:
          OTEL_EXPORTER_OTLP_ENDPOINT: ${{ secrets.OTEL_EXPORTER_OTLP_ENDPOINT }}
          OTEL_EXPORTER_OTLP_TOKEN: ${{ secrets.OTEL_EXPORTER_OTLP_TOKEN }}
          OTEL_STAGING_OTLP_ENDPOINT: ${{ secrets.OTEL_STAGING_OTLP_ENDPOINT }}
          OTEL_STAGING_OTLP_TOKEN: ${{ secrets.OTEL_STAGING_OTLP_TOKEN }}
```

The endpoint/token/protocol can also come from the environment instead of flags
via `TRANSFORMERS_TEST_OTEL_STAGING_ENDPOINT`,
`TRANSFORMERS_TEST_OTEL_STAGING_TOKEN`, and
`TRANSFORMERS_TEST_OTEL_STAGING_PROTOCOL`. If `--staging-token` is omitted,
staging falls back to the primary token; if `--staging-protocol` is omitted, it
falls back to the primary protocol.

### Local Testing (No Endpoint Required)

To test the instrumentation locally without sending traces to a remote endpoint:

```bash
# Install with dev dependencies
pip install -e ".[dev]"

# Run tests with local resource metrics collection (no OTLP endpoint needed)
configure-ci-otel --force-export-traces --job local_test -- \
  pytest tests/test_demo_workload.py -v \
  --resource-metrics-file /tmp/pytest-metrics.jsonl
```

This writes per-test CPU, RSS, and CUDA metrics to a local JSONL file without requiring an OTLP endpoint.

## Reviewer assignment

`.github/workflows/assign-reviewers.yml` is a reusable workflow that requests up to two reviewers
on a pull request, ranked by how many lines the PR changes in the files they own. Call it from the
repository being reviewed:

```yaml
on:
  pull_request_target:
    branches: [main]
    types: [ready_for_review]

jobs:
  assign_reviewers:
    permissions:
      contents: read
      pull-requests: write
    uses: huggingface/transformers-ci/.github/workflows/assign-reviewers.yml@main
```

Only the resolution logic lives here (`transformersci.reviewers`). The ownership data stays in the
repository being reviewed, at `.github/scripts/codeowners_for_review_action` — who owns what is
that repo's decision. Point `codeowners_file` elsewhere if it lives somewhere else. A file
resolves to its owners in this order, most specific first:

1. `# Reviewers: @login` in the leading comment block of a model's `modular_*.py`/`modeling_*.py`
2. a path rule in the codeowners file
3. the model's modality — its section in `docs/source/en/_toctree.yml`, matched by an
   `@@modality/<slug> @login` rule
4. the `*` catch-all

Each reviewer is requested in a separate call, and anyone who is not a collaborator is skipped
with a `::warning::` so the next-ranked owner takes the slot — one stale codeowners entry costs
one reviewer, not all of them.

Call it from `pull_request_target`: requesting a review needs a write token, which a fork's
`pull_request` run does not get. The checkout is the PR's base and nothing from the head is
executed; the head is only read file-by-file through the API, as text, to see models and
`# Reviewers:` tags the PR adds, and every login is gated on the collaborator check. The
codeowners file is never read from the head, and `pr-ci-security-gate.yml` can block untrusted
PRs from touching it at all — list it in that workflow's `protected_paths` input, which is opt-in
and leaves the gate unchanged for callers that do not set it.

## Dashboard

An initial Grafana dashboard implementation lives under [`dashboard/`](dashboard/README.md).

MIC execution and baselines: [runner and telemetry](docs/model-integration-contracts.md).

Dashboard GitHub sign-in, user profiles and CLI authorization: [setup and API](docs/dashboard-auth.md).

CI results from the shell or an agent: [`tci`](docs/tci.md) (CLI) and the [MCP server](docs/mcp-server.md).

Whether the `tci` CLI changes a coding agent's cost and answer on real failures: [A/B results](docs/agent-tooling-comparison.md).

## @askserge in Slack and on failure pages

See the [infra handoff and rollout guide](https://github.com/huggingface/transformers-ci-playbooks/blob/main/dashboard/playbooks/askserge-deployment.md) for prerequisites,
deployment order, acceptance checks, and disablement.

Mention `@askserge look at the traceback: <traceback or dashboard test link>` in a
channel containing the bot, or send `look at the traceback: ...` directly to it.
The error page's **Fix it!** and the WDYT dialog's **Deeper investigation** enter
the same workflow. Both prepare a fix, then ask before creating a PR.

The dashboard resolves linked failures through its own repository-filtered Tempo
reader; it never fetches a user-supplied hostname. Serge runs its existing task
pipeline (prior work, reproduction, investigation, normalization and configured
GPU verification). Each investigation gets a private DM thread and a native Slack
agent session. Phase updates and the proposed fix stay in that thread. Sessions
show processing during work, suspended for approval, and closed on completion.
Processing status is refreshed every 20 minutes and failed status updates retry. **Create PR**
rechecks repository write access and the candidate commit; **No PR** declines
publication. You can also reply **yes** or **no** in the investigation’s thread. Verification may create a `serge/slack-*` candidate branch before
approval. No PR is opened automatically. Approval expires 24 hours after launch;
candidate branches are retained. Missing test IDs or disabled verification are
reported without claiming the fix was verified.

Other commands work as mentions, DMs or `/askserge` commands:

- `pr 123`: title, author, age, branch and change details, paginated current-head
  CI results, and a human-readable Relore brief (reviews, people, related issues, competing
  work, file history, and similar errors). Relore evidence includes its index time;
  unavailable or oversized briefs and pagination limits are explicitly reported.
- `rerun 123`: rerun failed CI through the existing permission and rate-limit gates.
  If active runs need cancellation, review and confirm in the dashboard.
- `investigate 123`: a PR-focused Serge draft review, with a link to its result.
- `connect`, `disconnect`: link or unlink your GitHub account.
- `help`, `dashboard`, `serge`, `result <id>`.

Ask `@askserge introduce yourself to the team` for an introduction in the channel
thread. Unrecognized requests become conversational chat using the dashboard's
configured LLM. Mention the bot in each channel follow-up, or chat in a DM.
Channel chat replies stay in that thread; private conversations are separate.
Chat remembers up to eight exchanges for seven days. Natural requests such as
“How is PR 50071 doing?”, “rerun its failed CI”, or “investigate this traceback”
can invoke the corresponding command. Each request selects at most one command;
ambiguous targets trigger clarification. Channel requests get a short public
acknowledgment, with results and linking prompts delivered privately. Actions use
the requesting user's verified identity and existing permissions. Creating a PR
still requires the investigation's explicit confirmation. General questions remain
conversation; the bot does not execute shell commands or browse arbitrary links.

Command results are delivered privately. Slash commands immediately return a
private receipt; `result <id>` retrieves the saved result. Interactive traceback
investigations also send their phase updates by DM. Command receipts are retained
for seven days and deduplicate Slack retries. At most four command handlers run
concurrently; users can start 20 commands/hour, with Serge additionally limiting
investigations to five/hour and one running job per GitHub account.

On first contact, users without a mapping receive a private **Connect GitHub**
link. Sign in through the dashboard, continue, then confirm the account in Slack
and retry the original command. Links expire after 15 minutes. Connections persist
across restarts and use the verified GitHub account ID; existing repository
permissions still apply. `disconnect` removes a self-service connection. Existing
operator-managed mappings take precedence and must be removed by an operator.
Read-only commands remain available without connecting.

### Deployment

The app manifest is in [deploy/slack-app-manifest.yaml](deploy/slack-app-manifest.yaml).
Operator configuration, secret provisioning, and deployment order are documented
in the [internal rollout guide](https://github.com/huggingface/transformers-ci-playbooks/blob/main/dashboard/playbooks/askserge-deployment.md). Deploy matching Serge web and task-runner versions supporting deferred PR
publication before enabling interactive investigations.

Active investigation IDs and phase cursors survive exporter restarts. A lost
Serge dispatch response is reconciled by its deterministic task ID. Queued command
workers themselves are not resumed after a crash: check the saved receipt and
Serge before submitting again. Phase delivery can repeat after a crash between
sending a DM and recording its cursor; PR approval is idempotent across retries.

Validation: `pytest -q tests/test_slack_bot.py tests/test_rerun_failed.py
 tests/test_wdyt.py` and `helm lint deploy/helm`; see Serge's task tests for the
publication gate. Smoke-test one real traceback, its DMs, both decision buttons,
and both dashboard entry points after provisioning the app and deploying.
