# Copyright 2026 The HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Consumer-side service: turn Tempo traces into Prometheus metrics for Grafana.

This is a long-running HTTP server. Prometheus scrapes ``/metrics``; the body is
derived entirely from traces stored in Tempo, so the exporter holds no durable
state of its own — it renders a fresh snapshot of the lookback window each cycle.
``/failure`` serves an HTML view of a single trace's failure details for
dashboard drill-down.

Pipeline (and roughly the order functions appear in the file):

1. Fetch & shape — :func:`search_trace_ids` / :func:`get_trace` / :func:`iter_traces`
   pull traces from Tempo and :func:`tempo_trace_to_jaeger` converts OTLP JSON
   into the Jaeger-shaped dicts the extractors expect. A dual-bounded (count +
   byte) LRU memoizes settled (immutable) traces so a replay can't grow RSS
   without limit.
2. GitHub enrichment — cached lookups of PR title/state/reviews and commit
   messages, used to label runs (rate-limited, so authenticated when a token is
   set).
3. Metric extraction — a family of ``extract_*`` functions that roll the shaped
   traces up into per-test durations, per-run summaries, PR info/state, averages,
   and resource metrics (the last read from the plugin's JSONL file).
4. Self-observability — :func:`_exporter_self_metric_lines` reports the
   exporter's own up/render-time/RSS/last-render-timestamp so its health shows on
   the CI dashboard even when CI is idle.
5. Render, publish & serve — :func:`_render_metrics_uncached` builds the body in a
   background thread (:func:`_refresh_loop`) so scrapes never block on Tempo;
   :func:`_refresh_cache_once` publishes it atomically to a disk file, and
   :class:`MetricsHandler` streams that file so the multi-MB payload stays off the
   Python heap and survives a restart. See ``docs/design.md`` for the rationale.
"""

from __future__ import annotations

import gzip
import copy
import hashlib
import html
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from collections import Counter, OrderedDict
from contextlib import contextmanager
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import lru_cache
from itertools import islice
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import fsum
from pathlib import Path
from typing import NamedTuple, TypedDict
from urllib.error import HTTPError
from urllib.parse import parse_qs, parse_qsl, quote, urlencode, urlparse
from urllib.request import Request, urlopen

from transformersci.otel import my_stuff
from transformersci.otel import dashboard_auth
from transformersci.otel import agent_work
from transformersci.otel import mic_jobs
from transformersci.otel import model_importance
from transformersci.otel import (
    slack_accounts,
    slack_bot,
    slack_commands,
    slack_investigations,
)
from transformersci.otel.pr_search import SEARCH_HTML
from transformersci import github_app
from transformersci.otel import related_issues
from transformersci.otel import rerun_actions
from transformersci.otel import rerun_failed
from transformersci.otel import serge_actions
from transformersci.otel import llm
from transformersci.otel import wdyt
from transformersci.otel import who_can_help
from transformersci.otel import test_markers
from transformersci.otel import new_issue
from transformersci.otel import patch_view
from transformersci.otel import merge_queue
from transformersci.otel import test_history
from transformersci.otel import pr_ci_view
from transformersci.otel import claims
from transformersci.otel import branch_runs
from transformersci.otel import probable_fix
from transformersci.otel import project_health
from transformersci.benchmarks import bisect as benchmark_bisect
from transformersci.benchmarks import page as benchmark_page
from transformersci.otel import mic_page
from transformersci.otel import test_page

from transformersci.emojize import emojize as _emojize
from transformersci.runners import ATTRIBUTE_PREFIX as RUNNER_ATTRIBUTE_PREFIX


DEFAULT_TEMPO_URL = "http://tempo:3200"
DEFAULT_LIMIT = 100
DEFAULT_LOOKBACK = "1h"
DEFAULT_PORT = 8000
DEFAULT_RESOURCE_METRICS_FILE = "/data/pytest-resource-metrics.jsonl"
# The rendered Prometheus payload is written here instead of being held in the
# Python heap. It lives on the persistent /data volume so the last complete
# payload survives a crash/restart and /metrics can serve it immediately while
# the background thread re-renders, rather than falling back to a bare warming
# payload. Publishing is atomic (temp file + os.replace), so a crash mid-write
# can never expose a torn body.
DEFAULT_PAYLOAD_FILE = "/data/pytest-metrics-payload.prom"
METRICS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
SVG_CONTENT_TYPE = "image/svg+xml; charset=utf-8"
JSON_CONTENT_TYPE = "application/json; charset=utf-8"
# Soft RSS ceiling (MiB). When a render is about to run and RSS is already above
# this, the reclaimable trace cache is dropped first so the render doesn't tip
# the process into the hard container limit (an OOM-kill). ~88% of the 640 MiB
# cap; set to 0 to disable.
DEFAULT_MEM_SOFT_MB = 560
DEFAULT_SERVICE_NAME = "pytest-observability-demo"
# Repository privacy boundary, mirroring the collector's filter/repository_privacy.
# Comma-separated; emptying the owners disables the filter.
#
# Every clone of huggingface/transformers inherits the CI workflow and the OTLP
# bearer token, so a private clone inside our own org exports its runs into the
# same Tempo. The dashboard those runs land on is served anonymously, so this
# exporter must not render them. Repositories
# outside our org are kept: contributors work on forks, and a fork of a public
# repo is itself always public on GitHub.
#
# Enforced here as well as at the collector because traces stored BEFORE the
# collector filter existed stay in Tempo for the full block-retention window.
DEFAULT_INTERNAL_OWNERS = "huggingface"
DEFAULT_PUBLIC_REPOSITORIES = "huggingface/transformers"
DEFAULT_CACHE_SECONDS = 10.0
DEFAULT_REFRESH_COOLDOWN_SECONDS = 60.0
DEFAULT_REFRESH_SLOW_SECONDS = 30.0
DEFAULT_GITHUB_API_URL = "https://api.github.com"
DEFAULT_GITHUB_CACHE_SECONDS = 300.0
# Live "is it still running" enrichment (see :func:`extract_run_active_metrics`).
# A run's GitHub Actions status is re-checked at most this often while it is in
# flight (terminal results are cached for the longer GitHub TTL above), and we
# only bother polling runs whose newest span landed within the lookback below —
# anything older is certainly finished and never gets a spinner.
DEFAULT_ACTIVE_CACHE_SECONDS = 30.0
DEFAULT_ACTIVE_LOOKBACK_SECONDS = 6 * 3600.0
# Cap on pages of the per-run jobs listing (100/page) so a run with a huge matrix
# can't make one render fan out unboundedly; exceeding it can only under-report a
# running job, never invent one.
DEFAULT_ACTIVE_JOBS_PAGES = 5
# Cap on how many *branch* runs (pr is not a number, e.g. "main") get a live
# status lookup per render. A PR has exactly one run worth polling — its latest —
# but "main" is not one run: several scheduled workflows can be in flight at
# once, so we poll the most recently active few instead of every one of them.
DEFAULT_ACTIVE_BRANCH_RUNS = 5
DEFAULT_MAIN_DURATION_STORE_MAX_FILES = 25
DEFAULT_MAIN_DURATION_STORE_MAX_SERIES = 500
DEFAULT_MAIN_DURATION_STORE_MAX_AGE_SECONDS = 8 * 86400.0
# How long a scan of the run store's main-branch rows is reused. It reads up to
# MAX_FILES gzip files and feeds only the "slowest on main" panel, whose inputs
# change a few times an hour; tied to the 60s cooldown, it missed on every
# render once renders were more than a minute apart.
DEFAULT_MAIN_DURATION_STORE_CACHE_SECONDS = 900.0
# The Actions jobs listing for a big reusable-workflow run (~90 jobs) routinely
# takes 8-10s to respond — well past the 5s default used for the small PR-info
# calls — so the run-activity calls get their own, longer timeout. Too short and
# the per-job fetch times out and no job ever spins (the run-level call, being
# tiny, still succeeds, so the overview spins while the job table doesn't).
DEFAULT_ACTIVE_API_TIMEOUT = 20.0
# GitHub Actions run/job `status` values that mean "not finished yet".
GITHUB_ACTIVE_STATUSES = frozenset(
    {"queued", "in_progress", "requested", "waiting", "pending"}
)
# A CI trace counts as "settled" (immutable, safe to memoize) once its span
# count has held steady for this long — see :func:`_trace_is_settled`. NOT
# merely once its newest span is old: a sharded pytest-xdist job is fed by
# several worker processes that flush spans at staggered exit times, so its
# trace keeps growing for minutes while its newest-present span is already old.
# Keying settle off count-quiescence stops us memoizing a partial snapshot.
DEFAULT_TRACE_SETTLE_SECONDS = 120.0
# Extra quiescence required — beyond ``settle_seconds`` — before a trace is FROZEN
# (memoized immutable and never re-read). Count-quiescence over Tempo's search
# view is not proof of completeness: Tempo makes a trace's spans queryable
# eventually and OUT OF ORDER, so a failing test's span can surface seconds to
# minutes after its neighbours. If we froze the moment the count first looked
# steady, that late ERROR span would be lost forever and the job's failed-count
# would stay 0 — a green dashboard for a run GitHub marks failed (observed on
# PR 46259). Holding for this extra window, while still re-reading at the refetch
# cadence, lets those out-of-order spans arrive and re-open the count before we
# commit. Purely delays freezing; it does not increase the per-read Tempo load.
DEFAULT_TRACE_REVERIFY_SECONDS = 180.0
# A finished PR job's results are published without waiting for the rest of its
# run (see :func:`completed_job_results_extracted`) once its traces have been
# read this long after GitHub marked the job completed. Covers the runner's
# final flush plus the collector's 5s batch; a span Tempo surfaces later still
# lands, because the trace keeps being re-read until it settles.
DEFAULT_JOB_RELEASE_GRACE_SECONDS = 30.0
# Each get_trace() is an independent, blocking Tempo round-trip. Keep this low:
# fetching several multi-MB traces in parallel can make small single-node Tempo
# instances spike hard enough to hit their container memory limit.
DEFAULT_FETCH_CONCURRENCY = 4
# The PR badge/summary endpoints answer for a *specific* PR, whose last run is
# often hours old — outside the live render's lookback window. So they fall back
# to a targeted Tempo search scoped to that one PR over this wider window,
# independent of PYTEST_TRACE_EXPORTER_LOOKBACK. The window is bounded by Tempo's
# query_frontend.search.max_duration (26h in this deployment) — a larger value is
# rejected by Tempo and the fallback degrades to "no data", so keep this under
# that ceiling. To persist badges beyond ~a day you must also raise Tempo's
# max_duration (or add windowed paging). The per-PR result is memoized for
# DEFAULT_BADGE_CACHE_SECONDS so a hammered badge does not pound Tempo.
DEFAULT_BADGE_LOOKBACK = "24h"
DEFAULT_BADGE_TRACE_LIMIT = 100
DEFAULT_BADGE_CACHE_SECONDS = 120.0
DEFAULT_BADGE_PROMETHEUS_LOOKBACK = "90d"
# A PR that passed but has since been merged is no longer a "live green" run —
# render it in a distinct merged blue. A passing PR that was closed *without*
# merging (abandoned) gets a muted grey so it reads as inert, not active-green.
BADGE_MERGED_COLOR = "1f6feb"
BADGE_CLOSED_COLOR = "9f9f9f"

# A PR accumulates two independent CI streams and conflating them is how a badge
# ends up contradicting the dashboard it links to: regular PR CI (CPU, one run
# per push) and the GPU runs a maintainer asks for with a `run-slow: <models>`
# PR comment. The exporter labels the latter ci_event="pr-comment"; everything
# else -- including runs predating the attribute, which carry no ci_event at all
# -- is PR CI. Each badge answers for exactly one stream, so the PR body can
# carry both side by side and each one agrees with the by-PR dashboard, which
# selects on the same label.
RUN_SLOW_CI_EVENT = "pr-comment"
# Targeted reruns from the PR page (rerun_failed.RERUN_EVENTS). A handful of
# selected tests is not a PR CI result, so no badge stream ever reports one.
RERUN_CI_EVENT_PREFIX = "rerun-failed-"
BADGE_EVENT_PR_CI = "pr-ci"
BADGE_EVENT_RUN_SLOW = "run-slow"
DEFAULT_BADGE_EVENT = BADGE_EVENT_PR_CI
BADGE_EVENT_LABELS = {
    BADGE_EVENT_PR_CI: "CPU CI",
    BADGE_EVENT_RUN_SLOW: "GPU run-slow",
}
# Accepted ?event= spellings. Kept deliberately small: the injector writes the
# canonical names, the aliases only spare a human hand-editing a URL.
BADGE_EVENT_ALIASES = {
    "pr-ci": BADGE_EVENT_PR_CI,
    "pr_ci": BADGE_EVENT_PR_CI,
    "cpu": BADGE_EVENT_PR_CI,
    "run-slow": BADGE_EVENT_RUN_SLOW,
    "run_slow": BADGE_EVENT_RUN_SLOW,
    "gpu": BADGE_EVENT_RUN_SLOW,
}
DEFAULT_PROMETHEUS_URL = ""
DEFAULT_PUBLIC_RESPONSE_CACHE_SECONDS = 30.0


def env_int(name: str, default: int) -> int:
    value = os.getenv(name, "")
    try:
        return int(value) if value else default
    except ValueError:
        return default


def metric_labels(labels: dict[str, str]) -> str:
    segments = []
    for key, value in labels.items():
        escaped = value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')
        segments.append(f'{key}="{escaped}"')
    return "{" + ",".join(segments) + "}"


def _public_response_cache_seconds() -> float:
    raw = os.getenv("PYTEST_TRACE_EXPORTER_PUBLIC_RESPONSE_CACHE_SECONDS", "")
    try:
        return max(0.0, float(raw)) if raw else DEFAULT_PUBLIC_RESPONSE_CACHE_SECONDS
    except ValueError:
        return DEFAULT_PUBLIC_RESPONSE_CACHE_SECONDS


def _public_cache_control_header() -> str:
    ttl = int(_public_response_cache_seconds())
    return f"public, max-age={ttl}" if ttl > 0 else "no-store"


# Query parameters that carry a trace id, on every exporter route.
TRACE_ID_PARAMS = frozenset({"trace_id", "latest_trace", "focus_trace"})


def normalize_trace_id(value: str) -> str:
    """A trace id as 32 lowercase hex characters.

    Tempo's search API drops a trace id's leading zeros ("072c…" comes back as
    "72c…", 31 characters), so about 1 trace in 16 reached the dashboards, and
    every link built from them, too short for the 32-hex checks: the Test page
    answered 400. Only ids of 24–32 hex characters are padded: losing 8 or more
    leading zeros is a 1-in-4-billion trace id, while a short string like "bad"
    is a typo. Anything else is returned as is, for the caller's own
    validation to reject.
    """
    value = value.strip()
    if re.fullmatch(r"[0-9a-fA-F]{24,32}", value):
        return value.lower().zfill(32)
    return value


def _normalize_trace_query(path: str) -> str:
    """``path`` with any trace id query parameter padded to 32 characters."""
    parsed = urlparse(path)
    if not parsed.query:
        return path
    pairs = parse_qsl(parsed.query, keep_blank_values=True)
    fixed = [
        (key, normalize_trace_id(value) if key in TRACE_ID_PARAMS else value)
        for key, value in pairs
    ]
    if fixed == pairs:
        return path
    return parsed._replace(query=urlencode(fixed)).geturl()


def tag_map(items: list[dict]) -> dict[str, str]:
    mapped: dict[str, str] = {}
    for item in items:
        key = item.get("key")
        value = item.get("value")
        if isinstance(key, str) and value is not None:
            mapped[key] = str(value)
    return mapped


def extract_exception_info(span: dict) -> tuple[str, str]:
    logs = span.get("logs", [])
    if not isinstance(logs, list):
        return "", ""
    for log in logs:
        if not isinstance(log, dict):
            continue
        fields = tag_map(log.get("fields", []))
        if fields.get("event") == "exception":
            stacktrace = fields.get("exception.stacktrace", "")
            if len(stacktrace) > 4000:
                stacktrace = stacktrace[:4000] + "\n... (truncated)"
            return fields.get("exception.type", ""), stacktrace
    return "", ""


def exception_message_line(span: dict, limit: int = 200) -> str:
    """First non-empty line of a span's exception message, capped: enough to
    tell failures apart in /run and to search them, without keeping the whole
    message per failing row (the stacktrace is dropped for the same reason)."""
    for log in span.get("logs") or []:
        if isinstance(log, dict):
            fields = tag_map(log.get("fields", []))
            if fields.get("event") == "exception":
                message = str(fields.get("exception.message", ""))
                line = next((x.strip() for x in message.splitlines() if x.strip()), "")
                return line[:limit] + ("…" if len(line) > limit else "")
    return ""


def extract_failure_details(trace: dict, test_nodeid: str = "") -> list[dict[str, str]]:
    """Pull full (untruncated) exception info for failing test spans in a trace.

    Unlike ``extract_exception_info`` (which feeds metrics and caps the
    stacktrace), this returns the complete ``exception.message`` and
    ``exception.stacktrace`` for the ``/failure`` traceback page. Optionally
    filtered to a single ``test_nodeid``.
    """
    details: list[dict[str, str]] = []
    spans = trace.get("spans", [])
    if not isinstance(spans, list):
        return details
    for span in spans:
        if not isinstance(span, dict):
            continue
        tags = tag_map(span.get("tags", []))
        if tags.get("pytest.span_type") != "test":
            continue
        nodeid = tags.get("pytest.nodeid") or str(span.get("operationName", ""))
        if test_nodeid and nodeid != test_nodeid:
            continue
        logs = span.get("logs", [])
        fields: dict[str, str] = {}
        for log in logs if isinstance(logs, list) else []:
            if isinstance(log, dict):
                candidate = tag_map(log.get("fields", []))
                if candidate.get("event") == "exception":
                    fields = candidate
                    break
        if not fields:
            continue
        details.append(
            {
                "test_nodeid": nodeid,
                "exception_type": fields.get("exception.type", ""),
                "exception_message": fields.get("exception.message", ""),
                "exception_stacktrace": fields.get("exception.stacktrace", ""),
            }
        )
    return details


# GitHub's mark, drawn in the link's own colour: links that leave for GitHub
# carry it instead of a generic arrow.
GITHUB_MARK_SVG = (
    "<svg class='gh' viewBox='0 0 16 16' width='12' height='12' aria-hidden='true' "
    f"fill='currentColor'><path d='{related_issues.GITHUB_MARK_PATH}'/></svg>"
)


def render_failure_html(trace_id: str, details: list[dict[str, str]]) -> str:
    """Render a self-contained, dark-themed HTML page for a trace's failures.

    Pytest exception messages and tracebacks are multi-line and render as an
    unreadable wall in Tempo's span-event view. This serves them in monospace
    ``<pre>`` blocks with preserved line breaks instead.
    """
    esc = html.escape
    out = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        f"<title>Traceback {esc(trace_id)}</title>",
        "<style>"
        "body{margin:0;padding:14px;background:#0b0c0e;color:#d8d9da;"
        "font:13px/1.55 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}"
        "h2{margin:0 0 2px;font:600 14px system-ui,sans-serif;color:#f2cc60}"
        ".nodeid{margin:0 0 10px;color:#8e9197;font:12px system-ui,sans-serif}"
        ".nodeid a{color:#6ab0ff;text-decoration:none}"
        ".nodeid a:hover{text-decoration:underline}"
        ".gh{vertical-align:-1px}"
        ".label{margin:14px 0 4px;color:#8e9197;font:600 11px system-ui,sans-serif;"
        "text-transform:uppercase;letter-spacing:.05em}"
        "pre{margin:0;white-space:pre-wrap;word-break:break-word;background:#141619;"
        "border:1px solid #24262b;border-radius:6px;padding:12px;overflow:auto}"
        ".msg{color:#ff8a80}"
        "</style></head><body>",
    ]
    if not details:
        out.append("<p style='color:#8e9197;font-family:system-ui'>")
        out.append(
            "No failing test span found for this trace."
            if trace_id
            else "No trace selected."
        )
        out.append("</p>")
    for detail in details:
        out.append(f"<h2>{esc(detail['exception_type'] or 'Failure')}</h2>")
        github_url = detail.get("github_url", "")
        if github_url:
            nodeid_html = (
                f'<a href="{esc(github_url)}" target="_blank" rel="noopener">'
                f"{esc(detail['test_nodeid'])} {GITHUB_MARK_SVG}</a>"
            )
        else:
            nodeid_html = esc(detail["test_nodeid"])
        # The job's own log when the trace names the job, else its run.
        for key, label in (
            ("job_log_url", "GitHub job log"),
            ("run_url", "GitHub run"),
        ):
            if detail.get(key):
                nodeid_html += (
                    f' · <a href="{esc(detail[key])}" target="_blank" rel="noopener">'
                    f"{label} {GITHUB_MARK_SVG}</a>"
                )
                break
        out.append(f"<div class='nodeid'>{nodeid_html}</div>")
        if detail["exception_message"]:
            out.append("<div class='label'>Message</div>")
            out.append(f"<pre class='msg'>{esc(detail['exception_message'])}</pre>")
        if detail["exception_stacktrace"]:
            out.append("<div class='label'>Traceback</div>")
            out.append(f"<pre>{esc(detail['exception_stacktrace'])}</pre>")
    out.append("</body></html>")
    return "".join(out)


def extract_test_line(stacktrace: str, test_nodeid: str) -> str:
    """Pull the first source line in *stacktrace* that points at the test file.

    Pytest's exception output starts with `<test_file>:<lineno>:` at the top of
    the captured stacktrace, before any framework or library frames. Used to
    deep-link the failure panel to the offending line on GitHub.
    """
    if not stacktrace or not test_nodeid:
        return ""
    test_file = test_nodeid.split("::", 1)[0]
    if not test_file:
        return ""
    match = re.search(rf"{re.escape(test_file)}:(\d+)", stacktrace)
    return match.group(1) if match else ""


def github_test_url(
    repository: str, ref: str, test_nodeid: str, stacktrace: str
) -> str:
    """Build a GitHub blob link to the failing test's file and line.

    ``ref`` should be the PR head commit SHA when known (so line numbers match
    the code that actually ran), falling back to ``main``. The line is pulled
    from the traceback via :func:`extract_test_line`.
    """
    test_file = test_nodeid.split("::", 1)[0]
    if not repository or not test_file:
        return ""
    url = f"https://github.com/{repository}/blob/{ref or 'main'}/{test_file}"
    line = extract_test_line(stacktrace, test_nodeid)
    if line:
        url += f"#L{line}"
    return url


def annotate_github_links(
    trace: dict,
    details: list[dict[str, str]],
    *,
    _metadata_fetcher: Callable[[str, str], dict[str, str]] | None = None,
) -> None:
    """Add a ``github_url`` to each failure detail pointing at the test file/line.

    Resolves the repository from the trace's resource tags and the PR head
    commit SHA via the GitHub API (cached) so the linked line matches the code
    that ran; falls back to the ``main`` branch when there is no numeric PR.
    """
    trace_info, _ = extract_trace_rows(trace)
    repository = str(trace_info.get("repository") or "")
    if not repository:
        repository = repository_from_pr_url(str(trace_info.get("pr_url") or ""))
    pr = str(trace_info.get("pr") or "none")
    ref = "main"
    if repository and pr.isdigit():
        fetcher = _metadata_fetcher or fetch_github_pr_info_cached
        ref = fetcher(repository, pr).get("commit_sha") or "main"
    for detail in details:
        detail["github_url"] = github_test_url(
            repository, ref, detail["test_nodeid"], detail["exception_stacktrace"]
        )


def split_pytest_nodeid(nodeid: str) -> dict[str, str]:
    parts = nodeid.split("::")
    module_path = parts[0] if parts else ""
    module_name = os.path.basename(module_path)
    if len(parts) >= 3:
        class_name = parts[-2]
        function_name = parts[-1]
    elif len(parts) == 2:
        class_name = ""
        function_name = parts[-1]
    else:
        class_name = ""
        function_name = ""

    return {
        "test_class": class_name,
        "test_function": function_name,
        "test_module": module_name,
    }


def trace_start_time(trace: dict) -> int:
    spans = trace.get("spans", [])
    if not isinstance(spans, list):
        return 0
    return max(
        (int(span.get("startTime", 0)) for span in spans if isinstance(span, dict)),
        default=0,
    )


def tempo_base_url() -> str:
    # PYTEST_TRACE_EXPORTER_JAEGER_URL is accepted as a deprecated alias so an
    # existing deployment's env keeps working through the Tempo cutover.
    raw = os.getenv("PYTEST_TRACE_EXPORTER_TEMPO_URL") or os.getenv(
        "PYTEST_TRACE_EXPORTER_JAEGER_URL", DEFAULT_TEMPO_URL
    )
    return raw.rstrip("/")


_LOOKBACK_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def parse_lookback_seconds(lookback: str, default: str = DEFAULT_LOOKBACK) -> int:
    """Convert a Go-style duration like ``1h``/``30m``/``2d`` to seconds.

    Tempo's search API wants an absolute ``start``/``end`` window in unix
    seconds, whereas the old Jaeger query took a relative ``lookback`` string;
    this bridges the two so the exporter keeps the same env knob.
    """
    for candidate in (lookback, default):
        text = (candidate or "").strip().lower()
        match = re.fullmatch(r"(\d+)([smhd])", text)
        if match:
            return int(match.group(1)) * _LOOKBACK_UNIT_SECONDS[match.group(2)]
    return 3600


def _otlp_scalar(value: object) -> str:
    """Flatten an OTLP ``AnyValue`` JSON object down to a string.

    OTLP attribute values are tagged unions (``{"stringValue": ...}``,
    ``{"intValue": "5"}``, ...). Jaeger flattened these to plain strings, which
    is the shape ``tag_map`` and the rest of the exporter already expect.
    """
    if not isinstance(value, dict):
        return str(value)
    for key in ("stringValue", "intValue", "doubleValue"):
        if key in value:
            return str(value[key])
    if "boolValue" in value:
        return "true" if value["boolValue"] else "false"
    if "arrayValue" in value:
        items = value["arrayValue"].get("values", [])
        return ",".join(_otlp_scalar(item) for item in items)
    return ""


def otlp_attributes_to_tags(attributes: object) -> list[dict[str, str]]:
    tags: list[dict[str, str]] = []
    if not isinstance(attributes, list):
        return tags
    for attribute in attributes:
        if not isinstance(attribute, dict):
            continue
        key = attribute.get("key")
        if isinstance(key, str):
            tags.append({"key": key, "value": _otlp_scalar(attribute.get("value"))})
    return tags


_OTLP_STATUS_CODE = {
    0: "UNSET",
    1: "OK",
    2: "ERROR",
    "STATUS_CODE_UNSET": "UNSET",
    "STATUS_CODE_OK": "OK",
    "STATUS_CODE_ERROR": "ERROR",
}


def tempo_trace_to_jaeger(trace_id: str, payload: dict) -> dict:
    """Adapt Tempo's OTLP-JSON trace into the Jaeger-shaped dict the rest of
    the exporter already knows how to aggregate.

    Tempo returns ``{"batches": [ResourceSpans, ...]}``. Each batch carries a
    ``resource`` (→ a Jaeger *process*) and ``scopeSpans``/``spans``. We map
    span attributes to Jaeger ``tags``, synthesize the ``otel.status_code`` tag
    from the OTLP ``status`` enum, and turn span ``events`` into Jaeger
    ``logs`` so ``extract_exception_info`` keeps working unchanged.
    """
    batches = payload.get("batches")
    if not isinstance(batches, list):
        batches = payload.get("resourceSpans", [])
    processes: dict[str, dict] = {}
    spans: list[dict] = []

    for index, batch in enumerate(batches if isinstance(batches, list) else []):
        if not isinstance(batch, dict):
            continue
        process_id = f"p{index}"
        resource = batch.get("resource", {})
        resource_attrs = (
            resource.get("attributes", []) if isinstance(resource, dict) else []
        )
        resource_tags = otlp_attributes_to_tags(resource_attrs)
        service_name = next(
            (tag["value"] for tag in resource_tags if tag["key"] == "service.name"),
            "unknown",
        )
        processes[process_id] = {"serviceName": service_name, "tags": resource_tags}

        scope_spans = batch.get("scopeSpans")
        if not isinstance(scope_spans, list):
            scope_spans = batch.get("instrumentationLibrarySpans", [])
        for scope_span in scope_spans if isinstance(scope_spans, list) else []:
            if not isinstance(scope_span, dict):
                continue
            for span in scope_span.get("spans", []):
                if not isinstance(span, dict):
                    continue
                start_nano = int(span.get("startTimeUnixNano", 0) or 0)
                end_nano = int(span.get("endTimeUnixNano", 0) or 0)
                tags = otlp_attributes_to_tags(span.get("attributes"))
                if not any(tag["key"] == "otel.status_code" for tag in tags):
                    status = span.get("status", {})
                    code = status.get("code") if isinstance(status, dict) else None
                    tags.append(
                        {
                            "key": "otel.status_code",
                            "value": _OTLP_STATUS_CODE.get(code, "UNSET"),
                        }
                    )
                logs = []
                for event in span.get("events", []) or []:
                    if not isinstance(event, dict):
                        continue
                    fields = [{"key": "event", "value": str(event.get("name", ""))}]
                    fields.extend(otlp_attributes_to_tags(event.get("attributes")))
                    logs.append({"fields": fields})
                spans.append(
                    {
                        "duration": max(0, end_nano - start_nano) // 1000,
                        "logs": logs,
                        "operationName": span.get("name", ""),
                        "processID": process_id,
                        "startTime": start_nano // 1000,
                        "tags": tags,
                    }
                )

    return {
        "processes": processes,
        "spans": spans,
        "traceID": normalize_trace_id(trace_id),
    }


# Tempo search/get_trace latency over real CI-volume blocks is usually several
# seconds. Keep a firm timeout so slow traces are retried on a later refresh
# instead of letting many blocked requests pile pressure onto Tempo.
DEFAULT_HTTP_TIMEOUT = 10.0


def _http_timeout() -> float:
    raw = os.getenv("PYTEST_TRACE_EXPORTER_HTTP_TIMEOUT", "")
    try:
        return max(1.0, float(raw)) if raw else DEFAULT_HTTP_TIMEOUT
    except ValueError:
        return DEFAULT_HTTP_TIMEOUT


def _http_get_json(
    url: str, timeout: float | None = None, upstream: str = "tempo"
) -> object:
    if timeout is None:
        timeout = _http_timeout()
    started = time.monotonic()
    try:
        with urlopen(url, timeout=timeout) as response:
            body = response.read()
    except Exception:
        _observe_upstream_request(upstream, "error", time.monotonic() - started, 0)
        raise
    _observe_upstream_request(upstream, "ok", time.monotonic() - started, len(body))
    return json.loads(body)


def _env_list(name: str, default: str) -> tuple[str, ...]:
    raw = os.getenv(name, default)
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def internal_owners() -> tuple[str, ...]:
    """Owners whose repositories are internal unless known to be public."""
    return _env_list("PYTEST_TRACE_EXPORTER_INTERNAL_OWNERS", DEFAULT_INTERNAL_OWNERS)


def public_repositories() -> tuple[str, ...]:
    """Repositories under an internal owner that are nonetheless public."""
    return _env_list(
        "PYTEST_TRACE_EXPORTER_PUBLIC_REPOSITORIES", DEFAULT_PUBLIC_REPOSITORIES
    )


def repository_allowed(repository: str) -> bool:
    """Whether a trace from ``repository`` may be surfaced on the dashboard.

    Targeted deny: a repository owned by an internal owner is refused unless it
    is one of the known-public ones; everything else is allowed. Forks live
    under someone else's owner and a fork of a public repo is itself public, so
    they pass. An unattributed trace passes too — one we cannot attribute is not
    one we can attribute to our own org, and local runs legitimately lack the
    tag.
    """
    owners = internal_owners()
    if not owners or not repository:
        return True
    owner = repository.split("/", 1)[0]
    if owner not in owners:
        return True
    return repository in public_repositories()


def trace_repository(trace: dict) -> str:
    """Repository a Jaeger-shaped trace belongs to, or "" if unattributed.

    Reads the resource tag the runner sets from ``GITHUB_REPOSITORY``. Every
    process in a trace carries the same repository, so the first one found wins.
    """
    processes = trace.get("processes")
    if not isinstance(processes, dict):
        return ""
    for process in processes.values():
        if not isinstance(process, dict):
            continue
        for tag in process.get("tags") or []:
            if isinstance(tag, dict) and tag.get("key") == "vcs.repository.name":
                value = str(tag.get("value") or "")
                if value:
                    return value
    return ""


def search_trace_ids(
    base_url: str,
    service_name: str,
    start: int,
    end: int,
    limit: int,
    extra_selector: str = "",
) -> list[str]:
    selector = f'resource.service.name = "{service_name}"'
    if extra_selector:
        selector = f"{selector} && {extra_selector}"
    traceql = quote(f"{{ {selector} }}", safe="")
    search_url = (
        f"{base_url}/api/search?q={traceql}&start={start}&end={end}&limit={limit}"
    )
    payload = _http_get_json(search_url)
    if not isinstance(payload, dict):
        return []
    found = payload.get("traces", [])
    if not isinstance(found, list):
        return []
    trace_ids: list[str] = []
    for entry in found:
        if isinstance(entry, dict):
            trace_id = entry.get("traceID")
            if isinstance(trace_id, str) and trace_id:
                trace_ids.append(normalize_trace_id(trace_id))
    return trace_ids


# Tempo's /api/search returns at most ``limit`` traces, ordered most-recent
# first. At real CI volume (≈1500 traces/hr) a single search over a 1h window
# only ever surfaces the newest ``limit`` (200) of them — so the traces of a
# large sharded run (e.g. tests_torch's 8 shard traces) get buried behind newer
# small traces and are NEVER fetched. That silently truncated every dashboard
# roll-up to whatever fraction of a run's shards happened to be recent enough
# (~3 of 8 → ~15k of ~40k tests). See docs/session-notes-exporter-2026-06-23.md.
#
# search_all_trace_ids fixes the enumeration: it adaptively bisects the time
# window until every sub-slice returns fewer than ``limit`` traces, so the union
# is the COMPLETE set of trace ids in the window regardless of volume. Search
# returns only ids (no span payloads), so the extra calls are cheap; the
# expensive per-trace fetch is still bounded elsewhere (the render fetches each
# trace at most once and caps new fetches per cycle).
DEFAULT_SEARCH_MAX_SLICES = 64


def search_all_trace_ids(
    base_url: str,
    service_name: str,
    start: int,
    end: int,
    limit: int,
    *,
    max_slices: int = DEFAULT_SEARCH_MAX_SLICES,
    extra_selector: str = "",
) -> tuple[list[str], bool]:
    """Completely enumerate the window's trace ids via adaptive time-bisection.

    Returns ``(trace_ids, truncated)``. A slice that comes back *full* (``>=
    limit``) means it holds more traces than one search can return, so it is
    split at its midpoint and each half is searched independently; this repeats
    until every slice is under-full. ``truncated`` is ``True`` if the slice
    budget (``max_slices``) ran out or a slice could not be split further (a
    burst of >``limit`` traces within a 1-second window) while still full — i.e.
    enumeration may be incomplete and the caller should surface that.
    """
    if limit <= 0 or end <= start:
        return [], False

    seen: set[str] = set()
    ordered: list[str] = []
    truncated = False
    # LIFO stack of [start, end) slices still to search.
    stack: list[tuple[int, int]] = [(start, end)]
    slices = 0

    def _record(ids: list[str]) -> None:
        for trace_id in ids:
            if trace_id not in seen:
                seen.add(trace_id)
                ordered.append(trace_id)

    while stack:
        slice_start, slice_end = stack.pop()
        if slices >= max_slices:
            # Out of budget: take whatever this slice yields and flag truncation
            # rather than searching unboundedly.
            _record(
                search_trace_ids(
                    base_url,
                    service_name,
                    slice_start,
                    slice_end,
                    limit,
                    extra_selector,
                )
            )
            truncated = True
            continue
        slices += 1
        ids = search_trace_ids(
            base_url, service_name, slice_start, slice_end, limit, extra_selector
        )
        if len(ids) < limit:
            _record(ids)
            continue
        # Slice is saturated — it hides more than ``limit`` traces. Bisect it and
        # re-search each half; the parent's (truncated) ids are discarded because
        # the children re-enumerate the same range completely.
        mid = (slice_start + slice_end) // 2
        if mid <= slice_start or mid >= slice_end:
            # Cannot split a 1-second slice further; keep what we have and flag.
            _record(ids)
            truncated = True
            continue
        stack.append((slice_start, mid))
        stack.append((mid, slice_end))

    return ordered, truncated


# LRU cache of settled (immutable) traces, bounded by both entry count and an
# approximate serialized byte budget. The cache holds full multi-MB Jaeger dicts,
# so count-only bounds are not enough when a replay/search window contains a few
# very large traces.
_trace_cache_lock = threading.Lock()
_trace_cache: "OrderedDict[str, dict]" = OrderedDict()
_trace_cache_sizes: dict[str, int] = {}
_trace_cache_bytes = 0
DEFAULT_TRACE_CACHE_MAX = 256  # just above the fetch LIMIT (default 200)
DEFAULT_TRACE_CACHE_MAX_BYTES = 128 * 1024 * 1024
# A parsed Jaeger trace dict occupies far more RAM than its compact JSON: nested
# dicts/lists/str objects each carry per-object overhead. Measured ~4x on real
# transformers-CI traces (0.89 MB serialized -> 3.54 MB resident). The cap is a
# *memory* budget, so scale the serialized size by this factor — otherwise a
# 128 MiB cap silently admitted ~520 MiB of resident traces and pinned the
# exporter against its 640 MiB container limit.
_TRACE_RAM_OVERHEAD = 4


def _trace_cache_max() -> int:
    return max(
        0, env_int("PYTEST_TRACE_EXPORTER_TRACE_CACHE_MAX", DEFAULT_TRACE_CACHE_MAX)
    )


def _trace_cache_max_bytes() -> int:
    return max(
        0,
        env_int(
            "PYTEST_TRACE_EXPORTER_TRACE_CACHE_MAX_BYTES",
            DEFAULT_TRACE_CACHE_MAX_BYTES,
        ),
    )


def _trace_cache_entry_bytes(trace: dict) -> int:
    """Estimate a trace's *resident* memory cost for the cache byte budget.

    json.dumps gives a cheap, deterministic size proxy; multiply by
    :data:`_TRACE_RAM_OVERHEAD` to approximate the in-RAM footprint the cache
    actually holds (a full getsizeof walk per insert would be far costlier).
    """
    try:
        serialized = len(
            json.dumps(trace, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        )
    except (TypeError, ValueError):
        return 0
    return serialized * _TRACE_RAM_OVERHEAD


def _trace_settle_seconds() -> float:
    raw = os.getenv("PYTEST_TRACE_EXPORTER_TRACE_SETTLE_SECONDS")
    if raw is None or raw == "":
        return DEFAULT_TRACE_SETTLE_SECONDS
    try:
        return max(0.0, float(raw))
    except ValueError:
        return DEFAULT_TRACE_SETTLE_SECONDS


def _trace_reverify_seconds() -> float:
    """Extra quiescence, on top of the settle window, before a trace is frozen.

    See :data:`DEFAULT_TRACE_REVERIFY_SECONDS`: guards against Tempo surfacing a
    trace's spans out of order, which could otherwise freeze an incomplete trace
    that is missing a late-arriving ERROR span.
    """
    raw = os.getenv("PYTEST_TRACE_EXPORTER_TRACE_REVERIFY_SECONDS")
    if raw is None or raw == "":
        return DEFAULT_TRACE_REVERIFY_SECONDS
    try:
        return max(0.0, float(raw))
    except ValueError:
        return DEFAULT_TRACE_REVERIFY_SECONDS


def _trace_refetch_interval() -> float:
    """Minimum wall-clock between re-fetches of one still-unsettled trace.

    The render path re-reads an in-flight (unsettled) trace at most this often,
    serving its last shaped rows from cache in between, so render duration stays
    flat regardless of how many large sharded runs are in flight. Defaults to the
    settle window. These re-reads continue through the reverify window too (the
    trace stays unsettled until then), which is exactly what lets an out-of-order
    late span be observed before the trace is frozen — see
    :data:`DEFAULT_TRACE_REVERIFY_SECONDS`.
    """
    raw = os.getenv("PYTEST_TRACE_EXPORTER_TRACE_REFETCH_SECONDS")
    if raw is None or raw == "":
        return _trace_settle_seconds()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return _trace_settle_seconds()


# Count-quiescence settle tracking. A trace is "settled" (safe to memoize as
# immutable) only once its span count has stopped growing for ``settle_seconds``
# of wall-clock — NOT merely because its newest span is old. Sharded CI jobs run
# pytest-xdist across several worker PROCESSES that each flush their spans at
# staggered exit times, so one shard's trace keeps growing for minutes and its
# "newest span" can already be old while more spans are still arriving. Keying
# settle off count-quiescence (rather than span age) is what stops the exporter
# from memoizing a partial snapshot and freezing it (which capped sharded jobs
# at ~half their tests). Maps trace_id -> (last_seen_span_count, wall-clock time
# the count last changed).
_trace_growth_lock = threading.Lock()
_trace_growth: "OrderedDict[str, tuple[int, float]]" = OrderedDict()
# Bound the tracker so trace_ids that age out of the window before ever settling
# (rare) can't leak unboundedly; far above any real in-flight window.
_TRACE_GROWTH_MAX = 8192


def _trace_is_settled(
    trace_id: str,
    trace: dict,
    now: float,
    settle_seconds: float,
    reverify_seconds: float = 0.0,
) -> bool:
    """Return True once ``trace_id``'s span count has held steady for
    ``settle_seconds + reverify_seconds``.

    Records the current span count against the wall-clock time it last changed;
    the trace counts as settled only after that count has been stable for the
    full window. The first sighting never settles (we need a prior observation to
    know the count is steady) — that also costs one extra fetch for genuinely
    historical traces, which the raw/shaped caches absorb thereafter. Being
    called more than once per render is harmless: an unchanged count never resets
    the clock.

    ``reverify_seconds`` extends the required-stable window past the point the
    count first looks quiescent. Because the trace stays unsettled (and is thus
    re-read at the refetch cadence) throughout, spans that Tempo makes queryable
    out of order — e.g. a failing test's ERROR span surfacing after its
    neighbours — re-open the count before we freeze an incomplete snapshot. See
    :data:`DEFAULT_TRACE_REVERIFY_SECONDS`.
    """
    spans = trace.get("spans", [])
    span_count = len(spans) if isinstance(spans, list) else 0
    with _trace_growth_lock:
        prev = _trace_growth.get(trace_id)
        if prev is None:
            _trace_growth[trace_id] = (span_count, now)
            _trace_growth.move_to_end(trace_id)
            while len(_trace_growth) > _TRACE_GROWTH_MAX:
                _trace_growth.popitem(last=False)
            return False
        last_count, last_change = prev
        if span_count != last_count:
            last_change = now
        _trace_growth[trace_id] = (span_count, last_change)
        _trace_growth.move_to_end(trace_id)
        settled = (now - last_change) >= settle_seconds + reverify_seconds
        if settled:
            _trace_growth.pop(trace_id, None)
        return settled


def _store_trace(trace_id: str, trace: dict) -> None:
    """Memoize a settled (immutable) trace in the bounded raw-trace LRU."""
    max_entries = _trace_cache_max()
    max_bytes = _trace_cache_max_bytes()
    if max_entries == 0 or max_bytes == 0:
        return
    entry_bytes = _trace_cache_entry_bytes(trace)
    with _trace_cache_lock:
        global _trace_cache_bytes
        if not _trace_cache:
            _trace_cache_sizes.clear()
            _trace_cache_bytes = 0
        previous_size = _trace_cache_sizes.pop(trace_id, 0)
        _trace_cache_bytes = max(0, _trace_cache_bytes - previous_size)
        _trace_cache[trace_id] = trace
        _trace_cache_sizes[trace_id] = entry_bytes
        _trace_cache_bytes += entry_bytes
        _trace_cache.move_to_end(trace_id)
        while len(_trace_cache) > max_entries or _trace_cache_bytes > max_bytes:
            evicted_id, _ = _trace_cache.popitem(last=False)
            evicted_size = _trace_cache_sizes.pop(evicted_id, 0)
            _trace_cache_bytes = max(0, _trace_cache_bytes - evicted_size)


# Per-trace fetch failures, by reason, since start. The dominant reason is
# ``too_large``: Tempo returns HTTP 500 "response larger than the max (N vs
# 16777216)" when a trace exceeds the read-path gRPC message limit. Such a trace
# can NEVER be shaped, so the exporter silently drops it from both the run store
# and the roll-up — that is exactly how the biggest job (e.g. tests_torch's
# ~36 MB shard traces) vanishes from the Jobs table. Counting it by reason
# surfaces the loss on the CI Health dashboard instead of leaving it invisible.
_trace_fetch_errors_lock = threading.Lock()
_trace_fetch_errors: dict[str, int] = {}


def _classify_fetch_error(error: BaseException) -> str:
    """Bucket a trace-fetch exception into a low-cardinality reason label."""
    if isinstance(error, HTTPError):
        if error.code == 500:
            try:
                body = error.read().decode("utf-8", "replace")
            except Exception:
                body = ""
            if "larger than the max" in body or "trace too large" in body:
                return "too_large"
        return f"http_{error.code}"
    name = type(error).__name__.lower()
    if "timeout" in name:
        return "timeout"
    return "other"


def _record_trace_fetch_error(reason: str) -> None:
    with _trace_fetch_errors_lock:
        _trace_fetch_errors[reason] = _trace_fetch_errors.get(reason, 0) + 1


def _fetch_trace_with_settled(
    trace_id: str, base_url: str | None, now: float, settle_seconds: float
) -> tuple[dict | None, bool]:
    """Fetch one trace (Jaeger-shaped) and report whether it has settled.

    A settled trace is served from the raw-trace cache on later calls (and
    reported settled); an in-flight trace is re-fetched from Tempo every call so
    its later spans are picked up. The settle decision (count-quiescence) is made
    exactly once per fetch here, so the raw-trace and shaped caches stay
    consistent. Returns ``(None, False)`` when the fetch fails (retried later).
    """
    with _trace_cache_lock:
        cached = _trace_cache.get(trace_id)
        if cached is not None:
            _trace_cache.move_to_end(trace_id)  # mark most-recently-used
    if cached is not None:
        return cached, True

    if base_url is None:
        base_url = tempo_base_url()
    try:
        payload = _http_get_json(f"{base_url}/api/traces/{quote(trace_id, safe='')}")
    except Exception as error:
        _record_trace_fetch_error(_classify_fetch_error(error))
        return None, False
    if not isinstance(payload, dict):
        return None, False

    trace = tempo_trace_to_jaeger(trace_id, payload)
    # Enforce the repository boundary on the fetch-by-id path: /failure, /run
    # and /badge take a trace or run id straight from the query string, and
    # those endpoints are served on the public domain with no authentication in
    # front of them. Refusing the trace here means an id guessed or copied out
    # of a private run renders nothing, exactly as if it did not exist. This is
    # also the choke point for every search-driven caller, since they all reach
    # a trace's contents through get_trace.
    if not repository_allowed(trace_repository(trace)):
        return None, False
    settled = _trace_is_settled(
        trace_id, trace, now, settle_seconds, _trace_reverify_seconds()
    )
    if settled:
        _store_trace(trace_id, trace)
    return trace, settled


def get_trace(trace_id: str, base_url: str | None = None) -> dict | None:
    """Return one trace in the Jaeger-shaped dict, fetching from Tempo if needed.

    A trace is memoized (and thereafter served from cache) only once its span
    count has been stable for the settle window — see :func:`_trace_is_settled`.
    Until then every call re-fetches from Tempo so an in-flight run's later spans
    (e.g. the staggered xdist-worker flushes of a sharded job) are not lost. Used
    by the scrape loop (``fetch_traces``) and the ``/failure`` traceback view.
    """
    trace, _ = _fetch_trace_with_settled(
        trace_id, base_url, time.time(), _trace_settle_seconds()
    )
    return trace


def iter_traces(base_url: str | None = None) -> Iterator[dict]:
    """Yield the window's traces one at a time, fetched concurrently with a
    bounded number in flight.

    Streaming (rather than returning the whole list) is what keeps the exporter
    memory-flat: the caller shapes each trace into small rows and drops it, so
    peak residency is the in-flight window plus the small shaped rows — never
    every (multi-MB) trace at once. A bounded sliding window of `concurrency`
    outstanding fetches both parallelizes Tempo's I/O waits (get_trace is I/O
    bound and thread-safe) AND caps how many fetched-but-unconsumed traces
    buffer up while the caller shapes each one. A slow/failing trace drops to
    None instead of sinking the render; result order doesn't matter (metrics
    aggregate).
    """
    if base_url is None:
        base_url = tempo_base_url()
    limit = env_int("PYTEST_TRACE_EXPORTER_LIMIT", DEFAULT_LIMIT)
    lookback = os.getenv("PYTEST_TRACE_EXPORTER_LOOKBACK", DEFAULT_LOOKBACK)
    service_name = os.getenv("PYTEST_TRACE_EXPORTER_SERVICE_NAME", DEFAULT_SERVICE_NAME)

    end = int(time.time())
    start = end - parse_lookback_seconds(lookback)
    trace_ids, _ = search_all_trace_ids(base_url, service_name, start, end, limit)
    yield from _iter_traces_by_ids(trace_ids, base_url)


def _iter_traces_by_ids(
    trace_ids: list[str], base_url: str, *, workers: int | None = None
) -> Iterator[dict]:
    """Stream-fetch a known set of trace ids concurrently (bounded in flight).

    Shared by the window render (:func:`iter_traces`) and the on-demand /run
    drill-down. Streaming + a bounded sliding window keeps peak memory at the
    in-flight traces only — the caller shapes each into small rows and drops it.
    A slow/failed fetch drops to None rather than sinking the batch.
    """
    if not trace_ids:
        return
    workers = workers or env_int(
        "PYTEST_TRACE_EXPORTER_FETCH_CONCURRENCY", DEFAULT_FETCH_CONCURRENCY
    )
    workers = max(1, min(workers, len(trace_ids)))
    pending = iter(trace_ids)
    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="trace-fetch"
    ) as pool:
        inflight = {
            pool.submit(get_trace, tid, base_url) for tid in islice(pending, workers)
        }
        while inflight:
            done, inflight = wait(inflight, return_when=FIRST_COMPLETED)
            for future in done:
                # Refill the window before yielding so a fetch is always running.
                nxt = next(pending, None)
                if nxt is not None:
                    inflight.add(pool.submit(get_trace, nxt, base_url))
                try:
                    trace = future.result()
                except Exception:
                    trace = None
                if trace is not None:
                    yield trace


def fetch_traces() -> list[dict]:
    """Eager list of the window's traces. Kept for callers/tests; the metrics
    render streams via :func:`iter_traces` to avoid materialising them all."""
    return list(iter_traces())


# ---------------------------------------------------------------------------
# Shaped-window cache — lets the render assemble the COMPLETE window cheaply.
#
# With complete enumeration the window can hold ~1500 traces/hr; keeping that
# many raw multi-MB traces resident is infeasible (~5 GiB). But each trace's
# *shaped* result — the small (trace_info, rows) tuple the extractors consume —
# is orders of magnitude smaller. So we memoize the shaped result by trace_id.
# Each render then rebuilds the whole window from this cache and only fetches the
# traces it must this cycle, instead of re-fetching the entire window.
#
# We cache the shape of EVERY trace we fetch, settled or not — keyed by
# ``_shaped_meta[trace_id] = (settled, last_fetch_wall)``. A settled trace's
# shape is immutable and served forever. A still-in-flight (unsettled) trace's
# shape is served too, but re-fetched at most once per :func:`_trace_refetch_interval`
# (its rows refreshed as later xdist-worker spans arrive). Caching unsettled
# shapes — rather than re-fetching every in-flight trace each render — is what
# keeps render duration flat under load: an earlier version re-read every
# unsettled multi-MB trace every cycle and the render time spiralled (15s->120s+)
# as concurrent sharded runs piled up.
# ---------------------------------------------------------------------------

# A shaped trace: the (trace_info, rows) pair extract_trace_rows returns. Kept
# loose (tuple[dict, list]) at runtime to avoid PEP 604 unions in an eagerly
# evaluated alias; the precise element types live on extract_trace_rows.
ShapedEntry = tuple[dict, list]

_shaped_cache_lock = threading.Lock()
_shaped_cache: "OrderedDict[str, ShapedEntry]" = OrderedDict()
_shaped_cache_sizes: dict[str, int] = {}
_shaped_cache_bytes = 0
# Per-trace settle/freshness metadata, guarded by ``_shaped_cache_lock`` and kept
# in lockstep with ``_shaped_cache`` (evicted/cleared together). Maps trace_id ->
# (settled, last_fetch_wall_clock). ``settled`` traces are never re-fetched;
# unsettled ones are re-fetched only once their ``last_fetch`` is older than the
# re-fetch interval.
_shaped_meta: dict[str, tuple[bool, float]] = {}
# Sized to comfortably cover well over an hour of CI volume so a run's shards
# survive in the cache until the run settles, even when their completion spans
# longer than the lookback window.
DEFAULT_SHAPED_CACHE_MAX = 8192
DEFAULT_SHAPED_CACHE_MAX_BYTES = 384 * 1024 * 1024
# How many not-yet-seen traces a single render is allowed to fetch+shape. This
# bounds per-cycle Tempo load and the cold-start/restart burst (when the shaped
# cache is empty the whole window is "new"); deferred traces stay in the window
# and are picked up over the next few renders. A run only emits its roll-up once
# settled, by which point its deferred shards have been fetched, so the cap
# never truncates a settled run's totals.
DEFAULT_MAX_NEW_FETCH_PER_RENDER = 600

# Observability for the render/self-metrics: stats from the most recent
# enumeration pass (updated by :func:`_iter_window_shaped`).
_enumeration_lock = threading.Lock()
_last_enumeration_total = 0
_last_enumeration_truncated = False
_last_enumeration_deferred = 0
# Trace ids whose per-test rows were emitted as "new" on the PREVIOUS render.
# Re-emitting them once more (while they are now cheap cache hits) guarantees a
# freshly-seen trace's high-cardinality series appears in at least two published
# payloads — so a Prometheus scrape can't miss it in the gap between the render
# that first saw it and the next republish. Touched only by the single render
# thread.
_previous_new_ids: set[str] = set()


def _shaped_cache_max() -> int:
    return max(
        0, env_int("PYTEST_TRACE_EXPORTER_SHAPED_CACHE_MAX", DEFAULT_SHAPED_CACHE_MAX)
    )


def _shaped_cache_max_bytes() -> int:
    return max(
        0,
        env_int(
            "PYTEST_TRACE_EXPORTER_SHAPED_CACHE_MAX_BYTES",
            DEFAULT_SHAPED_CACHE_MAX_BYTES,
        ),
    )


def _max_new_fetch_per_render() -> int:
    return max(
        1,
        env_int(
            "PYTEST_TRACE_EXPORTER_MAX_NEW_FETCH_PER_RENDER",
            DEFAULT_MAX_NEW_FETCH_PER_RENDER,
        ),
    )


# In-RAM bytes of a shaped entry per byte of its compact JSON. Measured with
# tracemalloc on five prod traces (24 to 17,933 rows, interned strings):
# 1.20-1.38. The raw-trace factor (4) made the shaped budget hold a third of
# what it was sized for: a 17,933-row shard took 11.6 MiB but was charged 38.
_SHAPED_RAM_OVERHEAD = 1.5


def _shaped_entry_bytes(entry: ShapedEntry) -> int:
    """Approximate resident bytes of a shaped (trace_info, rows) tuple.

    Like :func:`_trace_cache_entry_bytes`, a cheap serialized-size proxy scaled
    to the in-RAM footprint, with the factor measured for shaped rows (see
    :data:`_SHAPED_RAM_OVERHEAD`) rather than for raw parsed traces.
    """
    try:
        serialized = len(
            json.dumps(entry, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        )
    except (TypeError, ValueError):
        return 0
    return int(serialized * _SHAPED_RAM_OVERHEAD)


def _store_shaped(
    trace_id: str, entry: ShapedEntry, settled: bool, fetched_at: float
) -> None:
    """Memoize a shaped trace and record its settle/freshness metadata.

    Both settled and still-in-flight shapes are cached; ``settled`` and
    ``fetched_at`` (recorded in :data:`_shaped_meta`, kept in lockstep with the
    cache) let the render decide whether a trace may be served as-is or is due
    for a bounded re-fetch.
    """
    max_entries = _shaped_cache_max()
    max_bytes = _shaped_cache_max_bytes()
    if max_entries == 0 or max_bytes == 0:
        return
    entry_bytes = _shaped_entry_bytes(entry)
    with _shaped_cache_lock:
        global _shaped_cache_bytes
        if not _shaped_cache:
            _shaped_cache_sizes.clear()
            _shaped_meta.clear()
            _shaped_cache_bytes = 0
        previous_size = _shaped_cache_sizes.pop(trace_id, 0)
        _shaped_cache_bytes = max(0, _shaped_cache_bytes - previous_size)
        _shaped_cache[trace_id] = entry
        _shaped_cache_sizes[trace_id] = entry_bytes
        _shaped_meta[trace_id] = (settled, fetched_at)
        _shaped_cache_bytes += entry_bytes
        _shaped_cache.move_to_end(trace_id)
        while len(_shaped_cache) > max_entries or _shaped_cache_bytes > max_bytes:
            evicted_id, _ = _shaped_cache.popitem(last=False)
            evicted_size = _shaped_cache_sizes.pop(evicted_id, 0)
            _shaped_meta.pop(evicted_id, None)
            _shaped_cache_bytes = max(0, _shaped_cache_bytes - evicted_size)


def _fetch_and_shape(
    trace_id: str, base_url: str, settle_seconds: float, now: float
) -> ShapedEntry | None:
    """Fetch a trace, shape it, and memoize the shape with its settle state.

    Returns the shaped entry, or ``None`` if the fetch failed (the id is then
    retried — or its prior cached shape re-served — on a later render). The
    shape is cached whether or not the trace has settled; an unsettled trace's
    entry is refreshed on its next bounded re-fetch as later spans arrive.
    """
    trace, settled = _fetch_trace_with_settled(trace_id, base_url, now, settle_seconds)
    if trace is None:
        return None
    entry = extract_trace_rows(trace)
    _store_shaped(trace_id, entry, settled, now)
    return entry


def _iter_window_shaped(
    base_url: str | None = None,
) -> Iterator[tuple[dict[str, str | int], list[dict[str, str | float]], bool]]:
    """Yield the window's shaped traces, minus any private internal clone.

    Enforced on the way out rather than in the search selector because the
    shaped cache outlives any one render: a trace shaped before the filter was
    configured is served straight from cache without going near Tempo. Checking
    here means no render can emit an internal repository, whatever the cache
    happens to hold.
    """
    for trace_info, rows, is_new in _iter_window_shaped_all(base_url):
        if repository_allowed(str(trace_info.get("repository", ""))):
            yield trace_info, rows, is_new


def _iter_window_shaped_all(
    base_url: str | None = None,
) -> Iterator[tuple[dict[str, str | int], list[dict[str, str | float]], bool]]:
    """Yield ``(trace_info, rows, is_new)`` for the COMPLETE enumerated window.

    A trace is (re-)fetched this render only if it is not yet cached, or it is
    still in-flight (unsettled) and its last fetch is older than
    :func:`_trace_refetch_interval`. Everything else — settled shapes, and
    unsettled shapes fetched recently — is served straight from the shaped cache
    with ``is_new=False`` and costs no Tempo round-trip. This bounded re-fetch
    cadence is what keeps render duration flat under load: an in-flight sharded
    trace is re-read at most once per interval (picking up its later xdist-worker
    spans), not on every render. Fetches are concurrent and capped at
    :func:`_max_new_fetch_per_render`; any id past the cap is deferred — its
    prior cached shape, if any, is still served so the window stays complete.
    ``is_new`` (set for traces actually fetched this render) lets the caller emit
    the high-cardinality per-test series only when a trace's rows may have
    changed, keeping the payload small while the roll-ups see the whole window.
    """
    if base_url is None:
        base_url = tempo_base_url()
    limit = env_int("PYTEST_TRACE_EXPORTER_LIMIT", DEFAULT_LIMIT)
    lookback = os.getenv("PYTEST_TRACE_EXPORTER_LOOKBACK", DEFAULT_LOOKBACK)
    service_name = os.getenv("PYTEST_TRACE_EXPORTER_SERVICE_NAME", DEFAULT_SERVICE_NAME)
    settle_seconds = _trace_settle_seconds()
    refetch_interval = _trace_refetch_interval()
    now = time.time()

    end = int(now)
    start = end - parse_lookback_seconds(lookback)
    with _render_phase("tempo_search"):
        trace_ids, truncated = search_all_trace_ids(
            base_url, service_name, start, end, limit
        )

    # Partition the window. ``need_fetch`` = never seen, or in-flight and due for
    # a bounded re-read; ``have_entry`` = any id we hold a (possibly stale) shape
    # for, so a deferred or fetch-failed id can still be served from cache.
    # ``job_due`` = a finished job's trace whose copy predates the job's end
    # (see completed_job_results_extracted); read first, ahead of the cadence,
    # because its job's results are held until it is.
    need_fetch: list[str] = []
    job_due: list[str] = []
    have_entry: set[str] = set()
    with _job_refetch_due_lock:
        refetch_due = dict(_job_refetch_due)
    with _shaped_cache_lock:
        for trace_id in trace_ids:
            entry = _shaped_cache.get(trace_id)
            if entry is None:
                need_fetch.append(trace_id)
                continue
            have_entry.add(trace_id)
            settled, last_fetch = _shaped_meta.get(trace_id, (False, 0.0))
            not_before = refetch_due.get(trace_id)
            if (
                not settled
                and not_before is not None
                and now >= not_before > last_fetch
            ):
                job_due.append(trace_id)
            elif not settled and (now - last_fetch) >= refetch_interval:
                need_fetch.append(trace_id)
            else:
                _shaped_cache.move_to_end(trace_id)
    need_fetch = job_due + need_fetch

    max_new = _max_new_fetch_per_render()
    to_fetch = need_fetch[:max_new]
    to_fetch_set = set(to_fetch)
    deferred = len(need_fetch) - len(to_fetch)

    # Serve from cache every windowed trace we are NOT re-fetching this render —
    # settled, fresh-unsettled, and stale-but-deferred alike (a stale shape keeps
    # the window complete until a later render refreshes it).
    serve_cached = [
        tid for tid in trace_ids if tid in have_entry and tid not in to_fetch_set
    ]

    with _enumeration_lock:
        global _last_enumeration_total, _last_enumeration_truncated
        global _last_enumeration_deferred
        _last_enumeration_total = len(trace_ids)
        _last_enumeration_truncated = truncated
        _last_enumeration_deferred = deferred
    _set_render_count("window", len(trace_ids))
    _set_render_count("cached", len(serve_cached))
    _set_render_count("fetched", len(to_fetch))
    _set_render_count("deferred", deferred)
    _set_render_count("job_refetch", len(job_due))

    # Yield the cache hits first (no I/O), then stream the fetched ones.
    for trace_id in serve_cached:
        with _shaped_cache_lock:
            entry = _shaped_cache.get(trace_id)
        if entry is not None:
            yield entry[0], entry[1], False

    if not to_fetch:
        return

    workers = max(
        1,
        min(
            env_int(
                "PYTEST_TRACE_EXPORTER_FETCH_CONCURRENCY", DEFAULT_FETCH_CONCURRENCY
            ),
            len(to_fetch),
        ),
    )
    pending = iter(to_fetch)
    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="trace-fetch"
    ) as pool:
        inflight = {
            pool.submit(_fetch_and_shape, tid, base_url, settle_seconds, now): tid
            for tid in islice(pending, workers)
        }
        while inflight:
            done, _ = wait(inflight, return_when=FIRST_COMPLETED)
            for future in done:
                trace_id = inflight.pop(future)
                nxt = next(pending, None)
                if nxt is not None:
                    inflight[
                        pool.submit(
                            _fetch_and_shape, nxt, base_url, settle_seconds, now
                        )
                    ] = nxt
                try:
                    entry = future.result()
                except Exception:
                    entry = None
                if entry is not None:
                    yield entry[0], entry[1], True
                    continue
                _add_render_count("fetch_failed", 1)
                if trace_id in have_entry:
                    # Fetch failed but we hold a prior shape — serve it (stale,
                    # not new) rather than dropping the trace from the window.
                    with _shaped_cache_lock:
                        cached = _shaped_cache.get(trace_id)
                    if cached is not None:
                        yield cached[0], cached[1], False


def fetch_resource_records() -> list[dict[str, str | float | int]]:
    resource_metrics_file = Path(
        os.getenv("PYTEST_RESOURCE_METRICS_FILE", DEFAULT_RESOURCE_METRICS_FILE)
    )
    if not resource_metrics_file.exists():
        return []

    records: list[dict[str, str | float | int]] = []
    with resource_metrics_file.open(encoding="utf-8") as input_file:
        for line in input_file:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                records.append(payload)
    return records


def github_pr_html_url(repository: str, pr: str) -> str:
    if not repository or not pr:
        return ""
    return f"https://github.com/{repository}/pull/{quote(pr, safe='')}"


def repository_from_pr_url(pr_url: str) -> str:
    parsed = urlparse(pr_url)
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) >= 4 and parts[2] == "pull":
        return f"{parts[0]}/{parts[1]}"
    return ""


def checks_out_own_commit(ci_event: str) -> bool:
    """Runs whose GITHUB_SHA is main, not the code under test: run-slow
    (issue_comment) and targeted reruns (workflow_dispatch). Their
    service.version is the commit the job checked out."""
    return ci_event == RUN_SLOW_CI_EVENT or ci_event.startswith(RERUN_CI_EVENT_PREFIX)


def github_api_token() -> str | None:
    """The dashboard App's installation token, else the first token env set."""
    return (
        github_app.read_token(("PYTEST_GITHUB_TOKEN", "GITHUB_TOKEN", "GH_TOKEN"))
        or None
    )


def github_cache_ttl_seconds() -> float:
    raw = os.getenv("PYTEST_TRACE_EXPORTER_GITHUB_CACHE_SECONDS")
    if raw is None or raw == "":
        return DEFAULT_GITHUB_CACHE_SECONDS
    try:
        return max(0.0, float(raw))
    except ValueError:
        return DEFAULT_GITHUB_CACHE_SECONDS


def parse_github_timestamp(value: str) -> float | None:
    """Parse a GitHub ISO-8601 timestamp (e.g. '2024-01-02T03:04:05Z') to epoch seconds."""
    if not value:
        return None
    cleaned = value.replace("Z", "+00:00")
    try:
        from datetime import datetime

        return datetime.fromisoformat(cleaned).timestamp()
    except ValueError:
        return None


def _github_api_get(api_url: str, timeout: float = 5.0) -> object:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "transformersci-trace-exporter",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    token = github_api_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(api_url, headers=headers)
    started = time.monotonic()
    try:
        with urlopen(request, timeout=timeout) as response:
            _observe_github_rate_limit(getattr(response, "headers", None))
            body = response.read()
    except HTTPError as error:
        _observe_github_rate_limit(getattr(error, "headers", None))
        _observe_upstream_request("github", "error", time.monotonic() - started, 0)
        raise
    except Exception:
        _observe_upstream_request("github", "error", time.monotonic() - started, 0)
        raise
    _observe_upstream_request("github", "ok", time.monotonic() - started, len(body))
    return json.loads(body)


def _github_graphql(query: str, timeout: float = 20.0) -> dict:
    """POST one GraphQL query with the read token; returns its ``data``."""
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "transformersci-trace-exporter",
    }
    token = github_api_token()
    if not token:
        raise ValueError("GitHub token unavailable")
    headers["Authorization"] = f"Bearer {token}"
    api_base = os.getenv("PYTEST_GITHUB_API_URL", DEFAULT_GITHUB_API_URL).rstrip("/")
    request = Request(
        f"{api_base}/graphql",
        data=json.dumps({"query": query}).encode(),
        headers=headers,
        method="POST",
    )
    started = time.monotonic()
    try:
        with urlopen(request, timeout=timeout) as response:
            _observe_github_rate_limit(getattr(response, "headers", None))
            body = response.read()
    except Exception:
        _observe_upstream_request("github", "error", time.monotonic() - started, 0)
        raise
    _observe_upstream_request("github", "ok", time.monotonic() - started, len(body))
    reply = json.loads(body)
    if reply.get("errors"):
        raise RuntimeError(reply["errors"][0].get("message") or "GraphQL error")
    return reply.get("data") or {}


def _github_write(method: str, path: str, payload: dict) -> object:
    """An issue write (every caller is one) as the dashboard App, never a
    person's token: the issue is the App's. When the App cannot mint a token
    with Issues: write, the write fails and the caller says so."""
    token = github_app.issue_write_token()
    if not token:
        raise ValueError("GitHub App issue token unavailable")
    api_base = os.getenv("PYTEST_GITHUB_API_URL", DEFAULT_GITHUB_API_URL).rstrip("/")
    request = Request(
        f"{api_base}/repos/{related_issues.REPOSITORY}/{path}",
        data=json.dumps(payload).encode(),
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "transformersci-trace-exporter",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        method=method,
    )
    with urlopen(request, timeout=30) as response:
        return json.loads(response.read(64 * 1024))


def _github_create_issue(title: str, body: str) -> object:
    return _github_write(
        "POST", "issues", {"title": title, "body": body, "labels": ["bug"]}
    )


def _github_reopen_issue(number: int, login: str) -> None:
    """Reopen, then say who did: GitHub shows the dashboard App as the actor."""
    issue = _github_write("PATCH", f"issues/{number}", {"state": "open"})
    if not isinstance(issue, dict) or issue.get("state") != "open":
        raise ValueError("GitHub did not reopen the issue")
    try:
        _github_write("POST", f"issues/{number}/comments", {"body": reopen_line(login)})
    except Exception as error:  # reopened all the same
        llm.log_failure("reopen-comment", f"#{number}", error)


def search_github_issues(query: str, *, sort: str = "created", limit: int = 20) -> list:
    """GitHub issue/PR search, newest first (one page)."""
    api_base_url = os.getenv("PYTEST_GITHUB_API_URL", DEFAULT_GITHUB_API_URL).rstrip(
        "/"
    )
    params = urlencode({"q": query, "sort": sort, "order": "desc", "per_page": limit})
    data = _github_api_get(f"{api_base_url}/search/issues?{params}")
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise ValueError("Invalid GitHub search response")
    if data.get("incomplete_results"):
        raise ValueError("GitHub search is temporarily incomplete")
    return data["items"]


def fetch_github_pr_reviews(repository: str, pr: str) -> list[str]:
    """Return GitHub logins that have submitted a review on the PR.

    Used to enrich `pytest_pr_info` so the dashboard can show actual reviewers
    in addition to pending `requested_reviewers`.
    """
    api_base_url = os.getenv("PYTEST_GITHUB_API_URL", DEFAULT_GITHUB_API_URL).rstrip(
        "/"
    )
    api_url = (
        f"{api_base_url}/repos/{quote(repository, safe='/')}/pulls/"
        f"{quote(pr, safe='')}/reviews"
    )
    try:
        payload = _github_api_get(api_url)
    except Exception:
        return []
    if not isinstance(payload, list):
        return []
    logins: list[str] = []
    seen: set[str] = set()
    for review in payload:
        if not isinstance(review, dict):
            continue
        user = review.get("user")
        login = user.get("login") if isinstance(user, dict) else None
        if isinstance(login, str) and login and login not in seen:
            seen.add(login)
            logins.append(login)
    return logins


def fetch_github_pr_info(repository: str, pr: str) -> dict[str, str]:
    api_base_url = os.getenv("PYTEST_GITHUB_API_URL", DEFAULT_GITHUB_API_URL).rstrip(
        "/"
    )
    api_url = (
        f"{api_base_url}/repos/{quote(repository, safe='/')}/pulls/{quote(pr, safe='')}"
    )
    payload = _github_api_get(api_url)
    if not isinstance(payload, dict):
        raise ValueError("GitHub API returned a non-object payload")

    user = payload.get("user")
    author = user.get("login") if isinstance(user, dict) else ""
    html_url = payload.get("html_url")
    title = payload.get("title")
    state = payload.get("state")
    # A "closed" PR is either merged or abandoned; GitHub's `merged` boolean is
    # the only way to tell, so carry it through to distinguish the two downstream.
    is_merged = payload.get("merged") is True
    head = payload.get("head")
    commit_sha = head.get("sha") if isinstance(head, dict) else ""
    created_at = payload.get("created_at")
    labels = clean_pr_labels(payload.get("labels"))
    new_model = any(label["name"].casefold() == "new model" for label in labels)

    pending: list[str] = []
    requested = payload.get("requested_reviewers")
    if isinstance(requested, list):
        for entry in requested:
            if isinstance(entry, dict):
                login = entry.get("login")
                if isinstance(login, str) and login:
                    pending.append(login)
    submitted = fetch_github_pr_reviews(repository, pr)
    seen: set[str] = set()
    merged: list[str] = []
    for login in submitted + pending:
        if login not in seen:
            seen.add(login)
            merged.append(login)
    reviewers = ",".join(merged)
    category = pr_category(labels, title if isinstance(title, str) else "")
    try:
        paths = pr_changed_paths(repository, pr, payload.get("changed_files"))
    except Exception:
        # File metadata is optional; a failed lookup should not hide the PR.
        paths = None
    if category != "New model" and python_changes_only_in_tests(paths):
        # What the PR touches beats what its title or labels say it is.
        category = "Tests"
    elif (
        category == "Other"
        and paths
        and all(path.startswith(".github/") for path in paths)
    ):
        category = "CI/infra"

    return {
        "author": author if isinstance(author, str) else "",
        "commit_sha": commit_sha if isinstance(commit_sha, str) else "",
        "created_at": created_at if isinstance(created_at, str) else "",
        "html_url": html_url
        if isinstance(html_url, str)
        else github_pr_html_url(repository, pr),
        "merged": "true" if is_merged else "false",
        "new_model": "true" if new_model else "false",
        "category": category,
        "labels_json": json.dumps(labels, separators=(",", ":")),
        "reviewers": reviewers,
        "state": state if isinstance(state, str) else "",
        "title": _emojize(title) if isinstance(title, str) else "",
    }


def clean_pr_labels(raw: object) -> list[dict[str, str]]:
    """Keep the small, displayable part of GitHub's PR label payload."""
    labels = []
    for item in raw[:30] if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        color = item.get("color")
        if not isinstance(name, str) or not name.strip():
            continue
        labels.append(
            {
                "name": name.strip()[:80],
                "color": color.lower()
                if isinstance(color, str) and re.fullmatch(r"[0-9a-fA-F]{6}", color)
                else "6b7280",
            }
        )
    return labels


def pr_category(labels: list[dict[str, str]], title: str) -> str:
    """Give sparse GitHub labels priority, then use conservative title cues."""
    names = {label["name"].casefold() for label in labels}
    if "new model" in names:
        return "New model"
    if names & {"github_actions", "testing", "deployment", "infrastructure"}:
        return "CI/infra"
    if names & {"documentation", "good first documentation"}:
        return "Docs"
    if names & {"bug", "fixme"}:
        return "Bugfix"
    if names & {"feature request", "high-level feature"}:
        return "Feature"
    if names & {"performance", "optimization", "benchmarks"}:
        return "Performance"
    if re.search(
        r"\b(?:ci|github actions|circleci|workflow|docker|runner|pytest)\b", title, re.I
    ):
        return "CI/infra"
    if re.search(
        r"\b(?:fix|fixes|bug|flaky|regression|resolve|correct)\b", title, re.I
    ):
        return "Bugfix"
    if re.search(r"\b(?:docs?|documentation|readme)\b", title, re.I):
        return "Docs"
    if re.search(r"\b(?:add|support|introduce|implement|enable)\b", title, re.I):
        return "Feature"
    if re.search(
        r"\b(?:refactor|cleanup|remove|rename|separate|migrate)\b", title, re.I
    ):
        return "Refactor"
    return "Other"


def pr_changed_paths(
    repository: str, pr: str, changed_files: object
) -> list[str] | None:
    """Every path a PR touches (renames count both sides), or None when the
    list cannot be read in full: a partial list must never classify a PR."""
    if isinstance(changed_files, int) and not isinstance(changed_files, bool):
        if not 0 < changed_files <= 3000:
            return None
    else:
        changed_files = None

    api_base = os.getenv("PYTEST_GITHUB_API_URL", DEFAULT_GITHUB_API_URL).rstrip("/")
    files_url = (
        f"{api_base}/repos/{quote(repository, safe='/')}/pulls/"
        f"{quote(pr, safe='')}/files"
    )
    paths: list[str] = []
    seen = 0
    for page in range(1, 31):
        payload = _github_api_get(f"{files_url}?per_page=100&page={page}")
        if not isinstance(payload, list) or not payload or len(payload) > 100:
            return None
        for file in payload:
            if not isinstance(file, dict):
                return None
            path = file.get("filename")
            previous_path = file.get("previous_filename")
            if not isinstance(path, str):
                return None
            paths.append(path)
            if previous_path is not None:
                if not isinstance(previous_path, str):
                    return None
                paths.append(previous_path)
        seen += len(payload)
        if changed_files is not None:
            if seen == changed_files:
                return paths
            if seen > changed_files:
                return None
        if len(payload) < 100:
            return paths if changed_files is None else None
    return None


def pr_changes_only_in_github(repository: str, pr: str, changed_files: object) -> bool:
    """Confirm that every changed path in a PR is under .github/."""
    paths = pr_changed_paths(repository, pr, changed_files)
    return bool(paths) and all(path.startswith(".github/") for path in paths)


def python_changes_only_in_tests(paths: list[str] | None) -> bool:
    """A PR whose Python changes are all under tests/ (other files may change)."""
    python = [path for path in paths or [] if path.endswith(".py")]
    return bool(python) and all(path.startswith("tests/") for path in python)


_pr_info_cache_lock = threading.Lock()
_cached_pr_info: dict[tuple[str, str], tuple[float, dict[str, str]]] = {}
# A closed or merged PR's labels, title and files rarely change: re-reading its
# PR, reviews and changed files (3+ GitHub calls) every 5 minutes is waste.
PR_INFO_CLOSED_CACHE_SECONDS = 3600.0
# Page requests (the PR header's labels, polled every minute per open page) are
# served an older value at once while it is refreshed in the background.
PR_INFO_STALE_SECONDS = 6 * 3600.0
_pr_info_refreshing: set[tuple[str, str]] = set()
_pr_info_refresh_pool = ThreadPoolExecutor(
    max_workers=4, thread_name_prefix="pr-info-refresh"
)


def _pr_info_fresh_seconds(payload: dict[str, str]) -> float:
    ttl = github_cache_ttl_seconds()
    if ttl > 0 and (
        payload.get("state") == "closed" or payload.get("merged") == "true"
    ):
        return max(ttl, PR_INFO_CLOSED_CACHE_SECONDS)
    return ttl


# GitHub lookups a render needs (run activity, PR metadata) are independent
# round-trips of ~0.5s each; made one after another they cost ~10s per render.
DEFAULT_GITHUB_PREFETCH_CONCURRENCY = 8


def _prefetch_concurrently(
    fetch: Callable[..., object], calls: list[tuple[str, ...]]
) -> None:
    """Warm a cached GitHub fetcher for every call at once.

    The caller then walks its own loop unchanged and every lookup is a cache
    hit. Errors are the fetcher's to handle (both cached fetchers degrade to a
    fallback); anything else is swallowed so a prefetch can never fail a
    render — the serial loop simply fetches what is still missing.
    """
    calls = list(dict.fromkeys(calls))
    workers = min(
        len(calls),
        max(
            1,
            env_int(
                "PYTEST_TRACE_EXPORTER_GITHUB_PREFETCH_CONCURRENCY",
                DEFAULT_GITHUB_PREFETCH_CONCURRENCY,
            ),
        ),
    )
    if workers <= 1:
        return

    def _one(args: tuple[str, ...]) -> None:
        try:
            fetch(*args)
        except Exception:
            pass

    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="github-prefetch"
    ) as pool:
        list(pool.map(_one, calls))


def fetch_github_pr_info_cached(repository: str, pr: str) -> dict[str, str]:
    key = (repository, pr)
    now = time.monotonic()
    with _pr_info_cache_lock:
        cached = _cached_pr_info.get(key)
        if cached is not None:
            cached_at, payload = cached
            if now - cached_at < _pr_info_fresh_seconds(payload):
                return dict(payload)

    fallback = {
        "author": "",
        "commit_sha": "",
        "created_at": "",
        "html_url": github_pr_html_url(repository, pr),
        "merged": "",
        "new_model": "",
        "category": "",
        "labels_json": "[]",
        "reviewers": "",
        "state": "",
        "title": "",
    }
    try:
        payload = fetch_github_pr_info(repository, pr)
    except Exception:
        payload = fallback

    with _pr_info_cache_lock:
        _cached_pr_info[key] = (now, dict(payload))
    return dict(payload)


def fetch_github_pr_info_swr(repository: str, pr: str) -> dict[str, str]:
    """``fetch_github_pr_info_cached`` for page requests: once a PR was read, an
    expired value is returned at once and refreshed in the background (one
    refresh per PR at a time); only a PR never read, or read over
    ``PR_INFO_STALE_SECONDS`` ago, waits on GitHub. A failed refresh keeps the
    last good value rather than the empty fallback."""
    key = (repository, pr)
    now = time.monotonic()
    with _pr_info_cache_lock:
        cached = _cached_pr_info.get(key)
        if cached is not None and github_cache_ttl_seconds() > 0:
            cached_at, payload = cached
            age = now - cached_at
            if age < _pr_info_fresh_seconds(payload):
                return dict(payload)
            # The fallback after a failed read has no state: retry it in the request.
            if age < PR_INFO_STALE_SECONDS and payload.get("state"):
                if key not in _pr_info_refreshing:
                    _pr_info_refreshing.add(key)
                    _pr_info_refresh_pool.submit(_refresh_pr_info, key)
                return dict(payload)
    return fetch_github_pr_info_cached(repository, pr)


def _refresh_pr_info(key: tuple[str, str]) -> None:
    try:
        payload = fetch_github_pr_info(*key)
        with _pr_info_cache_lock:
            _cached_pr_info[key] = (time.monotonic(), dict(payload))
    except Exception as error:  # the old value keeps being served
        print(
            f"[trace-exporter] background refresh of PR {key[0]}#{key[1]} failed: {error!r}",
            file=sys.stderr,
            flush=True,
        )
    finally:
        with _pr_info_cache_lock:
            _pr_info_refreshing.discard(key)


def github_commit_html_url(repository: str, sha: str) -> str:
    if not repository or not sha:
        return ""
    return f"https://github.com/{repository}/commit/{quote(sha, safe='')}"


def github_run_html_url(repository: str, run_id: str) -> str:
    """Return the GitHub Actions URL for an exporter run_id ("{db_id}:{attempt}").

    The run id every metric is keyed on is not a URL, and a Grafana data link
    cannot split the ":attempt" suffix off, so the ready-made link has to be a
    label. Lets the daily overview's Past Runs table point at the workflow run
    the way ``html_url`` points at the commit. Returns "" when the repository or
    the run's database id is missing.
    """
    if not repository:
        return ""
    run_db_id, run_attempt = split_run_id(run_id)
    if not run_db_id:
        return ""
    base = f"https://github.com/{repository}/actions/runs/{quote(run_db_id, safe='')}"
    if run_attempt:
        return f"{base}/attempts/{quote(run_attempt, safe='')}"
    return base


# The Test page's Summary and Traceback panels need the same trace on the same
# page load. The raw-trace memo does not help: a trace opened once is seen once
# and never settles into it. So /failure keeps just the trace's process tags
# (a few KB, all failure_context reads) for a few minutes, and the two panels
# share one fetch while it is in flight. A follower waits as long as a slow
# Tempo read can take before fetching on its own.
FAILURE_CONTEXT_TTL_SECONDS = 300.0
FAILURE_FETCH_WAIT_SECONDS = 60.0
_failure_processes: OrderedDict[str, tuple[float, dict]] = OrderedDict()
_failure_fetches: dict[str, tuple[threading.Event, list]] = {}
_failure_processes_lock = threading.Lock()


def remember_trace_processes(trace_id: str, trace: dict | None) -> None:
    processes = (trace or {}).get("processes")
    if not isinstance(processes, dict):
        return
    with _failure_processes_lock:
        _failure_processes[trace_id] = (
            time.monotonic() + FAILURE_CONTEXT_TTL_SECONDS,
            {"processes": processes},
        )
        _failure_processes.move_to_end(trace_id)
        while len(_failure_processes) > 256:
            _failure_processes.popitem(last=False)


def recent_trace_processes(trace_id: str) -> dict | None:
    with _failure_processes_lock:
        entry = _failure_processes.get(trace_id)
    return entry[1] if entry and entry[0] > time.monotonic() else None


def fetch_failure_trace(trace_id: str) -> dict | None:
    """get_trace, shared by concurrent /failure and /failure/context requests
    for one trace (one Tempo fetch per page load, whichever panel asks first),
    publishing the trace's process tags for later context requests."""
    with _failure_processes_lock:
        flight = _failure_fetches.get(trace_id)
        leader = flight is None
        if leader:
            flight = _failure_fetches[trace_id] = (threading.Event(), [])
    done, result = flight
    if not leader:
        if done.wait(FAILURE_FETCH_WAIT_SECONDS) and result:
            return result[0]
        return get_trace(trace_id)
    try:
        trace = get_trace(trace_id)
        result.append(trace)
        remember_trace_processes(trace_id, trace)
        return trace
    finally:
        with _failure_processes_lock:
            _failure_fetches.pop(trace_id, None)
        done.set()


def failure_context_trace(trace_id: str) -> dict | None:
    """What /failure/context reads: the memoized trace, the process tags a
    recent /failure kept, or else a fetch shared with /failure."""
    with _trace_cache_lock:
        trace = _trace_cache.get(trace_id)
    if trace is not None:
        return trace
    return recent_trace_processes(trace_id) or fetch_failure_trace(trace_id)


# The Hugging Face 🤗 (huggingface.co's logo artwork) as every page's icon:
# browsers ask exporter pages for /favicon.ico, and the ingress sends Grafana's
# own icon paths here too, so Grafana and exporter tabs look the same.
_ICON_DIR = Path(__file__).parent
FAVICONS: dict[str, bytes] = {
    "/favicon.ico": (_ICON_DIR / "favicon-32.png").read_bytes(),
    "/public/build/img/fav32.png": (_ICON_DIR / "favicon-32.png").read_bytes(),
    "/public/build/img/apple-touch-icon.png": (
        _ICON_DIR / "favicon-180.png"
    ).read_bytes(),
}


def test_span_facts(trace: dict | None, test_nodeid: str) -> dict[str, object]:
    """What the Test page shows from the test's own span: status, duration,
    start time and device memory. With several spans for the node (reruns),
    a failing one wins, then the latest. Missing values are simply absent."""
    best: tuple[int, int, dict] | None = None
    spans = (trace or {}).get("spans")
    for span in spans if isinstance(spans, list) else []:
        if not isinstance(span, dict):
            continue
        tags = tag_map(span.get("tags", []))
        if tags.get("pytest.span_type") != "test":
            continue
        if (tags.get("pytest.nodeid") or str(span.get("operationName", ""))) != (
            test_nodeid
        ):
            continue
        failed = 1 if tags.get("otel.status_code") == "ERROR" else 0
        start = int(span.get("startTime", 0) or 0)
        if best is None or (failed, start) > best[:2]:
            best = (failed, start, {"span": span, "tags": tags})
    if best is None:
        return {}
    span, tags = best[2]["span"], best[2]["tags"]
    facts: dict[str, object] = {"status": tags.get("otel.status_code", "UNSET")}
    try:
        facts["duration_seconds"] = (
            float(tags["pytest.worker_duration_seconds"])
            if "pytest.worker_duration_seconds" in tags
            else int(span.get("duration", 0)) / 1_000_000
        )
    except (TypeError, ValueError):
        pass
    if best[1]:
        facts["started_at"] = best[1] / 1_000_000
    for tag, key in (
        ("pytest.cuda_inherited_bytes", "cuda_inherited_bytes"),
        ("pytest.cuda_retained_bytes", "cuda_retained_bytes"),
        ("pytest.cuda_delta_bytes", "cuda_delta_bytes"),
        ("pytest.cuda_scope_leak_bytes", "cuda_scope_leak_bytes"),
    ):
        try:
            if tag in tags:
                facts[key] = float(tags[tag])
        except (TypeError, ValueError):
            pass
    return facts


def github_job_html_url(repository: str, run_id: str, job_id: str) -> str:
    """The GitHub Actions job page, or "" without a numeric job id.

    A run's matrix splits one test_job across runner types (models/glm4_moe ran
    single- AND multi-gpu under the same run_id and test_job), so only the job
    id picks the right log. Workflows stamp it as ``cicd.pipeline.task.run.id``
    (``${{ job.check_run_id }}``); listing a run's jobs instead costs ~4 s per
    100 jobs, a minute for a nightly, so it is never done.
    """
    run_db_id, _ = split_run_id(run_id)
    if not (repository and run_db_id.isdigit() and job_id.isdigit()):
        return ""
    return f"https://github.com/{repository}/actions/runs/{run_db_id}/job/{job_id}"


def failure_context(trace: dict | None, test_nodeid: str) -> dict[str, str]:
    """Where a traced test ran, as display values plus GitHub links.

    Reads the trace's process (resource) tags only - a handful of entries even
    on a 200k-span trace, unlike :func:`extract_trace_rows`, which walks every
    span - and calls no API, so the Test page's metadata renders at once.
    """
    processes = (trace or {}).get("processes")
    if not isinstance(processes, dict):
        return {}
    tags: dict[str, str] = {}
    for process in processes.values():
        if isinstance(process, dict):
            for key, value in tag_map(process.get("tags", [])).items():
                if value and key not in tags:
                    tags[key] = str(value)
    pr_url = tags.get("vcs.change.url", "")
    repository = tags.get("vcs.repository.name", "") or repository_from_pr_url(pr_url)
    run_id = tags.get("transformers.test.run.id", tags.get("cicd.pipeline.run.id", ""))
    pr = tags.get("vcs.change.id", "") or tags.get("vcs.ref.head.name", "")
    if pr.isdigit() and not pr_url:
        pr_url = github_pr_html_url(repository, pr)
    # Same rule as extract_trace_rows: a pr-comment run's head revision is main.
    commit_sha = tags.get(
        "service.version"
        if checks_out_own_commit(tags.get("transformers.test.ci_event", ""))
        else "vcs.ref.head.revision",
        "",
    )
    job = tags.get("transformers.test.job", tags.get("transformers.test.suite", ""))
    return {
        "repository": repository,
        "run_id": run_id,
        "run_url": github_run_html_url(repository, run_id),
        "job_url": github_job_html_url(
            repository, run_id, tags.get("cicd.pipeline.task.run.id", "")
        ),
        "pr": pr or "none",
        "pr_url": pr_url if pr.isdigit() else "",
        "hardware": tags.get("transformers.test.hardware", "")
        or hardware_from_job(job),
        "runner_type": tags.get(RUNNER_ATTRIBUTE_PREFIX + "type", ""),
        "runner_name": tags.get(RUNNER_ATTRIBUTE_PREFIX + "name", ""),
        "file_url": github_test_url(
            repository,
            commit_sha if _FULL_SHA.match(commit_sha) else "main",
            test_nodeid,
            "",
        ),
    }


def issue_environment(trace: dict, test_nodeid: str) -> dict[str, str]:
    """CI facts for a bug report's System Info, plus where its log lives."""
    environment = new_issue.trace_environment(trace, test_nodeid)
    # Same rule as failure_context: a pr-comment run's head revision is main.
    own_commit = environment.pop("own_commit", "")
    if checks_out_own_commit(environment.get("ci_event", "")):
        environment["commit"] = own_commit
        environment.pop("branch", None)
    context = failure_context(trace, test_nodeid)
    for key in ("run_url", "job_url", "pr_url"):
        if context.get(key):
            environment[key] = context[key]
    return environment


class DependencyChange(NamedTuple):
    dependency: str
    # "" when the commit created the file (no earlier version recorded).
    from_version: str
    to_version: str


class CommitDetails(NamedTuple):
    """What the exporter keeps from one ``GET /repos/{repo}/commits/{sha}``."""

    message: str = ""
    # Model folders whose ``__init__.py`` this commit added, sorted.
    added_models: tuple[str, ...] = ()
    # Committer date in epoch milliseconds (the merge time for a commit on main).
    committed_at_ms: int = 0
    # PR number from the subject's ``(#NNNNN)`` suffix, or "".
    pr: str = ""
    dependency_changes: tuple[DependencyChange, ...] = ()


# Files whose version line marks a major dependency change, and the pattern
# that pulls the version out of a ``+``/``-`` patch line. torch comes from the
# GPU CI image (what the GPU panels run), not the dependency table's floor.
DEPENDENCY_VERSION_FILES: dict[str, tuple[str, re.Pattern[str]]] = {
    "docker/transformers-all-latest-gpu/Dockerfile": (
        "torch",
        re.compile(r"""^([-+])ARG PYTORCH=['"]?([^'"\s]+)"""),
    ),
    ".python-version": ("python", re.compile(r"^([-+])\s*(\d[\w.]*)\s*$")),
}


def dependency_change_from_patch(
    dependency: str, pattern: re.Pattern[str], patch: str
) -> DependencyChange | None:
    versions = {"-": "", "+": ""}
    for line in patch.splitlines():
        match = pattern.match(line)
        if match:
            versions[match.group(1)] = match.group(2)
    if not versions["+"] or versions["+"] == versions["-"]:
        return None
    return DependencyChange(dependency, versions["-"], versions["+"])


_ADDED_MODEL_INIT = re.compile(r"^src/transformers/models/([^/]+)/__init__\.py$")
_SUBJECT_PR_SUFFIX = re.compile(r"\(#(\d+)\)\s*$")


def commit_details_from_payload(payload: object) -> CommitDetails:
    if not isinstance(payload, dict):
        return CommitDetails()
    commit = payload.get("commit")
    commit = commit if isinstance(commit, dict) else {}
    message = commit.get("message")
    subject = ""
    if isinstance(message, str) and message.strip():
        # Commit messages are multi-line (subject + body); keep the first line.
        subject = message.strip().splitlines()[0]
    pr_match = _SUBJECT_PR_SUFFIX.search(subject)
    committer = commit.get("committer")
    committed_at = parse_github_timestamp(
        str(committer.get("date") or "") if isinstance(committer, dict) else ""
    )
    added_models = set()
    dependency_changes = []
    files = payload.get("files")
    for entry in files if isinstance(files, list) else []:
        if not isinstance(entry, dict):
            continue
        filename = str(entry.get("filename", ""))
        watched = DEPENDENCY_VERSION_FILES.get(filename)
        # GitHub omits ``patch`` for very large diffs; no patch, no marker.
        if watched and isinstance(entry.get("patch"), str):
            change = dependency_change_from_patch(*watched, entry["patch"])
            if change:
                dependency_changes.append(change)
        if entry.get("status") != "added":
            continue
        match = _ADDED_MODEL_INIT.match(filename)
        if match:
            added_models.add(match.group(1))
    return CommitDetails(
        message=_emojize(subject) if subject else "",
        added_models=tuple(sorted(added_models)),
        committed_at_ms=int(committed_at * 1000) if committed_at is not None else 0,
        pr=pr_match.group(1) if pr_match else "",
        dependency_changes=tuple(dependency_changes),
    )


def fetch_github_commit_details(repository: str, sha: str) -> CommitDetails:
    """Fetch one commit from GitHub; an empty ``CommitDetails`` on failure."""
    api_base_url = os.getenv("PYTEST_GITHUB_API_URL", DEFAULT_GITHUB_API_URL).rstrip(
        "/"
    )
    api_url = (
        f"{api_base_url}/repos/{quote(repository, safe='/')}/commits/"
        f"{quote(sha, safe='')}"
    )
    try:
        payload = _github_api_get(api_url)
    except Exception:
        return CommitDetails()
    return commit_details_from_payload(payload)


def fetch_github_commit_message(repository: str, sha: str) -> str:
    """Return the first line (subject) of a commit's message from GitHub.

    Mirrors :func:`fetch_github_pr_info` but hits the commits endpoint so the
    overview's main-branch run table can show a human-readable commit subject
    instead of a bare run id. Returns "" when the lookup fails.
    """
    return fetch_github_commit_details(repository, sha).message


_commit_details_cache_lock = threading.Lock()
_cached_commit_details: dict[tuple[str, str], tuple[float, CommitDetails]] = {}


def fetch_github_commit_details_cached(repository: str, sha: str) -> CommitDetails:
    key = (repository, sha)
    ttl = github_cache_ttl_seconds()
    now = time.monotonic()
    with _commit_details_cache_lock:
        cached = _cached_commit_details.get(key)
        if cached is not None and ttl > 0:
            cached_at, details = cached
            if now - cached_at < ttl:
                return details

    details = fetch_github_commit_details(repository, sha)

    with _commit_details_cache_lock:
        _cached_commit_details[key] = (now, details)
    return details


def fetch_github_commit_message_cached(repository: str, sha: str) -> str:
    # Shares the details cache, so the run table's subject and the model-added
    # markers cost one GitHub call per commit between them.
    return fetch_github_commit_details_cached(repository, sha).message


def latest_trace(traces: list[dict]) -> dict | None:
    if not traces:
        return None
    return max(traces, key=trace_start_time)


def hardware_from_job(test_job: str) -> str:
    """Coarse hardware class for a trace that carries no explicit hardware attr.

    Legacy/PR traces have no ``transformers.test.hardware`` resource attribute.
    CPU vs GPU is inferable from the job name (``*_gpu`` jobs run on GPU); single-
    vs multi-GPU is NOT, so this returns the coarse class and explicit emission
    (``single-gpu``/``multi-gpu``/``cpu``) refines it when present. The dashboards
    map the raw value to a CPU/GPU/xGPU display via a value-mapping table.
    """
    return "gpu" if "gpu" in (test_job or "").lower() else "cpu"


# Map a raw hardware name (single-gpu/multi-gpu/cpu/gpu) to its display label.
# Kept in one place so the /run table and the dashboards use the same vocabulary.
_HARDWARE_DISPLAY = {
    "cpu": "CPU",
    "gpu": "GPU",
    "single-gpu": "GPU",
    "multi-gpu": "xGPU",
}


def hardware_display(raw: str) -> str:
    return _HARDWARE_DISPLAY.get((raw or "").lower(), raw or "")


_FULL_SHA = re.compile(r"^[0-9a-f]{40}$")


_TEST_OUTCOMES = frozenset(
    {"passed", "failed", "skipped", "xfailed", "xpassed", "xfailed_not_run"}
)
_MIC_OUTCOMES = {
    "pass": "passed",
    "fail": "failed",
    "error": "failed",
    "xfail": "xfailed",
    "unsupported": "skipped",
}


def _test_outcome(row: dict) -> str:
    outcome = row.get("outcome")
    if isinstance(outcome, str) and outcome in _TEST_OUTCOMES:
        return outcome
    if row.get("mic.status") in _MIC_OUTCOMES:
        return _MIC_OUTCOMES[row["mic.status"]]
    # Old pytest spans gave OK to some skips, xfails and xpasses.
    return "failed" if row.get("status_code") == "ERROR" else "unknown"


def extract_trace_rows(
    trace: dict,
) -> tuple[dict[str, str | int], list[dict[str, str | float]]]:
    trace_id = trace.get("traceID")
    spans = trace.get("spans", [])
    processes = trace.get("processes", {})

    if (
        not isinstance(trace_id, str)
        or not isinstance(spans, list)
        or not isinstance(processes, dict)
    ):
        return {
            "end_time": 0,
            "latest_start_time": 0,
            "run_id": "unknown",
            "run_failed": 0,
            "start_time": 0,
            "trace_id": "unknown",
        }, []

    process_run_id = ""
    process_job = ""
    process_provider = ""
    process_pr = ""
    process_pr_url = ""
    process_repository = ""
    process_commit_sha = ""
    process_service_version = ""
    process_ci_event = ""
    process_hardware = ""
    # transformers.test.runner.* (configure-ci-otel's runner fact sheet), keys
    # without the prefix. Absent on traces from before it or off GitHub runners.
    process_runner: dict[str, str] = {}
    service_name = ""
    end_time = 0
    start_time = 0
    latest_start_time = 0
    rows: list[dict[str, str | float]] = []
    run_failed = False

    for span in spans:
        if not isinstance(span, dict):
            continue

        span_start_time = int(span.get("startTime", 0))
        span_end_time = span_start_time + int(span.get("duration", 0))
        if start_time == 0 or span_start_time < start_time:
            start_time = span_start_time
        if span_start_time > latest_start_time:
            latest_start_time = span_start_time
        if span_end_time > end_time:
            end_time = span_end_time

        process = processes.get(span.get("processID"), {})
        process_tags = (
            tag_map(process.get("tags", [])) if isinstance(process, dict) else {}
        )
        service_name = (
            process.get("serviceName", service_name)
            if isinstance(process, dict)
            else service_name
        )
        process_run_id = process_tags.get(
            "transformers.test.run.id",
            process_tags.get("cicd.pipeline.run.id", process_run_id),
        )
        process_job = process_tags.get(
            "transformers.test.job",
            process_tags.get("transformers.test.suite", process_job),
        )
        process_provider = process_tags.get(
            "transformers.test.provider", process_provider
        )
        process_pr = process_tags.get("vcs.change.id", process_pr)
        # Push events (e.g. merges to main) carry no vcs.change.id, so fall back
        # to the branch name. Keeps main-branch runs from collapsing into a
        # single pr="none" bucket in the dashboards.
        if not process_pr:
            process_pr = process_tags.get("vcs.ref.head.name", process_pr)
        process_pr_url = process_tags.get("vcs.change.url", process_pr_url)
        process_repository = process_tags.get("vcs.repository.name", process_repository)
        # The head commit SHA (GITHUB_SHA) rides along on every span's process
        # tags. We promote it to run scope so the run-info metric can resolve a
        # commit message from GitHub for main-branch (push) runs.
        process_commit_sha = process_tags.get(
            "vcs.ref.head.revision", process_commit_sha
        )
        process_service_version = process_tags.get(
            "service.version", process_service_version
        )
        # CI event / run source (e.g. "daily", "merge"). Push-to-main merges and
        # scheduled daily runs both collapse to pr="main" (no vcs.change.id), so
        # this is the only attribute that tells them apart. Stamped by the daily
        # caller via OTEL_RESOURCE_ATTRIBUTES=transformers.test.ci_event=daily.
        process_ci_event = process_tags.get(
            "transformers.test.ci_event", process_ci_event
        )
        # Hardware class name (e.g. "single-gpu"/"multi-gpu"/"cpu"). Stamped by
        # the CI job; falls back to a coarse class derived from the job name for
        # legacy traces. The dashboards value-map it to CPU/GPU/xGPU.
        process_hardware = process_tags.get(
            "transformers.test.hardware", process_hardware
        )
        if not process_runner:
            process_runner = {
                key[len(RUNNER_ATTRIBUTE_PREFIX) :]: _intern(value)
                for key, value in process_tags.items()
                if key.startswith(RUNNER_ATTRIBUTE_PREFIX) and value
            }

        span_tags = tag_map(span.get("tags", []))
        nodeid = span_tags.get("pytest.nodeid")
        span_type = span_tags.get("pytest.span_type")
        operation_name = span.get("operationName")
        # The pytest-opentelemetry session/run span (``pytest.span_type == "run"``,
        # plus its per-xdist-worker children) carries the process's overall exit
        # status: ERROR whenever the pytest run exited non-zero. We record it as a
        # failure *floor* (see extract_run_rollup_metrics) so a truncated large
        # trace — which can silently drop the one ERROR *test* span, turning a red
        # run green — can never make a genuinely-failed job report zero failures.
        # The run span is tiny and near the trace root, so it survives partial
        # reads that lose per-test spans. See
        # docs/trace-completeness.md.
        if span_type == "run" and span_tags.get("otel.status_code") == "ERROR":
            run_failed = True
        if nodeid is None or span_type != "test" or operation_name != nodeid:
            continue

        node_parts = split_pytest_nodeid(nodeid)
        exc_type, exc_stacktrace = extract_exception_info(span)
        # Device memory this test left behind for the next test in its process,
        # stamped by the pytest plugin (see resource_plugin). Only present on
        # GPU jobs running a plugin new enough to set it, so the key is added
        # only when the span carries it and every consumer must use .get() —
        # an absent value is "unknown", NOT zero.
        # Every string but the node id repeats across the rows (one trace's run,
        # job, PR; a module's class and function names across its tests), and
        # the shaped cache keeps these rows for the whole window. Interning makes
        # each distinct value one object instead of one per row.
        row: dict[str, str | float] = {
            "duration_seconds": (
                float(span_tags["pytest.worker_duration_seconds"])
                if "pytest.worker_duration_seconds" in span_tags
                else int(span.get("duration", 0)) / 1_000_000
            ),
            "exception_type": _intern(exc_type),
            # The capped stacktrace is consumed here for test_line only; no
            # metric emits it, so it is deliberately not retained in the row
            # (it would otherwise bloat the kept rows under high failure
            # volume — the exporter must stay under ~1G at high volume).
            "pr": _intern(process_pr or "none"),
            "provider": _intern(process_provider or "unknown"),
            "run_id": _intern(process_run_id or trace_id),
            "service_name": _intern(service_name or "unknown"),
            "status_code": _intern(span_tags.get("otel.status_code", "UNSET")),
            "hardware": _intern(process_hardware or hardware_from_job(process_job)),
            "test_class": _intern(node_parts["test_class"]),
            "test_function": _intern(node_parts["test_function"]),
            "test_line": _intern(extract_test_line(exc_stacktrace, nodeid)),
            "test_job": _intern(process_job or "unknown"),
            "test_module": _intern(node_parts["test_module"]),
            "test_nodeid": nodeid,
            "trace_id": _intern(trace_id),
        }
        outcome = span_tags.get("pytest.outcome") or _MIC_OUTCOMES.get(
            span_tags.get("mic.status")
        )
        if (
            outcome not in _TEST_OUTCOMES
            and "transformers.check.exit_code" in span_tags
        ):
            try:
                outcome = (
                    "failed"
                    if int(span_tags["transformers.check.exit_code"])
                    else "passed"
                )
            except ValueError:
                pass
        if outcome in _TEST_OUTCOMES:
            row["outcome"] = _intern(outcome)
            if outcome == "failed":
                row["status_code"] = "ERROR"
        # Failing rows only: passing rows keep exactly the keys they had.
        if row["status_code"] == "ERROR":
            message = exception_message_line(span)
            if message:
                row["exception_message"] = message
        for tag, field in (
            ("pytest.cuda_delta_bytes", "cuda_delta_bytes"),
            ("pytest.cuda_delta_after_gc_bytes", "cuda_delta_after_gc_bytes"),
            # Absolute readings, present only on spans from a plugin new enough
            # to send them. Absent -> the field is simply missing from the row
            # and no series is emitted, exactly as before they existed.
            ("pytest.cuda_inherited_bytes", "cuda_inherited_bytes"),
            ("pytest.cuda_retained_bytes", "cuda_retained_bytes"),
            # Only on the last test of a class/module in which every test passed.
            ("pytest.cuda_scope_leak_bytes", "cuda_scope_leak_bytes"),
        ):
            if tag in span_tags:
                try:
                    row[field] = float(span_tags[tag])
                except (TypeError, ValueError):
                    pass
        if process_job == "fast-integration" and nodeid.startswith("tests/contracts::"):
            for field in mic_page.FIELDS:
                if f"mic.{field}" in span_tags:
                    row[f"mic.{field}"] = _intern(str(span_tags[f"mic.{field}"]))
            row["mic.repository"] = _intern(process_repository)
            row["mic.commit_sha"] = _intern(process_commit_sha)
            if row["status_code"] == "ERROR" and exc_stacktrace:
                row["mic.failure"] = exc_stacktrace[:8192]
        rows.append(row)

    # A PR-comment run (``run-slow``) is an issue_comment workflow, so GitHub runs
    # it on the default branch: GITHUB_SHA, hence vcs.ref.head.revision, is main's
    # head at that moment, not what was tested. The PR's name then showed a merged
    # stranger's commit ("[serge] Fix ... (#49044)" on PR 49084). service.version is
    # the commit the job checked out - GitHub's merge of the PR head into main, the
    # same shape a PR CI run reports - so it names the code under test.
    # A targeted rerun (workflow_dispatch, ci_event rerun-failed-*) has the same
    # shape: it runs on main and checks out the PR's merge commit itself.
    if checks_out_own_commit(process_ci_event) and _FULL_SHA.match(
        process_service_version
    ):
        process_commit_sha = process_service_version

    if not process_repository and process_pr_url:
        process_repository = repository_from_pr_url(process_pr_url)
    if not process_pr_url and process_repository and process_pr:
        process_pr_url = github_pr_html_url(process_repository, process_pr)

    info: dict[str, str | int] = {
        "ci_event": process_ci_event or "none",
        "hardware": process_hardware or hardware_from_job(process_job),
        "commit_sha": process_commit_sha,
        "end_time": end_time,
        "latest_start_time": latest_start_time,
        "pr": process_pr or "none",
        "pr_url": process_pr_url,
        "provider": process_provider or "unknown",
        "repository": process_repository,
        "run_id": process_run_id or trace_id,
        "run_failed": 1 if run_failed else 0,
        "service_name": service_name or "unknown",
        "start_time": start_time,
        "test_job": process_job or "unknown",
        "trace_id": trace_id,
    }
    for key, value in process_runner.items():
        info[f"runner_{key}"] = value
    return info, rows


def _intern(value: object) -> object:
    """``sys.intern`` for strings; anything else (a missing tag) passes through."""
    return sys.intern(value) if type(value) is str else value


def _precompute_trace_rows(
    traces: list[dict],
) -> list[tuple[dict[str, str | int], list[dict[str, str | float]]]]:
    return [extract_trace_rows(trace) for trace in traces]


def latest_trace_info_lines(trace_info: dict[str, str | int]) -> list[str]:
    """Emit the 'latest-trace' pointer markers from an already-shaped trace_info.

    The render works from shaped (trace_info, rows) entries — the raw trace for
    a cache hit is long gone — so this takes the shaped info directly rather
    than re-deriving it from a raw trace.
    """
    info_labels = {
        "pr": str(trace_info["pr"]),
        "run_id": str(trace_info["run_id"]),
        "test_job": str(trace_info["test_job"]),
        "provider": str(trace_info["provider"]),
        "service_name": str(trace_info["service_name"]),
        "trace_id": str(trace_info["trace_id"]),
    }
    return [
        "# HELP pytest_latest_trace_info Metadata for the latest pytest trace visible to the exporter.",
        "# TYPE pytest_latest_trace_info gauge",
        f"pytest_latest_trace_info{metric_labels(info_labels)} 1",
        f"pytest_latest_trace_start_time_seconds{metric_labels(info_labels)} {int(trace_info['latest_start_time']) / 1_000_000:.6f}",
    ]


def extract_latest_trace_metrics(trace: dict) -> list[str]:
    """Emit the small set of 'latest-trace' markers.

    Per-test duration is now emitted for every trace in the lookback via
    ``extract_per_run_metrics`` — this function only emits the pointer
    markers used by a few legacy panels.
    """
    trace_info, _ = extract_trace_rows(trace)
    info_labels = {
        "pr": str(trace_info["pr"]),
        "run_id": str(trace_info["run_id"]),
        "test_job": str(trace_info["test_job"]),
        "provider": str(trace_info["provider"]),
        "service_name": str(trace_info["service_name"]),
        "trace_id": str(trace_info["trace_id"]),
    }
    return [
        "# HELP pytest_latest_trace_info Metadata for the latest pytest trace visible to the exporter.",
        "# TYPE pytest_latest_trace_info gauge",
        f"pytest_latest_trace_info{metric_labels(info_labels)} 1",
        f"pytest_latest_trace_start_time_seconds{metric_labels(info_labels)} {int(trace_info['latest_start_time']) / 1_000_000:.6f}",
    ]


def extract_pr_last_failure_metrics(
    traces: list[dict],
    *,
    _extracted: list[tuple[dict[str, str | int], list[dict[str, str | float]]]]
    | None = None,
) -> list[str]:
    """Emit one ``pytest_pr_last_failure_info`` series per PR — only when the
    most recent *run* (across all of its job traces) actually has a failure.

    Rows from all traces sharing the same ``(pr, run_id)`` are merged together
    so a workflow run that splits across multiple jobs is treated as one
    run. If the latest run for a PR finished clean, no sample is emitted, so
    the dashboard's Last Error panel hides entirely instead of surfacing a
    stale failure from an earlier run.
    """
    extracted = _extracted if _extracted is not None else _precompute_trace_rows(traces)

    runs: dict[tuple[str, str], tuple[int, list[dict[str, str | float]]]] = {}
    for trace_info, rows in extracted:
        if not rows:
            continue
        pr = str(trace_info.get("pr", "none"))
        run_id = str(trace_info.get("run_id", ""))
        end_time = int(trace_info.get("end_time", 0) or 0)
        key = (pr, run_id)
        existing = runs.get(key)
        if existing is None:
            runs[key] = (end_time, list(rows))
        else:
            runs[key] = (max(existing[0], end_time), existing[1] + list(rows))

    latest_run_per_pr: dict[str, tuple[int, list[dict[str, str | float]]]] = {}
    for (pr, _run_id), (end_time, merged_rows) in runs.items():
        existing = latest_run_per_pr.get(pr)
        if existing is None or end_time > existing[0]:
            latest_run_per_pr[pr] = (end_time, merged_rows)

    per_pr: dict[str, tuple[int, dict[str, str]]] = {}
    for pr, (latest_time, rows) in latest_run_per_pr.items():
        for row in rows:
            if str(row["status_code"]) != "ERROR":
                continue
            existing = per_pr.get(pr)
            if existing is None or latest_time >= existing[0]:
                per_pr[pr] = (
                    latest_time,
                    {
                        "pr": pr,
                        "service_name": str(row["service_name"]),
                        "provider": str(row["provider"]),
                        "run_id": str(row["run_id"]),
                        "test_job": str(row["test_job"]),
                        "test_function": str(row["test_function"]),
                        "test_module": str(row["test_module"]),
                        "test_class": str(row["test_class"]),
                        "test_line": str(row.get("test_line", "")),
                        "test_nodeid": str(row["test_nodeid"]),
                        "exception_type": str(row.get("exception_type", ""))
                        or "unknown",
                        # The stacktrace itself is intentionally NOT a label —
                        # it lives in the trace in Tempo, which the dashboard
                        # links to by trace_id. Baking ≤4000-char stacktraces
                        # into labels exploded TSDB cardinality on every code
                        # edit (and caused the group_left 422s).
                        "trace_id": str(row["trace_id"]),
                    },
                )

    lines = [
        "# HELP pytest_pr_last_failure_info Metadata of the most recent failing run in a PR.",
        "# TYPE pytest_pr_last_failure_info gauge",
    ]
    for pr, (_, labels) in sorted(per_pr.items()):
        lines.append(f"pytest_pr_last_failure_info{metric_labels(labels)} 1")
    return lines


def extract_pr_info_metrics(
    traces: list[dict],
    *,
    _extracted: list[tuple[dict[str, str | int], list[dict[str, str | float]]]]
    | None = None,
    _metadata_fetcher: Callable[[str, str], dict[str, str]] | None = None,
) -> list[str]:
    """Emit one ``pytest_pr_info`` series per PR with GitHub metadata.

    The metric is intentionally small and PR-scoped so Grafana can render
    stable PR metadata without querying GitHub directly from the panel.
    """
    extracted = _extracted if _extracted is not None else _precompute_trace_rows(traces)
    metadata_fetcher = _metadata_fetcher or fetch_github_pr_info_cached
    lines = [
        "# HELP pytest_pr_info Metadata fetched for a pull request.",
        "# TYPE pytest_pr_info gauge",
    ]
    created_lines: list[str] = []
    state_lines: list[str] = []
    best_by_pr: dict[tuple[str, str], tuple[int, dict[str, str]]] = {}
    for trace_info, _rows in extracted:
        pr = str(trace_info.get("pr", "none"))
        if not pr.isdigit():
            continue
        service_name = str(trace_info.get("service_name", "unknown"))
        repository = str(trace_info.get("repository", ""))
        pr_url = str(trace_info.get("pr_url", ""))
        if not repository and pr_url:
            repository = repository_from_pr_url(pr_url)
        key = (service_name, pr)
        candidate = {
            "pr": pr,
            "pr_url": pr_url,
            "repository": repository,
            "service_name": service_name,
        }
        trace_score = int(trace_info.get("latest_start_time", 0) or 0)
        if repository:
            trace_score += 1
        if pr_url:
            trace_score += 1
        existing = best_by_pr.get(key)
        if existing is None or trace_score >= existing[0]:
            best_by_pr[key] = (trace_score, candidate)

    if _metadata_fetcher is None:
        _prefetch_concurrently(
            metadata_fetcher,
            [
                (candidate["repository"], candidate["pr"])
                for _score, candidate in best_by_pr.values()
                if candidate["repository"]
            ],
        )
    for (_service_name, _pr), (_score, candidate) in sorted(best_by_pr.items()):
        pr = candidate["pr"]
        repository = candidate["repository"]
        pr_url = candidate["pr_url"]
        service_name = candidate["service_name"]
        metadata = {
            "author": "",
            "commit_sha": "",
            "created_at": "",
            "html_url": pr_url or github_pr_html_url(repository, pr),
            "new_model": "",
            "category": "",
            "labels_json": "[]",
            "reviewers": "",
            "state": "",
            "title": "",
        }
        if repository:
            metadata.update(metadata_fetcher(repository, pr))

        labels = {
            "author": str(metadata.get("author", "")),
            "commit_sha": str(metadata.get("commit_sha", "")) or "main",
            "html_url": str(metadata.get("html_url", "")),
            "new_model": str(metadata.get("new_model", "")),
            "category": str(metadata.get("category", "")),
            "pr": pr,
            "repository": repository,
            "reviewers": str(metadata.get("reviewers", "")),
            "service_name": service_name,
            "state": str(metadata.get("state", "")),
            "title": str(metadata.get("title", "")),
        }
        lines.append(f"pytest_pr_info{metric_labels(labels)} 1")

        # Numeric state gauge: ONE series per PR whose VALUE is the state
        # (open=1, merged=2, closed-but-not-merged=0), so the dashboard can
        # last_over_time() it to get the current state without juggling a
        # multi-valued `state` label. Merged splits out of "closed" via GitHub's
        # `merged` boolean. Skipped when the state is unknown (GitHub lookup
        # failed) so the column stays blank rather than implying a state.
        state = str(metadata.get("state", "")).lower()
        if state in ("open", "closed"):
            state_labels = {
                "pr": pr,
                "repository": repository,
                "service_name": service_name,
            }
            if state == "open":
                state_value = 1
            elif str(metadata.get("merged", "")).lower() == "true":
                state_value = 2
            else:
                state_value = 0
            state_lines.append(
                f"pytest_pr_state{metric_labels(state_labels)} {state_value}"
            )

        created_ts = parse_github_timestamp(str(metadata.get("created_at", "")))
        if created_ts is not None:
            created_labels = {
                "pr": pr,
                "repository": repository,
                "service_name": service_name,
            }
            created_lines.append(
                f"pytest_pr_created_at_seconds{metric_labels(created_labels)} {created_ts:.0f}"
            )

    if created_lines:
        lines.append(
            "# HELP pytest_pr_created_at_seconds Unix timestamp the PR was created at."
        )
        lines.append("# TYPE pytest_pr_created_at_seconds gauge")
        lines.extend(created_lines)
    if state_lines:
        lines.append(
            "# HELP pytest_pr_state PR state as a value: open=1, merged=2, closed=0."
        )
        lines.append("# TYPE pytest_pr_state gauge")
        lines.extend(state_lines)
    return lines


# ---------------------------------------------------------------------------
# Live "is it still running?" enrichment (GitHub Actions status)
#
# Every other metric here is derived from traces, so it can only ever describe a
# run that has already produced spans — it can't tell a panel that a run/job is
# *still going*. These helpers ask the GitHub Actions API directly for the live
# status of a PR's latest run (and that run's jobs) so the dashboards can show an
# animated spinner next to in-flight PRs/jobs and stop it the moment CI finishes.
# ---------------------------------------------------------------------------

_run_activity_cache_lock = threading.Lock()
# (repository, run_db_id) -> (cached_at_monotonic, (run_status, {logical job names}))
_cached_run_activity: dict[
    tuple[str, str], tuple[float, tuple[str, frozenset[str]]]
] = {}


class GitHubJobState(NamedTuple):
    """One GitHub Actions job of a run, by its logical (``test_job``-like) name."""

    name: str
    status: str
    conclusion: str
    completed_at: float | None


# (repository, run_db_id) -> (run_attempt, every job of that attempt), from the
# last COMPLETE jobs listing of a still-active run. A job that GitHub reported
# completed stays completed (a rerun is a new attempt, i.e. a new run_id), so
# unlike the active flag this needs no TTL; it is dropped with the run.
_run_job_states: dict[
    tuple[str, str], tuple[float, str, tuple[GitHubJobState, ...]]
] = {}

# Trailing matrix/shard suffix(es) on a GitHub job display name, e.g. " (1, 8)"
# or " [shard 1/8]" (transformers uses bracket notation). Strips one or more
# consecutive trailing bracketed groups.
_MATRIX_JOB_SUFFIX = re.compile(r"(?:\s*[(\[][^()\[\]]*[)\]])+\s*$")


def active_cache_ttl_seconds() -> float:
    raw = os.getenv("PYTEST_TRACE_EXPORTER_ACTIVE_CACHE_SECONDS")
    if raw is None or raw == "":
        return DEFAULT_ACTIVE_CACHE_SECONDS
    try:
        return max(0.0, float(raw))
    except ValueError:
        return DEFAULT_ACTIVE_CACHE_SECONDS


def active_lookback_seconds() -> float:
    raw = os.getenv("PYTEST_TRACE_EXPORTER_ACTIVE_LOOKBACK_SECONDS")
    if raw is None or raw == "":
        return DEFAULT_ACTIVE_LOOKBACK_SECONDS
    try:
        return max(0.0, float(raw))
    except ValueError:
        return DEFAULT_ACTIVE_LOOKBACK_SECONDS


def active_branch_runs() -> int:
    raw = os.getenv("PYTEST_TRACE_EXPORTER_ACTIVE_BRANCH_RUNS")
    if raw is None or raw == "":
        return DEFAULT_ACTIVE_BRANCH_RUNS
    try:
        return max(0, int(raw))
    except ValueError:
        return DEFAULT_ACTIVE_BRANCH_RUNS


def active_api_timeout_seconds() -> float:
    raw = os.getenv("PYTEST_TRACE_EXPORTER_ACTIVE_API_TIMEOUT_SECONDS")
    if raw is None or raw == "":
        return DEFAULT_ACTIVE_API_TIMEOUT
    try:
        return max(1.0, float(raw))
    except ValueError:
        return DEFAULT_ACTIVE_API_TIMEOUT


def split_run_id(run_id: str) -> tuple[str, str]:
    """Split an exporter run_id (``"{GITHUB_RUN_ID}:{attempt}"``) into the GitHub
    workflow-run database id and the run attempt. Attempt is ``""`` when absent."""
    db_id, _, attempt = run_id.partition(":")
    return db_id, attempt


def logical_job_name(github_job_name: str) -> str:
    """Reduce a GitHub Actions job *display* name to the logical job key the
    exporter stores as ``test_job`` (which is ``GITHUB_JOB``).

    The jobs API never exposes the workflow YAML job key, only the display name,
    so this is best-effort: it strips a trailing matrix suffix (``" (1, 8)"``) and
    keeps the last segment of a reusable-workflow ``"caller / job"`` name. If a
    workflow sets a custom ``name:`` unlike its job key, the result simply won't
    match any ``test_job`` row and no spinner shows — i.e. it can under-report,
    but never marks a finished job as running."""
    name = github_job_name.rsplit(" / ", 1)[-1]
    return _MATRIX_JOB_SUFFIX.sub("", name).strip()


def slugify_job(name: str) -> str:
    """Normalise a job name for cross-source matching: lowercase, with every run
    of non-alphanumerics collapsed to a single underscore. Lets a GitHub display
    name (``"Check repository consistency"``) line up with the ``test_job`` key
    the traces carry (``"check_repository_consistency"`` = ``GITHUB_JOB``)."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _job_name_forms(known_jobs: set[str]) -> dict[str, str]:
    """Map every accepted spelling of a run's ``test_job`` keys back to the key.

    GitHub only exposes a job's *display* name, which differs from the test_job
    key (= GITHUB_JOB); matching on the key itself and on its slug lets
    ``"Check repository consistency"`` find ``check_repository_consistency``."""
    forms: dict[str, str] = {}
    for known in known_jobs:
        forms[known] = known
        forms.setdefault(slugify_job(known), known)
    return forms


def _match_job_name(github_job: str, forms: dict[str, str]) -> str | None:
    """The test_job a GitHub job name refers to, or None if it matches none."""
    logical = logical_job_name(github_job)
    for form in (github_job, slugify_job(github_job), logical, slugify_job(logical)):
        canonical = forms.get(form)
        if canonical:
            return canonical
    return None


def fetch_github_run_activity(
    repository: str, run_db_id: str, run_attempt: str
) -> tuple[str, frozenset[str]]:
    """Return ``(run_status, {active logical job names})`` from the GitHub Actions
    API. The job set is populated only when the run itself is still active. Raises
    on transport errors so the caller can decide how to degrade."""
    api_base_url = os.getenv("PYTEST_GITHUB_API_URL", DEFAULT_GITHUB_API_URL).rstrip(
        "/"
    )
    repo = quote(repository, safe="/")
    run_id_q = quote(run_db_id, safe="")
    timeout = active_api_timeout_seconds()
    run_payload = _github_api_get(
        f"{api_base_url}/repos/{repo}/actions/runs/{run_id_q}", timeout=timeout
    )
    status = ""
    if isinstance(run_payload, dict):
        status = str(run_payload.get("status") or "")
    if status not in GITHUB_ACTIVE_STATUSES:
        return status, frozenset()

    if run_attempt:
        jobs_url = (
            f"{api_base_url}/repos/{repo}/actions/runs/{run_id_q}"
            f"/attempts/{quote(run_attempt, safe='')}/jobs"
        )
    else:
        jobs_url = f"{api_base_url}/repos/{repo}/actions/runs/{run_id_q}/jobs"
    active_jobs: set[str] = set()
    states: list[GitHubJobState] = []
    listed_all = False
    for page in range(1, DEFAULT_ACTIVE_JOBS_PAGES + 1):
        payload = _github_api_get(
            f"{jobs_url}?per_page=100&page={page}", timeout=timeout
        )
        jobs = payload.get("jobs") if isinstance(payload, dict) else None
        if not isinstance(jobs, list) or not jobs:
            listed_all = True
            break
        for job in jobs:
            if not isinstance(job, dict):
                continue
            name = logical_job_name(str(job.get("name") or ""))
            job_status = str(job.get("status") or "")
            if job_status in GITHUB_ACTIVE_STATUSES and name:
                active_jobs.add(name)
            if name:
                states.append(
                    GitHubJobState(
                        name=name,
                        status=job_status,
                        conclusion=str(job.get("conclusion") or ""),
                        completed_at=parse_github_timestamp(
                            str(job.get("completed_at") or "")
                        ),
                    )
                )
        if len(jobs) < 100:
            listed_all = True
            break
    # Only a complete listing can say a job is finished: a matrix sibling on a
    # page past the cap may still be running under the same logical name.
    if listed_all:
        with _run_activity_cache_lock:
            _run_job_states[(repository, run_db_id)] = (
                time.monotonic(),
                run_attempt,
                tuple(states),
            )
    return status, frozenset(active_jobs)


def cached_run_is_active(repository: str, run_id: str) -> bool | None:
    """Whether GitHub last said this run was still queued/in progress.

    Reads only what :func:`extract_run_active_metrics` has already fetched this
    render — it deliberately never calls GitHub itself, so gating a roll-up on
    run completion adds no API fan-out of its own. Returns None when the answer
    is simply unknown (no repository, a run outside the active poller's bounded
    set, an expired entry, a cold cache after a restart); the caller must then
    fall back to its own heuristic rather than block forever.
    """
    if not repository:
        return None
    run_db_id, _attempt = split_run_id(run_id)
    if not run_db_id:
        return None
    with _run_activity_cache_lock:
        cached = _cached_run_activity.get((repository, run_db_id))
    if cached is None:
        return None
    cached_at, value = cached
    status = value[0]
    active = status in GITHUB_ACTIVE_STATUSES
    ttl = active_cache_ttl_seconds() if active else github_cache_ttl_seconds()
    if ttl <= 0 or (time.monotonic() - cached_at) >= ttl:
        return None
    return active


def fetch_github_run_activity_cached(
    repository: str, run_db_id: str, run_attempt: str
) -> tuple[str, frozenset[str]]:
    """Cached wrapper around :func:`fetch_github_run_activity`. Active runs are
    re-checked every :func:`active_cache_ttl_seconds`; terminal results are held
    for the longer GitHub TTL so we stop hammering a finished run. On a transport
    error we reuse the last known value rather than flap the spinner."""
    key = (repository, run_db_id)
    now = time.monotonic()
    with _run_activity_cache_lock:
        cached = _cached_run_activity.get(key)
        if cached is not None:
            cached_at, value = cached
            ttl = (
                active_cache_ttl_seconds()
                if value[0] in GITHUB_ACTIVE_STATUSES
                else github_cache_ttl_seconds()
            )
            if ttl > 0 and now - cached_at < ttl:
                return value
    try:
        value = fetch_github_run_activity(repository, run_db_id, run_attempt)
    except Exception:
        return cached[1] if cached is not None else ("", frozenset())
    with _run_activity_cache_lock:
        _cached_run_activity[key] = (now, value)
    return value


# Run ids the last extract_run_active_metrics pass found queued or in progress on
# GitHub. /run reads it to tell an in-flight run's page to keep polling itself.
_active_run_ids: frozenset[str] = frozenset()


def run_is_active(run_id: str) -> bool:
    return run_id in _active_run_ids


def extract_run_active_metrics(
    traces: list[dict] | None = None,
    *,
    _extracted: list[tuple[dict[str, str | int], list[dict[str, str | float]]]]
    | None = None,
    _activity_fetcher: Callable[[str, str, str], tuple[str, frozenset[str]]]
    | None = None,
    _now: float | None = None,
) -> list[str]:
    """Emit ``pytest_run_active`` (one per in-flight run) and
    ``pytest_run_job_active`` (one per still-running job) from the GitHub Actions
    API, so the dashboards can show an animated spinner that stops when CI ends.

    The signal is deliberately *not* trace-derived: a queued or just-started job
    may have emitted no spans yet. To keep it cheap we resolve one run per PR (its
    latest) plus the most recently active branch runs, skip runs whose newest span
    is older than the lookback (certainly finished), and cache aggressively — so
    steady state is a small, bounded number of API calls regardless of window
    size."""
    extracted = (
        _extracted if _extracted is not None else _precompute_trace_rows(traces or [])
    )
    fetcher = _activity_fetcher or fetch_github_run_activity_cached
    now_seconds = _now if _now is not None else time.time()
    lookback_us = active_lookback_seconds() * 1_000_000

    # Resolve which runs are worth a live lookup (and their repo) here. We also
    # collect the set of test_jobs each run has actually produced traces for, so
    # the per-job spinner can be matched back to a real row instead of minting a
    # phantom row under GitHub's display name.
    # A numeric pr collapses onto its latest run; a branch (pr="main", a release
    # branch name) is keyed per run, because several scheduled workflows can be
    # in flight at the same time and collapsing them would leave all but the
    # newest permanently unspun. Branch runs are capped below so the fan-out of
    # GitHub calls stays bounded no matter how busy CI is.
    latest_by_key: dict[tuple[str, str], dict[str, str | int]] = {}
    earliest_start_by_key: dict[tuple[str, str], int] = {}
    jobs_by_pr_run: dict[tuple[str, str], set[str]] = {}
    for trace_info, _rows in extracted:
        pr = str(trace_info.get("pr", "none"))
        run_id = str(trace_info.get("run_id", ""))
        if not run_id:
            continue
        poll_key = ("pr", pr) if pr.isdigit() else ("run", run_id)
        test_job = str(trace_info.get("test_job", ""))
        if test_job and test_job != "unknown":
            jobs_by_pr_run.setdefault((pr, run_id), set()).add(test_job)
        latest_start = int(trace_info.get("latest_start_time", 0) or 0)
        # Earliest span across the run's shards — the same source the (gated)
        # roll-up derives pytest_run_start_time_seconds from. Tracked per run
        # rather than per winning trace so the value does not jump around as
        # different shards take turns being the newest.
        run_start = int(trace_info.get("start_time", 0) or 0)
        if run_start:
            prior = earliest_start_by_key.get(poll_key)
            if prior is None or run_start < prior:
                earliest_start_by_key[poll_key] = run_start
        current = latest_by_key.get(poll_key)
        if current is not None and latest_start < int(current["latest_start"]):
            continue
        repository = str(trace_info.get("repository", ""))
        if not repository:
            repository = repository_from_pr_url(str(trace_info.get("pr_url", "")))
        latest_by_key[poll_key] = {
            "latest_start": latest_start,
            "ci_event": str(trace_info.get("ci_event", "none")),
            "pr": pr,
            "run_id": run_id,
            "repository": repository,
            "service_name": str(trace_info.get("service_name", "unknown")),
            "provider": str(trace_info.get("provider", "unknown")),
        }

    # Keep every PR (already one run each) but only the most recently active
    # branch runs, so a burst of scheduled workflows cannot fan out unboundedly.
    branch_keys = sorted(
        (key for key in latest_by_key if key[0] == "run"),
        key=lambda key: int(latest_by_key[key]["latest_start"]),
        reverse=True,
    )
    polled_keys = {key for key in latest_by_key if key[0] == "pr"}
    polled_keys.update(branch_keys[: active_branch_runs()])

    if _activity_fetcher is None:
        calls: list[tuple[str, ...]] = []
        for key, info in latest_by_key.items():
            if key not in polled_keys or not info["repository"]:
                continue
            latest_start = int(info["latest_start"])
            if latest_start and (now_seconds * 1_000_000 - latest_start) > lookback_us:
                continue
            run_db_id, run_attempt = split_run_id(str(info["run_id"]))
            if run_db_id:
                calls.append((str(info["repository"]), run_db_id, run_attempt))
        _prefetch_concurrently(fetcher, calls)

    run_lines: list[str] = []
    start_lines: list[str] = []
    job_lines: list[str] = []
    active_run_ids: set[str] = set()
    for key, info in sorted(latest_by_key.items()):
        if key not in polled_keys:
            continue
        pr = str(info["pr"])
        repository = str(info["repository"])
        if not repository:
            continue
        latest_start = int(info["latest_start"])
        if latest_start and (now_seconds * 1_000_000 - latest_start) > lookback_us:
            continue
        run_id = str(info["run_id"])
        run_db_id, run_attempt = split_run_id(run_id)
        if not run_db_id:
            continue
        try:
            status, active_jobs = fetcher(repository, run_db_id, run_attempt)
        except Exception:
            continue
        if status not in GITHUB_ACTIVE_STATUSES:
            continue
        base_labels = {
            # ci_event so a dashboard scoped to one event kind (the daily
            # overview) can tell an in-flight daily run from an in-flight PR
            # run. pytest_run_active is the only run-level series an in-flight
            # run has — everything else waits on the roll-up gate — so without
            # it there is no way to filter one.
            "ci_event": str(info["ci_event"]),
            "pr": pr,
            "provider": str(info["provider"]),
            "run_id": run_id,
            "service_name": str(info["service_name"]),
        }
        run_lines.append(f"pytest_run_active{metric_labels(base_labels)} 1")
        active_run_ids.add(run_id)
        earliest = earliest_start_by_key.get(key, 0)
        if earliest:
            start_lines.append(
                f"pytest_run_active_start_time_seconds{metric_labels(base_labels)} "
                f"{earliest / 1_000_000:.6f}"
            )

        # Match each running GitHub job back to a real test_job the run has
        # produced traces for. GitHub only exposes the job *display* name, which
        # differs from the test_job key (= GITHUB_JOB), so we match on the key
        # itself and on its slug. Emitting only matched test_jobs (deduped, so
        # shards collapse onto one row) means the spinner lands on the actual job
        # row; an unmatched running job simply doesn't spin rather than spawning a
        # phantom row.
        known_forms = _job_name_forms(jobs_by_pr_run.get((pr, run_id), set()))
        matched_jobs: set[str] = set()
        for job in active_jobs:
            canonical = _match_job_name(job, known_forms)
            if canonical:
                matched_jobs.add(canonical)
        for job in sorted(matched_jobs):
            job_labels = dict(base_labels)
            job_labels["test_job"] = job
            job_lines.append(f"pytest_run_job_active{metric_labels(job_labels)} 1")

    lines: list[str] = []
    if run_lines:
        lines.append(
            "# HELP pytest_run_active 1 while a CI run is queued or in progress "
            "(live, from the GitHub Actions API)."
        )
        lines.append("# TYPE pytest_run_active gauge")
        lines.extend(run_lines)
    if start_lines:
        lines.append(
            "# HELP pytest_run_active_start_time_seconds Start time (unix seconds) "
            "of a run that is still in flight. The gated roll-up's "
            "pytest_run_start_time_seconds does not exist yet for such a run, so "
            "run tables have nothing to sort or date an in-flight row by."
        )
        lines.append("# TYPE pytest_run_active_start_time_seconds gauge")
        lines.extend(start_lines)
    if job_lines:
        lines.append(
            "# HELP pytest_run_job_active 1 while a job in the run is queued or in "
            "progress (live, from the GitHub Actions API)."
        )
        lines.append("# TYPE pytest_run_job_active gauge")
        lines.extend(job_lines)
    global _active_run_ids
    _active_run_ids = frozenset(active_run_ids)
    return lines


def extract_run_runner_metrics(
    traces: list[dict] | None = None,
    *,
    _extracted: list[tuple[dict[str, str | int], list[dict[str, str | float]]]]
    | None = None,
) -> list[str]:
    """``pytest_run_runner_info`` — the runner types a traced run's jobs ran on.

    Covers runs ci-github-status does not follow (a ``run-slow`` GPU run is a
    pr-comment workflow). One series per (run, test job, runner type), the same
    scale as ``pytest_run_job_member_info``.
    """
    extracted = (
        _extracted if _extracted is not None else _precompute_trace_rows(traces or [])
    )
    seen: dict[tuple[str, str, str, str], str] = {}
    for trace_info, _rows in extracted:
        runner = str(trace_info.get("runner_type", ""))
        run_id = str(trace_info.get("run_id", ""))
        if not runner or not run_id:
            continue
        key = (
            str(trace_info.get("pr", "none")),
            run_id,
            str(trace_info.get("test_job", "unknown")),
            runner,
        )
        seen.setdefault(key, str(trace_info.get("ci_event", "none")))
    if not seen:
        return []
    lines = [
        "# HELP pytest_run_runner_info A runner type one of the run's traced jobs ran on.",
        "# TYPE pytest_run_runner_info gauge",
    ]
    for (pr, run_id, test_job, runner), ci_event in sorted(seen.items()):
        labels = {
            "pr": pr,
            "run_id": run_id,
            "ci_event": ci_event,
            "test_job": test_job,
            "runner_type": runner,
        }
        lines.append(f"pytest_run_runner_info{metric_labels(labels)} 1")
    return lines


# The hardware facts a runner type publishes, in label order (see runners.py).
_RUNNER_HARDWARE_FACTS = (
    "cpu_model",
    "vcpus",
    "memory_gib",
    "gpu_vendor",
    "gpu_model",
    "gpu_count",
    "gpu_memory_gib",
)


def extract_runner_hardware_metrics(
    traces: list[dict] | None = None,
    *,
    _extracted: list[tuple[dict[str, str | int], list[dict[str, str | float]]]]
    | None = None,
) -> list[str]:
    """One ``ci_runner_hardware_info`` series per runner type seen in the window.

    The facts come from the runner itself (``configure-ci-otel`` stamps them as
    ``transformers.test.runner.*``), so they describe what a job gets, not the
    instance's spec sheet. Keyed by runner type only (a handful of values): the
    newest trace of each type wins, so a pool that changes machines is described
    as it is now. ``ci_runner_last_seen_timestamp_seconds`` says how recent that is.
    """
    extracted = (
        _extracted if _extracted is not None else _precompute_trace_rows(traces or [])
    )
    latest: dict[str, dict[str, str | int]] = {}
    for trace_info, _rows in extracted:
        runner = str(trace_info.get("runner_type", ""))
        if not runner:
            continue
        current = latest.get(runner)
        if current is None or int(trace_info.get("latest_start_time", 0) or 0) > int(
            current.get("latest_start_time", 0) or 0
        ):
            latest[runner] = trace_info
    if not latest:
        return []
    info_lines = []
    seen_lines = []
    for runner, trace_info in sorted(latest.items()):
        labels = {"runner_type": runner, "source": "measured"}
        for fact in _RUNNER_HARDWARE_FACTS:
            value = str(trace_info.get(f"runner_{fact}", ""))
            if value:
                labels[fact] = value
        info_lines.append(f"ci_runner_hardware_info{metric_labels(labels)} 1")
        seen = int(trace_info.get("latest_start_time", 0) or 0)
        if seen:
            seen_lines.append(
                "ci_runner_last_seen_timestamp_seconds"
                f"{metric_labels({'runner_type': runner})} {seen / 1_000_000:.3f}"
            )
    lines = [
        "# HELP ci_runner_hardware_info Hardware a job on this runner type sees, "
        "as measured by the runner itself.",
        "# TYPE ci_runner_hardware_info gauge",
        *info_lines,
    ]
    if seen_lines:
        lines += [
            "# HELP ci_runner_last_seen_timestamp_seconds Newest traced job on this "
            "runner type.",
            "# TYPE ci_runner_last_seen_timestamp_seconds gauge",
            *seen_lines,
        ]
    return lines


def extract_run_info_metrics(
    traces: list[dict] | None = None,
    *,
    _extracted: list[tuple[dict[str, str | int], list[dict[str, str | float]]]]
    | None = None,
    _commit_fetcher: Callable[[str, str], str] | None = None,
) -> list[str]:
    """Emit one ``pytest_run_info`` series per run carrying its commit subject.

    The run roll-up metrics are intentionally network-free and keyed only by the
    stable run identity, so commit metadata lives here instead. We resolve the
    head commit SHA (promoted from each run's trace tags) to a one-line commit
    subject via the GitHub API (cached), letting the overview's main-branch run
    table show a human-readable message column next to the run id.
    """
    extracted = (
        _extracted if _extracted is not None else _precompute_trace_rows(traces or [])
    )
    commit_fetcher = _commit_fetcher or fetch_github_commit_message_cached

    # One candidate per run identity, preferring the trace with both a commit SHA
    # and a repository (needed for the GitHub lookup) and the latest start time.
    best_by_run: dict[tuple[str, str, str, str], tuple[int, dict[str, str]]] = {}
    for trace_info, rows in extracted:
        if not rows:
            continue
        run_key = (
            str(trace_info.get("service_name", "unknown")),
            str(trace_info.get("provider", "unknown")),
            str(trace_info.get("pr", "none")),
            str(trace_info.get("run_id", trace_info.get("trace_id", "unknown"))),
        )
        repository = str(trace_info.get("repository", ""))
        pr_url = str(trace_info.get("pr_url", ""))
        if not repository and pr_url:
            repository = repository_from_pr_url(pr_url)
        candidate = {
            "commit_sha": str(trace_info.get("commit_sha", "")),
            "repository": repository,
        }
        score = int(trace_info.get("latest_start_time", 0) or 0)
        if candidate["commit_sha"]:
            score += 1
        if repository:
            score += 1
        existing = best_by_run.get(run_key)
        if existing is None or score >= existing[0]:
            best_by_run[run_key] = (score, candidate)

    lines = [
        "# HELP pytest_run_info Commit metadata for a pytest run.",
        "# TYPE pytest_run_info gauge",
    ]
    for (service_name, provider, pr, run_id), (_score, candidate) in sorted(
        best_by_run.items()
    ):
        commit_sha = candidate["commit_sha"]
        repository = candidate["repository"]
        commit_message = ""
        if repository and commit_sha:
            commit_message = commit_fetcher(repository, commit_sha)
        # Fall back to the short SHA when no message is available (no GitHub
        # token, lookup failure, or missing repository) so the dashboard's
        # Commit column always shows something clickable rather than rendering
        # empty. The html_url label still points at the commit either way.
        if not commit_message and commit_sha:
            commit_message = commit_sha[:12]
        labels = {
            "commit_message": commit_message,
            "commit_sha": commit_sha,
            "html_url": github_commit_html_url(repository, commit_sha),
            "pr": pr,
            "provider": provider,
            "run_html_url": github_run_html_url(repository, run_id),
            "run_id": run_id,
            "service_name": service_name,
        }
        lines.append(f"pytest_run_info{metric_labels(labels)} 1")
    return lines


def _upstream_main_commit_shas(
    extracted: list[tuple[dict[str, str | int], list[dict[str, str | float]]]],
) -> list[str]:
    shas: set[str] = set()
    for trace_info, rows in extracted:
        if not rows or str(trace_info.get("pr", "")) != "main":
            continue
        repository = str(trace_info.get("repository", ""))
        commit_sha = str(trace_info.get("commit_sha", ""))
        # The file layouts read off these commits are upstream's; a fork's main
        # adding a folder is not a model landing in Transformers.
        if repository == MODEL_ADDED_REPOSITORY and commit_sha:
            shas.add(commit_sha)
    return sorted(shas)


class ModelAdded(NamedTuple):
    model: str
    commit_sha: str
    pr: str
    committed_at_ms: int


MODEL_ADDED_REPOSITORY = "huggingface/transformers"

# Models merged to main between 2026-09-13 and 2026-10-13, read off GitHub by
# hand (docs/plans/model-added-markers-2026-10-13.md in transformers-ci-playbooks):
# detection only sees merges from the exporter's deploy onward, and these give
# the markers real data without a backfill.
MODEL_ADDED_SEED: tuple[ModelAdded, ...] = tuple(
    ModelAdded(model, sha, pr, int((parse_github_timestamp(date) or 0) * 1000))
    for model, sha, pr, date in (
        (
            "minicpmv4_7",
            "c210bb39664fbd432d9753bd43393bd53c62f7fe",
            "48979",
            "2026-09-21T10:09:56Z",
        ),
        (
            "nemotron3_diarization",
            "8f080cb5aa480f794283c6e8618f917cc9a6506d",
            "49056",
            "2026-09-23T16:29:35Z",
        ),
        (
            "nemotron_h_omni",
            "4b28d51d0d5f17ec20c23a187d0475a8e68810c8",
            "46509",
            "2026-09-24T06:01:26Z",
        ),
        (
            "gte",
            "57296d1c69d793f7efcaee7b9bd12f401c0f3a38",
            "48416",
            "2026-09-30T16:22:30Z",
        ),
        (
            "embedding_gemma2",
            "92cd495f2720c064bc78eb2d93e28704c5bce51f",
            "49364",
            "2026-10-06T16:17:31Z",
        ),
        (
            "pp_doclayout_v4",
            "e233d3f7d2d02541ae50a30b7d9a304741b3a43c",
            "48387",
            "2026-10-08T11:53:39Z",
        ),
        (
            "molmo2",
            "f27b9b1456273cbe7c3abe9fb4830e425d4b2119",
            "43451",
            "2026-10-09T13:21:58Z",
        ),
    )
)

# Every model seen added since the exporter started. A run leaves the rolling
# window within minutes; keeping the marker here keeps its series continuous
# so a coarse annotation step cannot fall between two scrapes of it.
_models_added_lock = threading.Lock()
_models_added: dict[str, ModelAdded] = {}


def extract_model_added_metrics(
    traces: list[dict] | None = None,
    *,
    _extracted: list[tuple[dict[str, str | int], list[dict[str, str | float]]]]
    | None = None,
    _commit_fetcher: Callable[[str, str], CommitDetails] | None = None,
    _registry: dict[str, ModelAdded] | None = None,
    _seed: tuple[ModelAdded, ...] = MODEL_ADDED_SEED,
) -> list[str]:
    """Emit one ``pytest_model_added_info`` series per model merged to main.

    A main run's head commit is looked up through the same cached GitHub call
    as ``pytest_run_info``; a model counts as added when the commit adds its
    ``src/transformers/models/<name>/__init__.py``. The value is the merge time
    in epoch milliseconds, for a Grafana annotation that uses the series value
    as its timestamp.
    """
    extracted = (
        _extracted if _extracted is not None else _precompute_trace_rows(traces or [])
    )
    commit_fetcher = _commit_fetcher or fetch_github_commit_details_cached
    registry = _models_added if _registry is None else _registry

    found: list[ModelAdded] = []
    for commit_sha in _upstream_main_commit_shas(extracted):
        details = commit_fetcher(MODEL_ADDED_REPOSITORY, commit_sha)
        if not details.committed_at_ms:
            continue
        for model in details.added_models:
            found.append(
                ModelAdded(model, commit_sha, details.pr, details.committed_at_ms)
            )

    with _models_added_lock:
        for entry in (*_seed, *found):
            registry.setdefault(entry.model, entry)
        entries = sorted(registry.values(), key=lambda e: (e.committed_at_ms, e.model))

    lines = [
        "# HELP pytest_model_added_info A model added to Transformers main; value is the merge time in epoch ms.",
        "# TYPE pytest_model_added_info gauge",
    ]
    for entry in entries:
        html_url = (
            f"https://github.com/{MODEL_ADDED_REPOSITORY}/pull/{entry.pr}"
            if entry.pr
            else github_commit_html_url(MODEL_ADDED_REPOSITORY, entry.commit_sha)
        )
        labels = {
            "commit_sha": entry.commit_sha,
            "html_url": html_url,
            "model": entry.model,
            "pr": entry.pr or "none",
        }
        lines.append(
            f"pytest_model_added_info{metric_labels(labels)} {entry.committed_at_ms}"
        )
    return lines


class DependencyChanged(NamedTuple):
    change: DependencyChange
    commit_sha: str
    pr: str
    committed_at_ms: int


# Every GPU-image torch bump in 2026 and the commit that created .python-version
# (CPU CI to 3.11; the GPU image still runs 3.10), read off GitHub by hand
# (docs/plans/model-added-markers-2026-10-13.md in transformers-ci-playbooks).
DEPENDENCY_CHANGE_SEED: tuple[DependencyChanged, ...] = tuple(
    DependencyChanged(
        DependencyChange(dependency, from_version, to_version),
        sha,
        pr,
        int((parse_github_timestamp(date) or 0) * 1000),
    )
    for dependency, from_version, to_version, sha, pr, date in (
        (
            "torch",
            "2.9.0",
            "2.10.0",
            "c0fe6164d0d74e021aab9bfa0342a0f59ff59b16",
            "44712",
            "2026-03-14T20:29:02Z",
        ),
        (
            "torch",
            "2.10.0",
            "2.11.0",
            "499ef1d7b8fcaf946be6503e01c717f238838d0e",
            "45243",
            "2026-04-04T18:48:43Z",
        ),
        (
            "torch",
            "2.11.0",
            "2.13.0",
            "d79d0c1ed3e8fc3f4742cc34aee46d92abd0ea44",
            "47738",
            "2026-08-03T15:19:10Z",
        ),
        (
            "torch",
            "2.13.0",
            "2.14.0",
            "a2c15b30764b7c6cb0632ac6aed6eac227edc674",
            "48750",
            "2026-09-13T14:45:22Z",
        ),
        (
            "python",
            "",
            "3.11",
            "422bd07ed84ce385dc13e7f94738e7c04f7e62ca",
            "49311",
            "2026-10-06T09:50:38Z",
        ),
    )
)

# Same reason as _models_added: keep each marker's series continuous.
_dependency_changes_lock = threading.Lock()
_dependency_changes: dict[tuple[str, str, str], DependencyChanged] = {}


def extract_dependency_change_metrics(
    traces: list[dict] | None = None,
    *,
    _extracted: list[tuple[dict[str, str | int], list[dict[str, str | float]]]]
    | None = None,
    _commit_fetcher: Callable[[str, str], CommitDetails] | None = None,
    _registry: dict[tuple[str, str, str], DependencyChanged] | None = None,
    _seed: tuple[DependencyChanged, ...] = DEPENDENCY_CHANGE_SEED,
) -> list[str]:
    """Emit one ``pytest_dependency_change_info`` series per major dependency
    change merged to main (see ``DEPENDENCY_VERSION_FILES``).

    Read off the same cached commit lookup as ``pytest_model_added_info``; the
    value is the merge time in epoch milliseconds. A GPU-image change only
    reaches the runs once the image is rebuilt, so the marker can lead them.
    """
    extracted = (
        _extracted if _extracted is not None else _precompute_trace_rows(traces or [])
    )
    commit_fetcher = _commit_fetcher or fetch_github_commit_details_cached
    registry = _dependency_changes if _registry is None else _registry

    found: list[DependencyChanged] = []
    for commit_sha in _upstream_main_commit_shas(extracted):
        details = commit_fetcher(MODEL_ADDED_REPOSITORY, commit_sha)
        if not details.committed_at_ms:
            continue
        for change in details.dependency_changes:
            found.append(
                DependencyChanged(
                    change, commit_sha, details.pr, details.committed_at_ms
                )
            )

    with _dependency_changes_lock:
        for entry in (*_seed, *found):
            key = (entry.change.dependency, entry.change.to_version, entry.commit_sha)
            registry.setdefault(key, entry)
        entries = sorted(
            registry.values(), key=lambda e: (e.committed_at_ms, e.change.dependency)
        )

    lines = [
        "# HELP pytest_dependency_change_info A major dependency version change merged to Transformers main; value is the merge time in epoch ms.",
        "# TYPE pytest_dependency_change_info gauge",
    ]
    for entry in entries:
        change = entry.change
        html_url = (
            f"https://github.com/{MODEL_ADDED_REPOSITORY}/pull/{entry.pr}"
            if entry.pr
            else github_commit_html_url(MODEL_ADDED_REPOSITORY, entry.commit_sha)
        )
        labels = {
            # Preformatted for the annotation title, which cannot branch on an
            # empty from_version.
            "change": (
                f"{change.from_version} → {change.to_version}"
                if change.from_version
                else f"→ {change.to_version}"
            ),
            "commit_sha": entry.commit_sha,
            "dependency": change.dependency,
            "from_version": change.from_version or "none",
            "html_url": html_url,
            "pr": entry.pr or "none",
            "to_version": change.to_version,
        }
        lines.append(
            f"pytest_dependency_change_info{metric_labels(labels)} {entry.committed_at_ms}"
        )
    return lines


def extract_per_test_duration_metrics(
    traces: list[dict] | None = None,
    *,
    _extracted: list[tuple[dict[str, str | int], list[dict[str, str | float]]]]
    | None = None,
) -> list[str]:
    """Emit one ``pytest_test_duration_seconds`` sample per test (current state).

    The series identity is the *test*, not the test-within-a-run: ``run_id``,
    ``trace_id`` and ``pr`` are deliberately NOT labels here. Keying per run made
    the same ~14k tests mint a fresh series set on every PR/commit, so a busy
    window held millions of concurrent series and OOM-killed Prometheus (peak
    ~2M head series at the 8Gi limit). Dropping the per-run labels collapses the
    metric to one series per test (~14k, flat regardless of CI volume); per-run /
    per-PR test drill-down is served from the trace instead (the ``/run``
    endpoint + the Tempo trace view), not from Prometheus.

    Because the label set no longer distinguishes runs, the same test can appear
    in several traces within the lookback. Emitting one line per occurrence would
    put duplicate series in a single payload (Prometheus rejects "duplicate
    sample for timestamp" and drops the whole scrape), so rows are deduplicated
    to one line per series key, keeping the most recently started run's value.
    """
    extracted = (
        _extracted if _extracted is not None else _precompute_trace_rows(traces or [])
    )
    lines = [
        "# HELP pytest_test_duration_seconds Duration of the most recent run of each pytest test span (current state; not keyed by run).",
        "# TYPE pytest_test_duration_seconds gauge",
        "# HELP pytest_test_cuda_delta_bytes Device memory the most recent run of each test left allocated for the next test in its process. Only emitted for tests whose span carries it (GPU jobs). Not a leak measure on its own: a failing run's traceback keeps the test's locals alive past teardown (select status_code=\"OK\"), and a class-level cache is charged to the first test that loads it (see pytest_test_cuda_scope_leak_bytes).",
        "# TYPE pytest_test_cuda_delta_bytes gauge",
        "# HELP pytest_test_cuda_delta_after_gc_bytes Of that retained memory, how much survives a gc.collect(). Near zero means uncollected garbage a tearDown would free; a large value means a live reference no tearDown can free. Only emitted when the pytest gc probe is enabled.",
        "# TYPE pytest_test_cuda_delta_after_gc_bytes gauge",
        "# HELP pytest_test_cuda_inherited_bytes Device memory already allocated when the test started, i.e. what earlier tests in its process left it. This is what an OOM turns on: a test asking for a few MiB on a card someone else filled.",
        "# TYPE pytest_test_cuda_inherited_bytes gauge",
        "# HELP pytest_test_cuda_retained_bytes Device memory still allocated when the test finished, i.e. what the next test in its process inherits. Absolute, so unlike the delta it is never negative.",
        "# TYPE pytest_test_cuda_retained_bytes gauge",
        "# HELP pytest_test_cuda_scope_leak_bytes Device memory a whole test class (or module, for module-level tests) left allocated after pytest tore it down, tearDownClass included: read before its first test's setup and after its last test's teardown. Emitted on the scope's last test, and only when every test in the scope passed.",
        "# TYPE pytest_test_cuda_scope_leak_bytes gauge",
    ]
    # key -> (trace_start_time, duration_seconds, retained|None, after_gc|None). On
    # collision the later run (higher start time) wins, so the metric reflects
    # the test's latest result. Retained memory rides the SAME key on purpose:
    # per-run labels are what OOM-killed Prometheus (see above), so this metric
    # must not reintroduce them.
    latest: dict[tuple[str, ...], tuple[float | None, ...]] = {}
    for trace_info, rows in extracted:
        trace_start = int(
            trace_info.get("latest_start_time", 0)
            or trace_info.get("start_time", 0)
            or 0
        )
        for row in rows:
            key = (
                str(row["provider"]),
                str(row["service_name"]),
                str(row["status_code"]),
                str(row["test_class"]),
                str(row["test_function"]),
                str(row["test_job"]),
                str(row["test_module"]),
                str(row["test_nodeid"]),
            )
            duration = float(row["duration_seconds"])
            retained = row.get("cuda_delta_bytes")
            after_gc = row.get("cuda_delta_after_gc_bytes")
            inherited_abs = row.get("cuda_inherited_bytes")
            retained_abs = row.get("cuda_retained_bytes")
            scope_leak = row.get("cuda_scope_leak_bytes")
            existing = latest.get(key)
            if existing is None or trace_start >= existing[0]:
                latest[key] = (
                    trace_start,
                    duration,
                    float(retained) if retained is not None else None,
                    float(after_gc) if after_gc is not None else None,
                    float(inherited_abs) if inherited_abs is not None else None,
                    float(retained_abs) if retained_abs is not None else None,
                    float(scope_leak) if scope_leak is not None else None,
                )
    for key, (
        _trace_start,
        duration,
        retained,
        after_gc,
        inherited_abs,
        retained_abs,
        scope_leak,
    ) in sorted(latest.items()):
        (
            provider,
            service_name,
            status_code,
            test_class,
            test_function,
            test_job,
            test_module,
            test_nodeid,
        ) = key
        test_labels = {
            "provider": provider,
            "service_name": service_name,
            "status_code": status_code,
            "test_class": test_class,
            "test_function": test_function,
            "test_job": test_job,
            "test_module": test_module,
            "test_nodeid": test_nodeid,
        }
        lines.append(
            f"pytest_test_duration_seconds{metric_labels(test_labels)} {duration:.9f}"
        )
        if retained is not None:
            lines.append(
                f"pytest_test_cuda_delta_bytes{metric_labels(test_labels)} {retained:.0f}"
            )
        if after_gc is not None:
            lines.append(
                f"pytest_test_cuda_delta_after_gc_bytes{metric_labels(test_labels)} {after_gc:.0f}"
            )
        if inherited_abs is not None:
            lines.append(
                f"pytest_test_cuda_inherited_bytes{metric_labels(test_labels)} {inherited_abs:.0f}"
            )
        if retained_abs is not None:
            lines.append(
                f"pytest_test_cuda_retained_bytes{metric_labels(test_labels)} {retained_abs:.0f}"
            )
        if scope_leak is not None:
            lines.append(
                f"pytest_test_cuda_scope_leak_bytes{metric_labels(test_labels)} {scope_leak:.0f}"
            )
    return lines


def extract_main_per_test_duration_metrics(
    traces: list[dict] | None = None,
    *,
    _extracted: list[tuple[dict[str, str | int], list[dict[str, str | float]]]]
    | None = None,
) -> list[str]:
    """Emit per-test durations for main-branch traces only.

    ``pytest_test_duration_seconds`` deliberately omits ``pr`` to keep
    cardinality flat across PRs. The slowest-main dashboard still needs a
    branch-keyed input, so this companion metric is limited to ``pr="main"`` and
    capped to the slowest observed main tests. Recent persisted run-store rows
    are included so the metric is not empty between sparse main-branch runs.
    """
    extracted = (
        _extracted if _extracted is not None else _precompute_trace_rows(traces or [])
    )
    lines = [
        "# HELP pytest_main_test_duration_seconds Duration of main-branch pytest test spans.",
        "# TYPE pytest_main_test_duration_seconds gauge",
    ]
    latest: dict[tuple[str, ...], tuple[int, float]] = {}
    for trace_info, rows in extracted:
        if str(trace_info.get("pr") or "") != "main":
            continue
        trace_start = int(
            trace_info.get("latest_start_time", 0)
            or trace_info.get("start_time", 0)
            or 0
        )
        for row in rows:
            key = (
                str(row["provider"]),
                str(row["service_name"]),
                "main",
                str(row["status_code"]),
                str(row["test_class"]),
                str(row["test_function"]),
                str(row["test_job"]),
                str(row["test_module"]),
                str(row["test_nodeid"]),
            )
            duration = float(row["duration_seconds"])
            existing = latest.get(key)
            if existing is None or trace_start >= existing[0]:
                latest[key] = (trace_start, duration)
    store_now = time.time()
    for row, mtime in iter_recent_main_run_store_rows(now=store_now):
        nodeid = str(row.get("test_nodeid") or "")
        if not nodeid:
            continue
        node_parts = split_pytest_nodeid(nodeid)
        key = (
            "github_actions",
            str(
                row.get("service_name")
                or os.getenv("PYTEST_TRACE_EXPORTER_SERVICE_NAME", DEFAULT_SERVICE_NAME)
            ),
            "main",
            str(row.get("status_code") or "UNSET"),
            node_parts["test_class"],
            node_parts["test_function"],
            str(row.get("test_job") or "unknown"),
            node_parts["test_module"],
            nodeid,
        )
        duration = float(row.get("duration_seconds") or 0.0)
        existing = latest.get(key)
        if existing is None or int(mtime) >= existing[0]:
            latest[key] = (int(mtime), duration)
    max_series = env_int(
        "PYTEST_TRACE_EXPORTER_MAIN_DURATION_MAX_SERIES",
        DEFAULT_MAIN_DURATION_STORE_MAX_SERIES,
    )
    if max_series > 0 and len(latest) > max_series:
        latest = dict(
            sorted(latest.items(), key=lambda item: item[1][1], reverse=True)[
                :max_series
            ]
        )
    for key, (_trace_start, duration) in sorted(latest.items()):
        (
            provider,
            service_name,
            pr,
            status_code,
            test_class,
            test_function,
            test_job,
            test_module,
            test_nodeid,
        ) = key
        test_labels = {
            "provider": provider,
            "service_name": service_name,
            "pr": pr,
            "status_code": status_code,
            "test_class": test_class,
            "test_function": test_function,
            "test_job": test_job,
            "test_module": test_module,
            "test_nodeid": test_nodeid,
        }
        lines.append(
            f"pytest_main_test_duration_seconds{metric_labels(test_labels)} {duration:.9f}"
        )
    return lines


def extract_ci_runner_execution_metrics(
    traces: list[dict] | None = None,
    *,
    _extracted: list[tuple[dict[str, str | int], list[dict[str, str | float]]]]
    | None = None,
) -> list[str]:
    """Emit one low-cardinality series per pytest trace / runner execution.

    GitHub Actions matrix shards share the same workflow run id and logical job
    name, but each shard produces a distinct trace. Counting this metric is much
    cheaper than scanning every per-test duration series and deduplicating back
    to trace ids in Grafana.
    """
    extracted = (
        _extracted if _extracted is not None else _precompute_trace_rows(traces or [])
    )
    lines = [
        "# HELP pytest_ci_runner_execution_info One observed CI runner execution that emitted a pytest trace.",
        "# TYPE pytest_ci_runner_execution_info gauge",
    ]
    for trace_info, rows in extracted:
        if not rows:
            continue
        labels = {
            "pr": str(trace_info.get("pr", "none")),
            "provider": str(trace_info.get("provider", "unknown")),
            "run_id": str(
                trace_info.get("run_id", trace_info.get("trace_id", "unknown"))
            ),
            "service_name": str(trace_info.get("service_name", "unknown")),
            "test_job": str(trace_info.get("test_job", "unknown")),
            "trace_id": str(trace_info.get("trace_id", "unknown")),
        }
        lines.append(f"pytest_ci_runner_execution_info{metric_labels(labels)} 1")
    return lines


def _executed_test_count(outcomes: Counter[str], failed: int) -> int | None:
    # A failed session without its ERROR row is evidence of a failed job, not
    # an extra executed test. Unknown outcomes also make the count incomplete.
    if outcomes["unknown"] or failed > outcomes["failed"]:
        return None
    return sum(outcomes[name] for name in ("passed", "failed", "xfailed", "xpassed"))


def _rollup_outcome_lines(
    prefix: str, labels: dict[str, str], outcomes: Counter[str], executed: int | None
) -> list[str]:
    counts = dict(outcomes)
    if executed is not None:
        counts.setdefault("passed", 0)
        counts.setdefault("skipped", 0)
    # Replace any earlier denominator so last_over_time does not see it as current.
    value = "NaN" if executed is None else str(executed)
    lines = [f"{prefix}_executed_tests{metric_labels(labels)} {value}"]
    for name, count in sorted(counts.items()):
        lines.append(
            f"{prefix}_outcome_tests{metric_labels({**labels, 'outcome': name})} {count}"
        )
    return lines


def extract_run_rollup_metrics(
    traces: list[dict] | None = None,
    *,
    _extracted: list[tuple[dict[str, str | int], list[dict[str, str | float]]]]
    | None = None,
    _job_only_runs: set[str] | None = None,
) -> list[str]:
    """Emit one roll-up series per workflow-level pytest run.

    The caller is expected to pass the run's *complete* trace set (see
    :func:`settled_runs_complete_extracted`), not just the traces currently in
    the lookback window — otherwise the roll-up decays to a partial value as a
    run's job traces age out of the window one by one (which froze a wrong
    "100% pass" into Prometheus). Feeds the PR "Past Runs" table and the
    overview run/PR panels.

    Runs in ``_job_only_runs`` are still in flight and carry only their finished
    jobs (:func:`completed_job_results_extracted`): they get the per-job series
    and ``pytest_run_job_member_info``, but no run-level series and no jobs
    minted from the run store, which would release unfinished jobs' partials.
    """
    job_only_runs = _job_only_runs or set()
    extracted = (
        _extracted if _extracted is not None else _precompute_trace_rows(traces or [])
    )
    lines = [
        "# HELP pytest_run_start_time_seconds Start time (unix seconds) of a pytest run.",
        "# TYPE pytest_run_start_time_seconds gauge",
        "# HELP pytest_run_end_time_seconds End time (unix seconds) of a pytest run.",
        "# TYPE pytest_run_end_time_seconds gauge",
        "# HELP pytest_run_total_tests Number of tests recorded in a pytest run.",
        "# TYPE pytest_run_total_tests gauge",
        "# HELP pytest_run_failed_tests Number of failing tests in a pytest run.",
        "# TYPE pytest_run_failed_tests gauge",
        "# HELP pytest_run_executed_tests Number of executed tests in a run, or NaN when incomplete.",
        "# TYPE pytest_run_executed_tests gauge",
        "# HELP pytest_run_outcome_tests Number of recorded tests per outcome in a pytest run.",
        "# TYPE pytest_run_outcome_tests gauge",
        "# HELP pytest_run_duration_seconds Total duration (sum of test span durations) of a pytest run.",
        "# TYPE pytest_run_duration_seconds gauge",
        "# HELP pytest_run_wall_seconds Wall-clock elapsed time (max end - min start across the run's traces) of a pytest run.",
        "# TYPE pytest_run_wall_seconds gauge",
        "# HELP pytest_run_job_count Number of distinct jobs that contributed tests to a pytest run.",
        "# TYPE pytest_run_job_count gauge",
        "# HELP pytest_run_job_member_info Whether a job contributed tests to a pytest run.",
        "# TYPE pytest_run_job_member_info gauge",
        "# HELP pytest_run_job_total_tests Number of tests recorded in one job of a pytest run.",
        "# TYPE pytest_run_job_total_tests gauge",
        "# HELP pytest_run_job_passed_tests Passing tests, or recorded tests minus failures if outcomes are incomplete.",
        "# TYPE pytest_run_job_passed_tests gauge",
        "# HELP pytest_run_job_failed_tests Number of failing tests recorded in one job of a pytest run.",
        "# TYPE pytest_run_job_failed_tests gauge",
        "# HELP pytest_run_job_executed_tests Number of executed tests in a job, or NaN when incomplete.",
        "# TYPE pytest_run_job_executed_tests gauge",
        "# HELP pytest_run_job_outcome_tests Number of recorded tests per outcome in a pytest job.",
        "# TYPE pytest_run_job_outcome_tests gauge",
        "# HELP pytest_run_job_duration_seconds Total duration (sum of test span durations) for one job of a pytest run.",
        "# TYPE pytest_run_job_duration_seconds gauge",
        "# HELP pytest_run_job_wall_seconds Wall-clock elapsed time (max end - min start across the job's traces) for one job of a pytest run.",
        "# TYPE pytest_run_job_wall_seconds gauge",
    ]
    run_aggregates: dict[tuple[str, str, str, str], dict[str, object]] = {}
    job_aggregates: dict[tuple[str, str, str, str, str], dict[str, object]] = {}

    for trace_info, rows in extracted:
        # A trace whose run span errored must still register even if the read
        # returned no test rows for it (heavy truncation), so its failure floor
        # is not silently dropped.
        run_failed = 1 if int(trace_info.get("run_failed", 0) or 0) else 0
        if not rows and not run_failed:
            continue

        total = len(rows)
        # Failure floor: never report fewer failures than the run/session span's
        # non-zero exit status implies. A truncated large trace can lose the one
        # ERROR *test* span (making a red run look green) but still carries the
        # ERROR run span, so max(...) keeps the job red. See
        # docs/trace-completeness.md.
        outcomes = Counter(_test_outcome(row) for row in rows)
        failed = max(outcomes["failed"], run_failed)
        total_duration = fsum(float(r["duration_seconds"]) for r in rows)
        run_key = (
            str(trace_info.get("service_name", "unknown")),
            str(trace_info.get("provider", "unknown")),
            str(trace_info.get("pr", "none")),
            str(trace_info.get("run_id", trace_info.get("trace_id", "unknown"))),
        )
        if run_key not in run_aggregates:
            run_aggregates[run_key] = {
                "ci_event": str(trace_info.get("ci_event", "none")),
                "end_time": int(trace_info.get("end_time", 0) or 0),
                "failed": 0,
                "start_time": int(trace_info.get("start_time", 0) or 0),
                "job_names": set(),
                "total": 0,
                "total_duration": 0.0,
            }

        aggregate = run_aggregates[run_key]
        aggregate["failed"] = int(aggregate["failed"]) + failed
        aggregate["total"] = int(aggregate["total"]) + total
        aggregate["total_duration"] = (
            float(aggregate["total_duration"]) + total_duration
        )
        aggregate["end_time"] = max(
            int(aggregate["end_time"]), int(trace_info.get("end_time", 0) or 0)
        )

        trace_start_time = int(trace_info.get("start_time", 0) or 0)
        aggregate_start_time = int(aggregate["start_time"])
        if aggregate_start_time == 0 or (
            trace_start_time != 0 and trace_start_time < aggregate_start_time
        ):
            aggregate["start_time"] = trace_start_time

        # Same fallback as the store path (_update_run_store_counts) so job_key and
        # the reconcile store key always agree, even if `hardware` is absent.
        hardware = str(
            trace_info.get("hardware")
            or hardware_from_job(str(trace_info.get("test_job", "unknown")))
        )
        job_names = aggregate["job_names"]
        assert isinstance(job_names, set)
        # Track (test_job, hardware) pairs: the same test_job can run on more than
        # one hardware in a run (e.g. daily run_models_gpu on single- and multi-GPU),
        # which are distinct job executions.
        job_names.add((str(trace_info.get("test_job", "unknown")), hardware))

        job_key = run_key + (str(trace_info.get("test_job", "unknown")), hardware)
        if job_key not in job_aggregates:
            job_aggregates[job_key] = {
                "ci_event": str(trace_info.get("ci_event", "none")),
                "failed": 0,
                "total": 0,
                "total_duration": 0.0,
                "outcomes": Counter(),
                "start_time": 0,
                "end_time": 0,
            }
        job_aggregate = job_aggregates[job_key]
        job_aggregate["failed"] = int(job_aggregate["failed"]) + failed
        job_aggregate["total"] = int(job_aggregate["total"]) + total
        job_aggregate["outcomes"].update(outcomes)
        job_aggregate["total_duration"] = (
            float(job_aggregate["total_duration"]) + total_duration
        )
        job_aggregate["end_time"] = max(
            int(job_aggregate["end_time"]), int(trace_info.get("end_time", 0) or 0)
        )
        job_start_time = int(job_aggregate["start_time"])
        if job_start_time == 0 or (
            trace_start_time != 0 and trace_start_time < job_start_time
        ):
            job_aggregate["start_time"] = trace_start_time

    # Reconcile the in-window counts against the authoritative run-store union
    # (see :data:`_run_store_counts`). A run's late/out-of-order ERROR spans and
    # aged-out shards live in the store but may be absent from this render's
    # in-window rows — which is how a real failure froze as "0 failed" and large
    # runs undercounted "total". Take the per-field max so the metric never
    # reports fewer tests/failures than either source; the store is a superset in
    # practice, so this simply heals the snapshot. The counts come from an
    # in-memory cache populated by persist_run_rows this render — no extra I/O.
    store_counts = _run_store_counts_snapshot()

    # Raising the numbers on the job keys this render happened to see is not
    # enough: a shard can be missing from the window *entirely* — it aged out, or
    # the exporter restarted and rebuilt its membership from scratch mid-run —
    # and then it gets no row at all, so whatever partial sample it last emitted
    # stands in Prometheus forever. The run store is a PVC-backed union that
    # survives both, so mint the job keys it knows about and this render does
    # not. Only for runs already being rolled up: this heals a run's own missing
    # shards, it never resurrects a run the gate has not released.
    store_only_jobs: set[tuple[str, str, str, str, str, str]] = set()
    for run_key, run_aggregate in run_aggregates.items():
        service_name, provider, pr, run_id = run_key
        if run_id in job_only_runs:
            continue
        for (test_job, hardware), stored in store_counts.get(run_id, {}).items():
            job_key = (service_name, provider, pr, run_id, test_job, hardware)
            if job_key in job_aggregates:
                continue
            job_aggregates[job_key] = {
                "ci_event": run_aggregate.get("ci_event", "none"),
                "total": int(stored["total"]),
                "failed": int(stored["failed"]),
                "total_duration": float(stored["duration"]),
                "outcomes": stored["outcomes"],
                # The store keeps no timestamps (see _RUN_STORE_FIELDS), so this
                # job's own start/end are genuinely unknown. Left at 0, and the
                # wall metric is skipped below rather than published as a zero.
                "start_time": 0,
                "end_time": 0,
            }
            job_names = run_aggregate["job_names"]
            assert isinstance(job_names, set)
            job_names.add((test_job, hardware))
            store_only_jobs.add(job_key)

    reconciled_jobs: dict[
        tuple[str, str, str, str, str, str], tuple[int, int, float]
    ] = {}
    reconciled_runs: dict[tuple[str, str, str, str], tuple[int, int, float]] = {}
    run_outcomes: dict[tuple[str, str, str, str], Counter[str]] = {}
    for job_key, job_aggregate in job_aggregates.items():
        total = int(job_aggregate["total"])
        failed = int(job_aggregate["failed"])
        duration = float(job_aggregate["total_duration"])
        # Store counts are keyed by (test_job, hardware) so a test_job that ran on
        # more than one hardware reconciles each variant against its own totals.
        stored = store_counts.get(job_key[3], {}).get((job_key[4], job_key[5]))
        if stored is not None:
            stored_total = int(stored["total"])
            if stored_total > total or (
                stored_total == total
                and stored["outcomes"]["unknown"] < job_aggregate["outcomes"]["unknown"]
            ):
                # The persisted union includes shards outside the window.
                # Choose its complete outcome vector together with its total.
                job_aggregate["outcomes"] = stored["outcomes"]
            total = max(total, stored_total)
            failed = max(failed, int(stored["failed"]))
            duration = max(duration, float(stored["duration"]))
        reconciled_jobs[job_key] = (total, failed, duration)
        run_outcomes.setdefault(job_key[:4], Counter()).update(
            job_aggregate["outcomes"]
        )
        run_total, run_failed, run_duration = reconciled_runs.get(
            job_key[:4], (0, 0, 0.0)
        )
        reconciled_runs[job_key[:4]] = (
            run_total + total,
            run_failed + failed,
            run_duration + duration,
        )

    for (service_name, provider, pr, run_id), aggregate in sorted(
        run_aggregates.items()
    ):
        job_pairs = sorted(aggregate["job_names"])
        total, failed, total_duration = reconciled_runs.get(
            (service_name, provider, pr, run_id),
            (
                int(aggregate["total"]),
                int(aggregate["failed"]),
                float(aggregate["total_duration"]),
            ),
        )
        start_time_seconds = int(aggregate["start_time"]) / 1_000_000
        end_time_seconds = int(aggregate["end_time"]) / 1_000_000
        run_labels = {
            "ci_event": str(aggregate.get("ci_event", "none")),
            "pr": pr,
            "provider": provider,
            "run_id": run_id,
            "service_name": service_name,
        }
        if run_id in job_only_runs:
            for job_name, hardware in job_pairs:
                job_labels = dict(run_labels)
                job_labels["test_job"] = job_name
                job_labels["hardware"] = hardware
                lines.append(f"pytest_run_job_member_info{metric_labels(job_labels)} 1")
            continue
        # Every run-level rollup is emitted as a metric *value* keyed only by the
        # stable run identity. Earlier versions baked the mutable totals
        # (total_tests, failed_tests, job_count, ...) into labels on the
        # start-time metric. A label set IS the series identity in Prometheus, so
        # each re-aggregation while a run's job traces trickled in minted a brand
        # new series; last_over_time(...[range]) then resurrected every stale
        # snapshot and a single run showed up as many identical-run_id rows.
        # Keeping totals as values means the run stays one series whose value
        # simply updates as more of its traces arrive.
        lines.append(
            f"pytest_run_start_time_seconds{metric_labels(run_labels)} {start_time_seconds:.6f}"
        )
        lines.append(
            f"pytest_run_end_time_seconds{metric_labels(run_labels)} {end_time_seconds:.6f}"
        )
        lines.append(f"pytest_run_total_tests{metric_labels(run_labels)} {total}")
        lines.append(f"pytest_run_failed_tests{metric_labels(run_labels)} {failed}")
        outcomes = run_outcomes[(service_name, provider, pr, run_id)]
        lines.extend(
            _rollup_outcome_lines(
                "pytest_run",
                run_labels,
                outcomes,
                _executed_test_count(outcomes, failed),
            )
        )
        lines.append(
            f"pytest_run_duration_seconds{metric_labels(run_labels)} {total_duration:.6f}"
        )
        run_wall_seconds = (
            max(0.0, end_time_seconds - start_time_seconds)
            if start_time_seconds > 0
            else 0.0
        )
        lines.append(
            f"pytest_run_wall_seconds{metric_labels(run_labels)} {run_wall_seconds:.6f}"
        )
        lines.append(
            f"pytest_run_job_count{metric_labels(run_labels)} "
            f"{len({name for name, _hw in job_pairs})}"
        )
        for job_name, hardware in job_pairs:
            job_labels = dict(run_labels)
            job_labels["test_job"] = job_name
            job_labels["hardware"] = hardware
            lines.append(f"pytest_run_job_member_info{metric_labels(job_labels)} 1")

    for (service_name, provider, pr, run_id, test_job, hardware), aggregate in sorted(
        job_aggregates.items()
    ):
        total, failed, job_duration = reconciled_jobs.get(
            (service_name, provider, pr, run_id, test_job, hardware),
            (
                int(aggregate["total"]),
                int(aggregate["failed"]),
                float(aggregate["total_duration"]),
            ),
        )
        job_labels = {
            "ci_event": str(aggregate.get("ci_event", "none")),
            "hardware": hardware,
            "pr": pr,
            "provider": provider,
            "run_id": run_id,
            "service_name": service_name,
            "test_job": test_job,
        }
        lines.append(f"pytest_run_job_total_tests{metric_labels(job_labels)} {total}")
        outcomes = aggregate["outcomes"]
        executed = _executed_test_count(outcomes, failed)
        passed = max(0, total - failed) if executed is None else outcomes["passed"]
        lines.append(f"pytest_run_job_passed_tests{metric_labels(job_labels)} {passed}")
        lines.append(f"pytest_run_job_failed_tests{metric_labels(job_labels)} {failed}")
        lines.extend(
            _rollup_outcome_lines("pytest_run_job", job_labels, outcomes, executed)
        )
        lines.append(
            f"pytest_run_job_duration_seconds{metric_labels(job_labels)} {job_duration:.6f}"
        )
        if (
            service_name,
            provider,
            pr,
            run_id,
            test_job,
            hardware,
        ) not in store_only_jobs:
            job_start_seconds = int(aggregate["start_time"]) / 1_000_000
            job_end_seconds = int(aggregate["end_time"]) / 1_000_000
            wall_seconds = (
                max(0.0, job_end_seconds - job_start_seconds)
                if job_start_seconds > 0
                else 0.0
            )
            lines.append(
                f"pytest_run_job_wall_seconds{metric_labels(job_labels)} "
                f"{wall_seconds:.6f}"
            )
    return lines


def extract_per_run_metrics(
    traces: list[dict] | None = None,
    *,
    _extracted: list[tuple[dict[str, str | int], list[dict[str, str | float]]]]
    | None = None,
) -> list[str]:
    """Backward-compatible combination of per-test duration + run roll-ups.

    Computes both from the same (window) set. The live exporter no longer uses
    this — it feeds the roll-up its complete-set view (see
    :func:`settled_runs_complete_extracted`) — but it keeps the original
    single-call behavior for callers/tests that pass one trace list.
    """
    extracted = (
        _extracted if _extracted is not None else _precompute_trace_rows(traces or [])
    )
    return (
        extract_per_test_duration_metrics(_extracted=extracted)
        + extract_main_per_test_duration_metrics(_extracted=extracted)
        + extract_run_rollup_metrics(_extracted=extracted)
    )


# ---------------------------------------------------------------------------
# Run membership tracking — lets run roll-ups be computed over a run's COMPLETE
# set of job traces even after some have aged out of the lookback window.
# ---------------------------------------------------------------------------

_run_state_lock = threading.Lock()
# run_id -> set of trace_ids ever seen for that run.
_run_members: dict[str, set[str]] = {}
# run_id -> monotonic time a new trace_id was last added (i.e. last job arrival).
_run_last_growth: dict[str, float] = {}
# Drop membership for runs untouched for this long, to bound memory.
RUN_MEMBERSHIP_TTL_SECONDS = 86400.0


# Authoritative per-(run, job) test counts derived from the run-store UNION.
# The run store accumulates a run's COMPLETE, deduplicated rows across renders
# (see :func:`persist_run_rows`), so it captures late/out-of-order ERROR spans
# and shards that no single render's window ever holds — exactly what the
# in-window rollup can miss, freezing a wrong "0 failed" / undercounted "total"
# into Prometheus. :func:`persist_run_rows` already loads+merges the store for
# each changed run every render, so deriving these counts there is ~free; the
# rollup then reconciles against this in-memory cache with NO extra file I/O, so
# render time is unchanged. The count cache is keyed by run and job/hardware.
class _StoredJobCounts(TypedDict):
    total: int
    failed: int
    duration: float
    outcomes: Counter[str]


_JobCounts = dict[tuple[str, str], _StoredJobCounts]
_run_store_counts: OrderedDict[str, _JobCounts] = OrderedDict()
_run_store_counts_lock = threading.Lock()
# Bound memory: evict least-recently-written runs beyond this many entries.
_RUN_STORE_COUNTS_MAX = 20000


def _update_run_store_counts(
    run_id: str,
    rows: "Iterator[dict[str, str | float | None]]",
    failed_traces: dict[str, dict[str, str]] | None = None,
) -> None:
    """Recompute a run's per-job counts from its merged store rows and cache them.

    Called from :func:`persist_run_rows` with the already-built union, so it adds
    only one O(rows) pass over data we just merged — no additional I/O.

    ``failed_traces`` is the run's persisted ``trace_id -> {test_job, hardware}``
    map of shards whose run/session span errored (see :func:`persist_run_rows`).
    Each such shard raises its job's ``failed`` count to at least the number of
    failed shards, so a job whose ERROR *test* rows were never read back — the
    aged-out counterpart of the rollup's run-span floor — still reconciles to a
    non-zero failure count instead of decaying to a misleading "0 failed".
    """
    counts: _JobCounts = {}
    for r in rows:
        job = str(r.get("test_job", "") or "")
        # Key by (test_job, hardware) to match the rollup's job_key. Use the same
        # job-name fallback as the trace path so legacy store rows (written before
        # the hardware field existed) land on the same key and keep reconciling.
        hardware = str(r.get("hardware") or hardware_from_job(job))
        key = (job, hardware)
        entry = counts.get(key)
        if entry is None:
            entry = counts[key] = {
                "total": 0,
                "failed": 0,
                "duration": 0.0,
                "outcomes": Counter(),
            }
        entry["total"] += 1
        outcome = _test_outcome(r)
        entry["outcomes"][outcome] += 1
        if outcome == "failed":
            entry["failed"] += 1
        try:
            entry["duration"] += float(r.get("duration_seconds") or 0.0)
        except (TypeError, ValueError):
            pass
    if failed_traces:
        floor: dict[tuple[str, str], int] = {}
        for meta in failed_traces.values():
            job = str((meta or {}).get("test_job", "") or "")
            hardware = str((meta or {}).get("hardware") or hardware_from_job(job))
            key = (job, hardware)
            floor[key] = floor.get(key, 0) + 1
        for key, n in floor.items():
            entry = counts.get(key)
            if entry is None:
                entry = counts[key] = {
                    "total": 0,
                    "failed": 0,
                    "duration": 0.0,
                    "outcomes": Counter(),
                }
            entry["failed"] = max(entry["failed"], n)
    with _run_store_counts_lock:
        _run_store_counts[run_id] = counts
        _run_store_counts.move_to_end(run_id)
        while len(_run_store_counts) > _RUN_STORE_COUNTS_MAX:
            _run_store_counts.popitem(last=False)


def _run_store_counts_snapshot() -> dict[str, _JobCounts]:
    """Shallow copy of the count cache for lock-free reads during a render.

    Inner dicts are replaced wholesale by :func:`_update_run_store_counts` (never
    mutated in place), so sharing their references across the snapshot is safe.
    """
    with _run_store_counts_lock:
        return dict(_run_store_counts)


def _run_settle_seconds() -> float:
    """A run is 'complete' once no new job trace has arrived for this long.

    Reuses the trace-settle window: by the time a trace has settled, the run it
    belongs to has had a quiet period, so its roll-up can be emitted as a
    single stable series instead of one churning series per ingestion step.
    """
    return _trace_settle_seconds()


def record_run_membership(
    extracted: list[tuple[dict[str, str | int], list[dict[str, str | float]]]],
    now: float,
) -> None:
    with _run_state_lock:
        for trace_info, _rows in extracted:
            run_id = str(trace_info.get("run_id", ""))
            trace_id = str(trace_info.get("trace_id", ""))
            if not run_id or not trace_id:
                continue
            members = _run_members.setdefault(run_id, set())
            if trace_id not in members:
                members.add(trace_id)
                _run_last_growth[run_id] = now
        # Evict long-idle runs so the maps don't grow without bound.
        stale = [
            run_id
            for run_id, grown in _run_last_growth.items()
            if now - grown > RUN_MEMBERSHIP_TTL_SECONDS
        ]
        for run_id in stale:
            _run_members.pop(run_id, None)
            _run_last_growth.pop(run_id, None)


def settled_runs_complete_extracted(
    window_extracted: list[tuple[dict[str, str | int], list[dict[str, str | float]]]],
    now: float,
    settle_seconds: float,
    *,
    _run_active_lookup: Callable[[str, str], bool | None] | None = None,
) -> list[tuple[dict[str, str | int], list[dict[str, str | float]]]]:
    """Return complete per-run extracted rows for runs that are settled.

    For every run with at least one trace in the current window that looks
    finished, gather all of its member traces — the in-window ones plus any
    aged-out ones still cached — so the roll-up reflects the whole run. Aged-out
    members are resolved from the shaped cache (small per-entry, holds the whole
    window+) and, failing that, the raw trace cache. Runs still ingesting are
    skipped this cycle (so only one stable, complete series is ever emitted per
    run).

    "Finished" is decided by GitHub where we know the answer, and by trace
    quiescence otherwise. Quiescence alone is not enough: it only tracks when a
    *new* job trace joined the run, so a staggered GPU matrix that pauses two
    minutes between shard arrivals — while the shards already in flight keep
    filling with test spans — reads as complete. That is how a run froze
    "112 tests, 112 passed, 0 failed" into Prometheus at minute 16 of a
    two-hour run whose drill-down table went on to show 41 failures: the gate
    let the partial through, then skipped the run for the rest of its life
    because it never stopped ingesting, so nothing ever corrected it.
    """
    active_lookup = _run_active_lookup or cached_run_is_active
    by_trace_id: dict[
        str, tuple[dict[str, str | int], list[dict[str, str | float]]]
    ] = {}
    active_runs: set[str] = set()
    repo_by_run: dict[str, str] = {}
    for trace_info, rows in window_extracted:
        trace_id = str(trace_info.get("trace_id", ""))
        run_id = str(trace_info.get("run_id", ""))
        if trace_id:
            by_trace_id[trace_id] = (trace_info, rows)
        if run_id:
            active_runs.add(run_id)
            if not repo_by_run.get(run_id):
                repository = str(trace_info.get("repository", ""))
                if not repository:
                    repository = repository_from_pr_url(
                        str(trace_info.get("pr_url", ""))
                    )
                if repository:
                    repo_by_run[run_id] = repository

    # GitHub is authoritative when it has an answer for us; when it does not
    # (unknown repo, a run outside the active poller's bounded set, a cold cache
    # after a restart) we fall through to quiescence rather than withhold the
    # roll-up forever. Resolved before taking _run_state_lock so the lookup's own
    # lock is never nested inside it.
    still_running = {
        run_id
        for run_id in active_runs
        if active_lookup(repo_by_run.get(run_id, ""), run_id) is True
    }

    complete: list[tuple[dict[str, str | int], list[dict[str, str | float]]]] = []
    with _run_state_lock:
        for run_id in active_runs:
            if now - _run_last_growth.get(run_id, now) < settle_seconds:
                continue  # still ingesting — wait until it looks complete
            if run_id in still_running:
                continue  # GitHub says the run is still going — it is not final
            for trace_id in _run_members.get(run_id, set()):
                entry = by_trace_id.get(trace_id)
                if entry is not None:
                    complete.append(entry)
                    continue
                with _shaped_cache_lock:
                    shaped = _shaped_cache.get(trace_id)
                if shaped is not None:
                    complete.append(shaped)
                    continue
                cached = _trace_cache.get(trace_id)
                if cached is not None:
                    complete.append(extract_trace_rows(cached))
    return complete


def _job_release_grace_seconds() -> float:
    raw = os.getenv("PYTEST_TRACE_EXPORTER_JOB_RELEASE_GRACE_SECONDS")
    if raw is None or raw == "":
        return DEFAULT_JOB_RELEASE_GRACE_SECONDS
    try:
        return max(0.0, float(raw))
    except ValueError:
        return DEFAULT_JOB_RELEASE_GRACE_SECONDS


def _early_job_results_enabled() -> bool:
    return os.getenv("PYTEST_TRACE_EXPORTER_EARLY_JOB_RESULTS", "1") not in {
        "0",
        "false",
        "no",
    }


# trace_id -> wall-clock time after which it must be re-read once, because its
# job finished and the exporter's copy predates that. Rebuilt every render by
# completed_job_results_extracted; consumed by _iter_window_shaped_all, which
# moves these ahead of the ordinary re-fetch cadence.
_job_refetch_due: dict[str, float] = {}
_job_refetch_due_lock = threading.Lock()

# Why the last render held back each PR job it could have released early, one
# count per (run, test_job). Rebuilt by completed_job_results_extracted, read by
# the payload. Reasons, in the order they are checked:
#   no_listing   — no complete GitHub jobs listing for the run's attempt yet
#   unmatched    — no GitHub job name maps to this test_job
#   active       — a matching GitHub job is still queued or running
#   conclusion   — a matching job ended neither success nor failure
#   stale_read   — a trace was last read before completion + grace (re-read queued)
#   disagree     — the traces' failure state disagrees with GitHub's conclusion
EARLY_RELEASE_HOLD_REASONS = (
    "no_listing",
    "unmatched",
    "active",
    "conclusion",
    "stale_read",
    "disagree",
)
_last_jobs_held: dict[str, int] = {}


def completed_job_results_extracted(
    window_extracted: list[tuple[dict[str, str | int], list[dict[str, str | float]]]],
    released_runs: set[str],
) -> tuple[list[tuple[dict[str, str | int], list[dict[str, str | float]]]], set[str]]:
    """Traces of finished PR jobs whose run the roll-up gate still holds back.

    :func:`settled_runs_complete_extracted` releases a run only once GitHub says
    the whole run is over, so a two-minute check job used to wait for the last
    pytest shard: its counts reached Prometheus 8-11 minutes after its step
    ended. This releases one *job* of a still-running PR run when all of:

    * GitHub's (complete) jobs listing for the run's attempt matches the job,
      and every matching GitHub job is completed with ``success`` or
      ``failure`` — cancelled, skipped and the rest wait for the run;
    * every trace of the job was read at least the release grace after the
      last matching GitHub job completed (or has settled). Read times are the
      render's start, so they never overstate freshness. A trace that is not
      yet is queued for an early re-read (see :data:`_job_refetch_due`);
    * the traces agree with GitHub: they show a failure exactly when GitHub
      says the job failed. Tempo can surface a failing test's span minutes
      after its neighbours (see ``DEFAULT_TRACE_REVERIFY_SECONDS``), so a read
      that has not seen it yet would publish a red job as green; disagreement
      waits for the run gate instead.

    Only the job-level series are emitted for such a run (the caller passes the
    returned run ids as ``_job_only_runs``); the run-level roll-up still waits
    for the gate and still has the final say, re-emitting every job with its
    complete trace set. Branch and daily runs are left to the gate: their
    run-level panels sum job series across hardware and would read a partial
    run as a finished one.

    Returns ``(extracted rows of the released jobs, their run ids)``.
    """
    if not _early_job_results_enabled():
        with _job_refetch_due_lock:
            _job_refetch_due.clear()
        return [], set()
    grace = _job_release_grace_seconds()

    by_run: dict[
        str,
        dict[str, list[tuple[dict[str, str | int], list[dict[str, str | float]]]]],
    ] = {}
    repo_by_run: dict[str, str] = {}
    for trace_info, rows in window_extracted:
        run_id = str(trace_info.get("run_id", ""))
        pr = str(trace_info.get("pr", ""))
        test_job = str(trace_info.get("test_job", ""))
        if not run_id or run_id in released_runs or not pr.isdigit():
            continue
        if not test_job or test_job == "unknown":
            continue
        by_run.setdefault(run_id, {}).setdefault(test_job, []).append(
            (trace_info, rows)
        )
        if not repo_by_run.get(run_id):
            repository = str(trace_info.get("repository", "")) or (
                repository_from_pr_url(str(trace_info.get("pr_url", "")))
            )
            if repository:
                repo_by_run[run_id] = repository

    # Forget listings of runs long gone, so the map stays bounded.
    horizon = time.monotonic() - active_lookback_seconds()
    with _run_activity_cache_lock:
        for key in [k for k, v in _run_job_states.items() if v[0] < horizon]:
            del _run_job_states[key]

    released: list[tuple[dict[str, str | int], list[dict[str, str | float]]]] = []
    released_run_ids: set[str] = set()
    due: dict[str, float] = {}
    held = dict.fromkeys(EARLY_RELEASE_HOLD_REASONS, 0)
    for run_id, jobs in by_run.items():
        run_db_id, attempt = split_run_id(run_id)
        with _run_activity_cache_lock:
            listing = _run_job_states.get((repo_by_run.get(run_id, ""), run_db_id))
        if listing is None or listing[1] != attempt:
            held["no_listing"] += len(jobs)
            continue
        forms = _job_name_forms(set(jobs))
        github_jobs: dict[str, list[GitHubJobState]] = {}
        for state in listing[2]:
            canonical = _match_job_name(state.name, forms)
            if canonical:
                github_jobs.setdefault(canonical, []).append(state)

        for test_job, entries in jobs.items():
            states = github_jobs.get(test_job)
            if not states:
                held["unmatched"] += 1
                continue
            if any(
                st.status in GITHUB_ACTIVE_STATUSES or st.completed_at is None
                for st in states
            ):
                held["active"] += 1
                continue
            conclusions = {st.conclusion for st in states}
            if not conclusions <= {"success", "failure"}:
                held["conclusion"] += 1
                continue
            not_before = max(float(st.completed_at or 0) for st in states) + grace
            stale: list[str] = []
            with _shaped_cache_lock:
                for trace_info, _rows in entries:
                    trace_id = str(trace_info.get("trace_id", ""))
                    settled, fetched_at = _shaped_meta.get(trace_id, (False, 0.0))
                    if not settled and fetched_at < not_before:
                        stale.append(trace_id)
            if stale:
                for trace_id in stale:
                    due[trace_id] = not_before
                held["stale_read"] += 1
                continue
            failed = sum(
                max(
                    sum(1 for r in rows if str(r["status_code"]) == "ERROR"),
                    1 if int(info.get("run_failed", 0) or 0) else 0,
                )
                for info, rows in entries
            )
            if (failed > 0) != ("failure" in conclusions):
                held["disagree"] += 1
                continue
            released.extend(entries)
            released_run_ids.add(run_id)

    with _job_refetch_due_lock:
        _job_refetch_due.clear()
        _job_refetch_due.update(due)
        _last_jobs_held.clear()
        _last_jobs_held.update(held)
    return released, released_run_ids


def extract_average_metrics(
    traces: list[dict],
    *,
    _extracted: list[tuple[dict[str, str | int], list[dict[str, str | float]]]]
    | None = None,
) -> list[str]:
    extracted = _extracted if _extracted is not None else _precompute_trace_rows(traces)
    # Only pytest_test_last_failure_info is emitted here. The per-test
    # pytest_test_{average_duration_seconds,run_count,failure_count} gauges used
    # to be emitted too, but at real transformers-CI scale (~44k distinct tests
    # per window) they were ~133k series / ~50 MiB of the payload and NO
    # dashboard ever queried them — Grafana already derives the same numbers
    # from pytest_test_duration_seconds (count by status_code, avg by test) and
    # the pytest_run_* rollups. Dropping them keeps the payload (and exporter
    # RSS) bounded. The failure aggregation below is still needed for the
    # last-failure pointer.
    lines = [
        "# HELP pytest_test_last_failure_info Pointer to the most recent failing trace for this pytest test span.",
        "# TYPE pytest_test_last_failure_info gauge",
    ]
    aggregates: dict[tuple[str, str, str, str, str], dict] = {}

    for trace_info, rows in extracted:
        trace_start = int(trace_info.get("latest_start_time", 0) or 0)
        trace_id = str(trace_info.get("trace_id", "unknown"))
        # The CI run the failure belongs to. Needed because a trace is NOT a run:
        # one `run_models_gpu` run produces ~19 per-model traces, so `trace_id`
        # alone cannot answer "has this test failed in the last N runs of its
        # job?" — the question the dashboard's Sticky Failures panels ask.
        run_id = str(trace_info.get("run_id", "") or "unknown")
        for row in rows:
            # Only failing tests produce a line, so passing rows (the ~1M-row
            # majority of a busy window) are skipped before any key is built.
            # test_class/function/module derive from the nodeid, so taking them
            # from the first failing row equals taking them from the first row.
            if str(row["status_code"]) != "ERROR":
                continue
            key = (
                str(row["service_name"]),
                str(row["test_job"]),
                str(row["pr"]),
                str(row["provider"]),
                str(row["test_nodeid"]),
            )
            if key not in aggregates:
                aggregates[key] = {
                    "failure_count": 0,
                    "last_failure_start_time": 0,
                    "last_failure_trace_id": "",
                    "last_failure_run_id": "",
                    "last_failure_exception_type": "",
                    "test_class": str(row["test_class"]),
                    "test_function": str(row["test_function"]),
                    "test_module": str(row["test_module"]),
                }
            aggregates[key]["failure_count"] += 1
            if trace_start >= aggregates[key]["last_failure_start_time"]:
                aggregates[key]["last_failure_start_time"] = trace_start
                aggregates[key]["last_failure_trace_id"] = trace_id
                aggregates[key]["last_failure_run_id"] = run_id
                aggregates[key]["last_failure_exception_type"] = (
                    str(row.get("exception_type", "")) or "unknown"
                )

    for (service_name, test_job, pr, provider, test_nodeid), aggregate in sorted(
        aggregates.items()
    ):
        # Only failing tests produce a line now, so skip the (expensive at ~44k
        # tests) label-building entirely for the passing majority.
        if int(aggregate["failure_count"]) <= 0:
            continue
        labels = {
            "pr": pr,
            "test_job": test_job,
            "provider": provider,
            "service_name": service_name,
            "test_class": str(aggregate["test_class"]),
            "test_function": str(aggregate["test_function"]),
            "test_module": str(aggregate["test_module"]),
            "test_nodeid": test_nodeid,
            "trace_id": str(aggregate["last_failure_trace_id"]),
            # Additive, with a safe default: every existing consumer ignores
            # unknown labels, and queries that group by the old label set are
            # unaffected. Series churn on this pointer metric is what makes a
            # failure history queryable at all — each time the latest failure
            # moves, a new (trace_id, run_id) series appears and Prometheus keeps
            # the old one, so `count by (test_nodeid, test_job)` over a window
            # counts failing RUNS once run_id is present.
            "run_id": str(aggregate["last_failure_run_id"]) or "unknown",
            # No stacktrace label here — the trace_id pointer is enough for the
            # dashboard to deep-link into the Tempo trace view.
            "exception_type": str(aggregate["last_failure_exception_type"]),
        }
        lines.append(f"pytest_test_last_failure_info{metric_labels(labels)} 1")

    return lines


def extract_average_resource_metrics(
    records: list[dict[str, str | float | int]],
) -> list[str]:
    lines = [
        "# HELP pytest_test_average_cpu_time_seconds Average process CPU time delta across recorded test runs.",
        "# TYPE pytest_test_average_cpu_time_seconds gauge",
        "# HELP pytest_test_average_rss_peak_bytes Average peak RSS across recorded test runs.",
        "# TYPE pytest_test_average_rss_peak_bytes gauge",
        "# HELP pytest_test_average_rss_delta_bytes Average RSS delta across recorded test runs.",
        "# TYPE pytest_test_average_rss_delta_bytes gauge",
        "# HELP pytest_test_average_cuda_peak_allocated_bytes Average peak CUDA allocated bytes across recorded test runs.",
        "# TYPE pytest_test_average_cuda_peak_allocated_bytes gauge",
        "# HELP pytest_test_average_cuda_delta_bytes Average CUDA allocated bytes a test leaves behind for the next test in its process (retained memory).",
        "# TYPE pytest_test_average_cuda_delta_bytes gauge",
        "# HELP pytest_test_average_cuda_delta_after_gc_bytes Average CUDA bytes still allocated after a gc.collect() at test end; non-zero means a live reference, not uncollected garbage. Only present when the gc probe is enabled.",
        "# TYPE pytest_test_average_cuda_delta_after_gc_bytes gauge",
        "# HELP pytest_test_resource_run_count Number of recorded resource samples for a given test.",
        "# TYPE pytest_test_resource_run_count gauge",
    ]
    aggregates: dict[tuple[str, str, str, str, str], dict[str, str | list[float]]] = {}

    for record in records:
        service_name = str(record.get("service_name", "unknown"))
        test_job = str(record.get("test_job", record.get("test_suite", "unknown")))
        pr = str(record.get("pr", "none"))
        provider = str(record.get("provider", "unknown"))
        test_nodeid = str(record.get("test_nodeid", "unknown"))
        key = (service_name, test_job, pr, provider, test_nodeid)
        if key not in aggregates:
            aggregates[key] = {
                "cpu_time_seconds": [],
                "rss_delta_bytes": [],
                "rss_peak_bytes": [],
                "cuda_peak_allocated_bytes": [],
                "cuda_delta_bytes": [],
                "cuda_delta_after_gc_bytes": [],
                "test_class": str(record.get("test_class", "")),
                "test_function": str(record.get("test_function", "")),
                "test_module": str(record.get("test_module", "")),
            }

        aggregate = aggregates[key]
        for metric_name in (
            "cpu_time_seconds",
            "rss_delta_bytes",
            "rss_peak_bytes",
            "cuda_peak_allocated_bytes",
            # Records written before these fields existed simply have no value
            # here, so the aggregate stays empty and no series is emitted.
            "cuda_delta_bytes",
            "cuda_delta_after_gc_bytes",
        ):
            value = record.get(metric_name)
            metric_values = aggregate[metric_name]
            assert isinstance(metric_values, list)
            if isinstance(value, (int, float)):
                metric_values.append(float(value))

    for (service_name, test_job, pr, provider, test_nodeid), aggregate in sorted(
        aggregates.items()
    ):
        labels = {
            "pr": pr,
            "test_job": test_job,
            "provider": provider,
            "service_name": service_name,
            "test_class": str(aggregate["test_class"]),
            "test_function": str(aggregate["test_function"]),
            "test_module": str(aggregate["test_module"]),
            "test_nodeid": test_nodeid,
        }
        resource_count = len(aggregate["cpu_time_seconds"])  # type: ignore[arg-type]
        lines.append(
            f"pytest_test_resource_run_count{metric_labels(labels)} {resource_count}"
        )
        for metric_name, prom_name in (
            ("cpu_time_seconds", "pytest_test_average_cpu_time_seconds"),
            ("rss_peak_bytes", "pytest_test_average_rss_peak_bytes"),
            ("rss_delta_bytes", "pytest_test_average_rss_delta_bytes"),
            (
                "cuda_peak_allocated_bytes",
                "pytest_test_average_cuda_peak_allocated_bytes",
            ),
            ("cuda_delta_bytes", "pytest_test_average_cuda_delta_bytes"),
            (
                "cuda_delta_after_gc_bytes",
                "pytest_test_average_cuda_delta_after_gc_bytes",
            ),
        ):
            metric_values = aggregate[metric_name]
            assert isinstance(metric_values, list)
            if not metric_values:
                continue
            lines.append(
                f"{prom_name}{metric_labels(labels)} {fsum(metric_values) / len(metric_values):.9f}"
            )

    return lines


# Cumulative traces fetched+shaped since process start; only mutated under the
# render cache lock (one render at a time), so a plain int is safe. Exposed as a
# counter so the dashboard can take rate() for throughput.
_traces_processed_total = 0

_http_metrics_lock = threading.Lock()
_http_requests_total: dict[tuple[str, str, str], int] = {}
_http_request_duration_seconds_total: dict[tuple[str, str, str], float] = {}
_http_response_bytes_total: dict[tuple[str, str, str], int] = {}

# Dashboard page views, reported by a beacon in each dashboard's hidden loader
# panel (GET /page-view?d=<uid>). Grafana OSS only counts requests per route
# pattern, so this is the only per-dashboard view count. The label is
# client-supplied: it must look like a dashboard uid, and past the cap every
# new value folds into "other" so a scripted caller cannot blow up cardinality.
_PAGE_VIEW_UID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
_PAGE_VIEW_MAX_DASHBOARDS = 50
_page_views_total: dict[str, int] = {}


def _observe_http_request(
    route: str,
    status: int,
    duration_seconds: float,
    response_bytes: int,
    cache: str = "none",
) -> None:
    key = (route, str(status), cache)
    with _http_metrics_lock:
        _http_requests_total[key] = _http_requests_total.get(key, 0) + 1
        _http_request_duration_seconds_total[key] = (
            _http_request_duration_seconds_total.get(key, 0.0) + duration_seconds
        )
        _http_response_bytes_total[key] = (
            _http_response_bytes_total.get(key, 0) + response_bytes
        )


def _observe_page_view(dashboard: str) -> bool:
    """Count one view of ``dashboard``; False when it is not a valid uid."""
    if not _PAGE_VIEW_UID_RE.fullmatch(dashboard):
        return False
    with _http_metrics_lock:
        if (
            dashboard not in _page_views_total
            and len(_page_views_total) >= _PAGE_VIEW_MAX_DASHBOARDS
        ):
            dashboard = "other"
        _page_views_total[dashboard] = _page_views_total.get(dashboard, 0) + 1
    return True


def _http_metric_lines() -> list[str]:
    with _http_metrics_lock:
        request_counts = dict(_http_requests_total)
        duration_counts = dict(_http_request_duration_seconds_total)
        byte_counts = dict(_http_response_bytes_total)
        page_views = dict(_page_views_total)

    lines = [
        "# HELP pytest_trace_exporter_http_requests_total HTTP requests served by the trace-exporter helper endpoints.",
        "# TYPE pytest_trace_exporter_http_requests_total counter",
    ]
    for key, count in sorted(request_counts.items()):
        route, status, cache = key
        lines.append(
            f"pytest_trace_exporter_http_requests_total"
            f"{metric_labels({'route': route, 'status': status, 'cache': cache})} {count}"
        )
    lines.extend(
        [
            "# HELP pytest_trace_exporter_http_request_duration_seconds_total Total wall-clock seconds spent serving trace-exporter HTTP requests.",
            "# TYPE pytest_trace_exporter_http_request_duration_seconds_total counter",
        ]
    )
    for key, duration in sorted(duration_counts.items()):
        route, status, cache = key
        lines.append(
            f"pytest_trace_exporter_http_request_duration_seconds_total"
            f"{metric_labels({'route': route, 'status': status, 'cache': cache})} {duration:.6f}"
        )
    lines.extend(
        [
            "# HELP pytest_trace_exporter_http_response_bytes_total Bytes served by trace-exporter HTTP requests.",
            "# TYPE pytest_trace_exporter_http_response_bytes_total counter",
        ]
    )
    for key, byte_count in sorted(byte_counts.items()):
        route, status, cache = key
        lines.append(
            f"pytest_trace_exporter_http_response_bytes_total"
            f"{metric_labels({'route': route, 'status': status, 'cache': cache})} {byte_count}"
        )
    lines.extend(
        [
            "# HELP pytest_trace_exporter_page_views_total Grafana dashboard page views, reported by each dashboard's loader panel.",
            "# TYPE pytest_trace_exporter_page_views_total counter",
        ]
    )
    for dashboard, count in sorted(page_views.items()):
        lines.append(
            f"pytest_trace_exporter_page_views_total{metric_labels({'dashboard': dashboard})} {count}"
        )
    return lines


# Render profile. ``render_duration_seconds`` says a render took three minutes;
# these say where. Each render records wall-clock per phase (search, fetch+shape,
# each extract group, the disk write, ...) and a snapshot is taken when it
# finishes, so the payload always describes the PREVIOUS completed render: the
# one being written cannot report its own write. ``other`` is the render's
# wall-clock minus every named phase, so a phase nobody timed still shows up.
_render_profile_lock = threading.Lock()
_render_started: float | None = None
_render_phases: dict[str, float] = {}
_render_counts: dict[str, int] = {}
_last_render_phases: dict[str, float] = {}
_last_render_counts: dict[str, int] = {}
_render_phase_seconds_total: dict[str, float] = {}
_renders_total = 0
_refresh_pause_seconds_total: dict[str, float] = {}
_refresh_pauses_total: dict[str, int] = {}
# Soft-limit cache drops, by cache (trace = raw traces, shaped = shaped window).
_memory_relief_total: dict[str, int] = {}

# Outbound calls, from every thread (render, fetch pool, HTTP handlers).
_upstream_requests_total: dict[tuple[str, str], int] = {}
_upstream_request_seconds_total: dict[tuple[str, str], float] = {}
_upstream_response_bytes_total: dict[str, int] = {}
_github_rate_limit: dict[str, float] = {}


def _begin_render() -> None:
    global _render_started
    with _render_profile_lock:
        _render_started = time.monotonic()
        _render_phases.clear()
        _render_counts.clear()


def _finish_render() -> None:
    global _render_started, _renders_total
    with _render_profile_lock:
        if _render_started is None:
            return
        phases = dict(_render_phases)
        wall = time.monotonic() - _render_started
        phases["other"] = max(0.0, wall - fsum(phases.values()))
        _last_render_phases.clear()
        _last_render_phases.update(phases)
        _last_render_counts.clear()
        _last_render_counts.update(_render_counts)
        for phase, seconds in phases.items():
            _render_phase_seconds_total[phase] = (
                _render_phase_seconds_total.get(phase, 0.0) + seconds
            )
        _renders_total += 1
        _render_started = None


def _add_render_phase(phase: str, seconds: float) -> None:
    with _render_profile_lock:
        _render_phases[phase] = _render_phases.get(phase, 0.0) + max(0.0, seconds)


def _render_phase_seconds(phase: str) -> float:
    with _render_profile_lock:
        return _render_phases.get(phase, 0.0)


@contextmanager
def _render_phase(phase: str) -> Iterator[None]:
    started = time.monotonic()
    try:
        yield
    finally:
        _add_render_phase(phase, time.monotonic() - started)


def _set_render_count(name: str, value: int) -> None:
    with _render_profile_lock:
        _render_counts[name] = value


def _add_render_count(name: str, value: int) -> None:
    with _render_profile_lock:
        _render_counts[name] = _render_counts.get(name, 0) + value


def _observe_refresh_pause(reason: str, seconds: float) -> None:
    with _render_profile_lock:
        _refresh_pauses_total[reason] = _refresh_pauses_total.get(reason, 0) + 1
        _refresh_pause_seconds_total[reason] = (
            _refresh_pause_seconds_total.get(reason, 0.0) + seconds
        )


def _observe_upstream_request(
    upstream: str, outcome: str, seconds: float, response_bytes: int
) -> None:
    key = (upstream, outcome)
    with _render_profile_lock:
        _upstream_requests_total[key] = _upstream_requests_total.get(key, 0) + 1
        _upstream_request_seconds_total[key] = (
            _upstream_request_seconds_total.get(key, 0.0) + seconds
        )
        _upstream_response_bytes_total[upstream] = (
            _upstream_response_bytes_total.get(upstream, 0) + response_bytes
        )


def _observe_github_rate_limit(headers: object) -> None:
    """Keep the last X-RateLimit-* values GitHub reported (the core budget)."""
    get = getattr(headers, "get", None)
    if get is None:
        return
    values: dict[str, float] = {}
    for key, header in (
        ("limit", "X-RateLimit-Limit"),
        ("remaining", "X-RateLimit-Remaining"),
        ("reset", "X-RateLimit-Reset"),
    ):
        raw = get(header)
        try:
            values[key] = float(raw)
        except (TypeError, ValueError):
            continue
    if values:
        with _render_profile_lock:
            _github_rate_limit.update(values)


def _render_profile_lines() -> list[str]:
    with _render_profile_lock:
        last_phases = sorted(_last_render_phases.items())
        last_counts = sorted(_last_render_counts.items())
        phase_totals = sorted(_render_phase_seconds_total.items())
        renders = _renders_total
        pauses = sorted(_refresh_pauses_total.items())
        pause_seconds = sorted(_refresh_pause_seconds_total.items())
        relief = sorted(_memory_relief_total.items())
        upstream_requests = sorted(_upstream_requests_total.items())
        upstream_seconds = sorted(_upstream_request_seconds_total.items())
        upstream_bytes = sorted(_upstream_response_bytes_total.items())
        rate_limit = dict(_github_rate_limit)

    lines = [
        "# HELP pytest_trace_exporter_renders_total Background renders completed since start.",
        "# TYPE pytest_trace_exporter_renders_total counter",
        f"pytest_trace_exporter_renders_total {renders}",
    ]
    if last_phases:
        lines.append(
            "# HELP pytest_trace_exporter_render_phase_seconds Wall-clock per phase of the last completed render (other = unattributed)."
        )
        lines.append("# TYPE pytest_trace_exporter_render_phase_seconds gauge")
        for phase, seconds in last_phases:
            lines.append(
                f"pytest_trace_exporter_render_phase_seconds"
                f"{metric_labels({'phase': phase})} {seconds:.6f}"
            )
    if phase_totals:
        lines.append(
            "# HELP pytest_trace_exporter_render_phase_seconds_total Wall-clock per render phase, summed over completed renders."
        )
        lines.append("# TYPE pytest_trace_exporter_render_phase_seconds_total counter")
        for phase, seconds in phase_totals:
            lines.append(
                f"pytest_trace_exporter_render_phase_seconds_total"
                f"{metric_labels({'phase': phase})} {seconds:.6f}"
            )
    counts = dict(last_counts)
    trace_sources = [
        (source, counts[source])
        for source in (
            "window",
            "cached",
            "fetched",
            "deferred",
            "fetch_failed",
            "job_refetch",
        )
        if source in counts
    ]
    if trace_sources:
        lines.append(
            "# HELP pytest_trace_exporter_render_traces Traces in the last completed render, by source (cached = no Tempo read)."
        )
        lines.append("# TYPE pytest_trace_exporter_render_traces gauge")
        for source, value in trace_sources:
            lines.append(
                f"pytest_trace_exporter_render_traces"
                f"{metric_labels({'source': source})} {value}"
            )
    for name, help_text in (
        ("payload_lines", "Lines in the last completed payload."),
        ("payload_bytes", "Size of the last completed payload."),
    ):
        if name in counts:
            lines.append(f"# HELP pytest_trace_exporter_{name} {help_text}")
            lines.append(f"# TYPE pytest_trace_exporter_{name} gauge")
            lines.append(f"pytest_trace_exporter_{name} {counts[name]}")
    if pauses:
        lines.append(
            "# HELP pytest_trace_exporter_refresh_pauses_total Pauses between renders, by reason (slow = the render exceeded the slow threshold and took the cooldown)."
        )
        lines.append("# TYPE pytest_trace_exporter_refresh_pauses_total counter")
        for reason, value in pauses:
            lines.append(
                f"pytest_trace_exporter_refresh_pauses_total"
                f"{metric_labels({'reason': reason})} {value}"
            )
        lines.append(
            "# HELP pytest_trace_exporter_refresh_pause_seconds_total Seconds paused between renders, by reason."
        )
        lines.append("# TYPE pytest_trace_exporter_refresh_pause_seconds_total counter")
        for reason, seconds in pause_seconds:
            lines.append(
                f"pytest_trace_exporter_refresh_pause_seconds_total"
                f"{metric_labels({'reason': reason})} {seconds:.3f}"
            )
    if relief:
        lines.append(
            "# HELP pytest_trace_exporter_memory_relief_total Cache drops because RSS was over the soft limit, by cache."
        )
        lines.append("# TYPE pytest_trace_exporter_memory_relief_total counter")
        for cache, value in relief:
            lines.append(
                f"pytest_trace_exporter_memory_relief_total"
                f"{metric_labels({'cache': cache})} {value}"
            )
    if upstream_requests:
        lines.append(
            "# HELP pytest_trace_exporter_upstream_requests_total Outbound requests to Tempo, Prometheus and GitHub, by outcome."
        )
        lines.append("# TYPE pytest_trace_exporter_upstream_requests_total counter")
        for (upstream, outcome), value in upstream_requests:
            lines.append(
                f"pytest_trace_exporter_upstream_requests_total"
                f"{metric_labels({'upstream': upstream, 'outcome': outcome})} {value}"
            )
        lines.append(
            "# HELP pytest_trace_exporter_upstream_request_seconds_total Wall-clock spent waiting on outbound requests, by outcome."
        )
        lines.append(
            "# TYPE pytest_trace_exporter_upstream_request_seconds_total counter"
        )
        for (upstream, outcome), seconds in upstream_seconds:
            lines.append(
                f"pytest_trace_exporter_upstream_request_seconds_total"
                f"{metric_labels({'upstream': upstream, 'outcome': outcome})} {seconds:.6f}"
            )
        lines.append(
            "# HELP pytest_trace_exporter_upstream_response_bytes_total Response bytes read from outbound requests."
        )
        lines.append(
            "# TYPE pytest_trace_exporter_upstream_response_bytes_total counter"
        )
        for upstream, value in upstream_bytes:
            lines.append(
                f"pytest_trace_exporter_upstream_response_bytes_total"
                f"{metric_labels({'upstream': upstream})} {value}"
            )
    for key, name, help_text in (
        (
            "limit",
            "github_rate_limit",
            "GitHub API request budget per window, as last reported.",
        ),
        (
            "remaining",
            "github_rate_limit_remaining",
            "GitHub API requests left in the window, as last reported.",
        ),
        (
            "reset",
            "github_rate_limit_reset_timestamp_seconds",
            "Unix time the GitHub API budget resets, as last reported.",
        ),
    ):
        if key in rate_limit:
            lines.append(f"# HELP pytest_trace_exporter_{name} {help_text}")
            lines.append(f"# TYPE pytest_trace_exporter_{name} gauge")
            lines.append(f"pytest_trace_exporter_{name} {rate_limit[key]:.0f}")
    return lines


def _process_resident_bytes() -> int | None:
    """Current resident set size (RSS) of this process in bytes.

    Reads ``/proc/self/statm`` (Linux, stdlib, no deps). Returns None where it
    isn't available (e.g. a non-Linux dev box) so callers just omit the metric.
    """
    try:
        with open("/proc/self/statm", encoding="ascii") as statm:
            rss_pages = int(statm.read().split()[1])
        return rss_pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return None


def _exporter_self_metric_lines(render_seconds: float) -> list[str]:
    """Self-observability metrics for the exporter itself (speed, throughput,
    memory) — surfaced on the CI stack-health dashboard."""
    lines = [
        "# HELP pytest_trace_exporter_render_duration_seconds Wall-clock to fetch+shape the window on the last refresh.",
        "# TYPE pytest_trace_exporter_render_duration_seconds gauge",
        f"pytest_trace_exporter_render_duration_seconds {render_seconds:.6f}",
        "# HELP pytest_trace_exporter_traces_processed_total Traces fetched and shaped since start.",
        "# TYPE pytest_trace_exporter_traces_processed_total counter",
        f"pytest_trace_exporter_traces_processed_total {_traces_processed_total}",
        # Wall-clock time of this render, baked into the payload. Because the
        # payload is served from disk and survives a restart, a stuck/crashed
        # exporter keeps serving an old file with an old timestamp — alert on
        # time() - this gauge to catch a payload that has gone stale.
        "# HELP pytest_trace_exporter_last_render_timestamp_seconds Unix time this payload was rendered.",
        "# TYPE pytest_trace_exporter_last_render_timestamp_seconds gauge",
        f"pytest_trace_exporter_last_render_timestamp_seconds {time.time():.3f}",
        # Configured limits, emitted so dashboards compute exporter "pressure"
        # (window saturation, memory headroom) against the live config instead of
        # hardcoded constants that silently drift when the deployment changes.
        "# HELP pytest_trace_exporter_limit Configured max traces fetched per render (PYTEST_TRACE_EXPORTER_LIMIT).",
        "# TYPE pytest_trace_exporter_limit gauge",
        f"pytest_trace_exporter_limit {env_int('PYTEST_TRACE_EXPORTER_LIMIT', DEFAULT_LIMIT)}",
        "# HELP pytest_trace_exporter_mem_soft_bytes Soft RSS ceiling in bytes; cache is dropped above this (0 = disabled).",
        "# TYPE pytest_trace_exporter_mem_soft_bytes gauge",
        f"pytest_trace_exporter_mem_soft_bytes {_mem_soft_limit_bytes()}",
    ]
    # Per-reason trace-fetch failures. ``too_large`` means a trace exceeded
    # Tempo's read-path message limit and was dropped whole (its job disappears
    # from the run store and the roll-up) — the CI Health dashboard alerts on it.
    lines.append(
        "# HELP pytest_trace_exporter_trace_fetch_errors_total Trace fetches that failed, by reason (too_large = over Tempo's read limit)."
    )
    lines.append("# TYPE pytest_trace_exporter_trace_fetch_errors_total counter")
    with _trace_fetch_errors_lock:
        fetch_errors = sorted(_trace_fetch_errors.items())
    for reason, count in fetch_errors:
        lines.append(
            f'pytest_trace_exporter_trace_fetch_errors_total{{reason="{reason}"}} {count}'
        )
    rss = _process_resident_bytes()
    if rss is not None:
        lines.extend(
            [
                "# HELP pytest_trace_exporter_process_resident_bytes Resident memory of the exporter process.",
                "# TYPE pytest_trace_exporter_process_resident_bytes gauge",
                f"pytest_trace_exporter_process_resident_bytes {rss}",
            ]
        )
    lines.extend(_http_metric_lines())
    lines.extend(_render_profile_lines())
    return lines


def _iter_metric_lines() -> Iterator[str]:
    """Yield the Prometheus payload one line at a time (no trailing newline).

    Generating lines lazily lets the publisher (:func:`_write_payload_atomic`)
    stream them straight to disk, so the full multi-MB payload is never
    materialised in the heap as a joined string *and* its encoded bytes — the
    render's transient memory stays roughly flat regardless of how many test
    series the window produces. Each ``extract_*`` group is consumed and freed
    before the next, so peak is one group plus the shaped rows, not all lines at
    once.
    """
    global _traces_processed_total, _previous_new_ids
    started = time.monotonic()
    # The window is enumerated completely (every trace id, not just the newest
    # ``limit``) and assembled mostly from the shaped cache; only traces seen for
    # the first time are fetched this cycle. ``is_new`` marks those, so the
    # high-cardinality per-test series is emitted only for fresh traces (plus a
    # one-render carryover) while the roll-ups still aggregate the whole window —
    # Prometheus' last_over_time retains the rest, keeping the payload small.
    extracted: list[tuple[dict[str, str | int], list[dict[str, str | float]]]] = []
    latest_info: dict[str, str | int] | None = None
    latest_start = -1
    current_new_ids: set[str] = set()
    new_count = 0
    window_started = time.monotonic()
    search_before = _render_phase_seconds("tempo_search")
    try:
        for trace_info, rows, is_new in _iter_window_shaped():
            extracted.append((trace_info, rows))
            trace_id = str(trace_info.get("trace_id", ""))
            if is_new:
                new_count += 1
                if trace_id:
                    current_new_ids.add(trace_id)
            start = int(trace_info.get("latest_start_time", 0) or 0)
            if start > latest_start:
                latest_start = start
                latest_info = trace_info
        # Everything the window loop spent that was not the id search: cache
        # serving plus the concurrent fetch+shape of new/unsettled traces.
        _add_render_phase(
            "trace_fetch_shape",
            time.monotonic()
            - window_started
            - (_render_phase_seconds("tempo_search") - search_before),
        )
        with _render_phase("resource_records"):
            resource_records = fetch_resource_records()
    except Exception as error:
        yield "# HELP pytest_trace_exporter_up Whether the exporter could query Tempo."
        yield "# TYPE pytest_trace_exporter_up gauge"
        yield "pytest_trace_exporter_up 0"
        yield "# HELP pytest_trace_exporter_last_error Last exporter error."
        yield "# TYPE pytest_trace_exporter_last_error gauge"
        yield f"pytest_trace_exporter_last_error{{message={json.dumps(str(error))}}} 1"
        # Emit self-metrics on the error path too, so the exporter's own health
        # panels (render time, RSS) stay populated rather than going "no data".
        yield from _exporter_self_metric_lines(time.monotonic() - started)
        return

    if not extracted:
        # Empty window (no CI activity) is still a healthy exporter — emit the
        # self-metrics so the dashboard shows it idling, not "no data".
        yield "# HELP pytest_trace_exporter_up Whether the exporter could query Tempo."
        yield "# TYPE pytest_trace_exporter_up gauge"
        yield "pytest_trace_exporter_up 1"
        yield from _exporter_self_metric_lines(time.monotonic() - started)
        return

    # Track which traces belong to which run, then build the run roll-ups over
    # each run's COMPLETE (settled) trace set rather than just the in-window
    # traces — otherwise a run's rollup decays to a wrong partial value as its
    # job traces age out of the lookback window one by one.
    now = time.monotonic()
    with _render_phase("run_settle"):
        record_run_membership(extracted, now)
        rollup_extracted = settled_runs_complete_extracted(
            extracted, now, _run_settle_seconds()
        )
        early_extracted, early_runs = completed_job_results_extracted(
            extracted, {str(info.get("run_id", "")) for info, _ in rollup_extracted}
        )
    # Persist per-run rows incrementally for the /run drill-down: the traces
    # fetched this render are merged into their run's store file. Because
    # persist_run_rows UNIONs (it never overwrites the whole run), a long/large
    # run accumulates ALL its shards across renders as they rotate through the
    # lookback window — even though no single render's window ever holds them
    # all. Only fetched traces can bring rows the store lacks: every other trace
    # in the window is served from cache, and was merged when it was fetched.
    new_traces = [
        (info, rows)
        for info, rows in extracted
        if str(info.get("trace_id", "")) in current_new_ids
    ]
    if new_traces:
        with _render_phase("persist_run_store"):
            persist_settled_runs(new_traces)

    # Per-test is emitted only for traces newly seen this render plus the
    # previous render's new ids (the one-render carryover), so the same
    # high-cardinality series is never emitted twice in one payload (duplicate
    # samples are rejected) yet always lands in at least two consecutive
    # payloads. Everything else aggregates the COMPLETE window.
    emit_per_test_ids = current_new_ids | _previous_new_ids
    per_test_extracted = [
        (info, rows)
        for info, rows in extracted
        if str(info.get("trace_id", "")) in emit_per_test_ids
    ]
    _previous_new_ids = current_new_ids

    with _enumeration_lock:
        enumeration_truncated = _last_enumeration_truncated
        enumeration_deferred = _last_enumeration_deferred

    yield "# HELP pytest_trace_exporter_up Whether the exporter could query Tempo."
    yield "# TYPE pytest_trace_exporter_up gauge"
    yield "pytest_trace_exporter_up 1"
    yield "# HELP pytest_trace_exporter_trace_count Number of traces aggregated from the window this render."
    yield "# TYPE pytest_trace_exporter_trace_count gauge"
    yield f"pytest_trace_exporter_trace_count {len(extracted)}"
    yield "# HELP pytest_trace_exporter_jobs_released_early Finished PR jobs whose results this render published ahead of their run."
    yield "# TYPE pytest_trace_exporter_jobs_released_early gauge"
    released_jobs = {
        (str(info.get("run_id", "")), str(info.get("test_job", "")))
        for info, _rows in early_extracted
    }
    yield f"pytest_trace_exporter_jobs_released_early {len(released_jobs)}"
    with _job_refetch_due_lock:
        jobs_held = dict(_last_jobs_held)
    if jobs_held:
        yield "# HELP pytest_trace_exporter_jobs_held PR jobs of a still-gated run that this render did not release early, by the first check that held them."
        yield "# TYPE pytest_trace_exporter_jobs_held gauge"
        for reason in EARLY_RELEASE_HOLD_REASONS:
            yield (
                f"pytest_trace_exporter_jobs_held"
                f"{metric_labels({'reason': reason})} {jobs_held.get(reason, 0)}"
            )
    yield "# HELP pytest_trace_exporter_traces_deferred Window traces not yet fetched this render (picked up on a later render)."
    yield "# TYPE pytest_trace_exporter_traces_deferred gauge"
    yield f"pytest_trace_exporter_traces_deferred {enumeration_deferred}"
    yield "# HELP pytest_trace_exporter_enumeration_truncated 1 if window enumeration hit its slice budget (possibly incomplete)."
    yield "# TYPE pytest_trace_exporter_enumeration_truncated gauge"
    yield (
        "pytest_trace_exporter_enumeration_truncated "
        f"{1 if enumeration_truncated else 0}"
    )
    # Each group is timed as its own phase. The lines are built inside the
    # timer and yielded outside it, so the publisher's disk writes never count
    # against the group that produced them.
    groups: tuple[tuple[str, Callable[[], list[str]]], ...] = (
        (
            "ci_runner_execution",
            lambda: extract_ci_runner_execution_metrics(_extracted=extracted),
        ),
        (
            "per_test_duration",
            lambda: extract_per_test_duration_metrics(_extracted=per_test_extracted),
        ),
        (
            "main_per_test_duration",
            lambda: extract_main_per_test_duration_metrics(
                _extracted=per_test_extracted
            ),
        ),
        (
            "run_rollup",
            lambda: extract_run_rollup_metrics(
                _extracted=rollup_extracted + early_extracted,
                _job_only_runs=early_runs,
            ),
        ),
        # A run's commit never changes, so unlike the counts it is not held for
        # the gate: an in-flight run shows its branch and commit (the window's
        # traces), and a settled one keeps it once its traces age out.
        (
            "run_info",
            lambda: extract_run_info_metrics(_extracted=rollup_extracted + extracted),
        ),
        (
            "model_added",
            lambda: extract_model_added_metrics(_extracted=rollup_extracted),
        ),
        (
            "dependency_change",
            lambda: extract_dependency_change_metrics(_extracted=rollup_extracted),
        ),
        ("pr_info", lambda: extract_pr_info_metrics([], _extracted=extracted)),
        ("run_active", lambda: extract_run_active_metrics(_extracted=extracted)),
        (
            "runner_hardware",
            lambda: extract_runner_hardware_metrics(_extracted=extracted),
        ),
        ("run_runner", lambda: extract_run_runner_metrics(_extracted=extracted)),
        (
            "pr_last_failure",
            lambda: extract_pr_last_failure_metrics([], _extracted=extracted),
        ),
        ("average", lambda: extract_average_metrics([], _extracted=extracted)),
        (
            "average_resource",
            lambda: extract_average_resource_metrics(resource_records),
        ),
    )
    for phase, build in groups:
        with _render_phase(f"extract_{phase}"):
            group_lines = build()
        yield from group_lines
        del group_lines

    _traces_processed_total += new_count
    yield from _exporter_self_metric_lines(time.monotonic() - started)

    if latest_info is not None:
        yield from latest_trace_info_lines(latest_info)


def _render_metrics_uncached() -> str:
    """Full payload as one string. Production publishing streams to disk via
    :func:`_write_payload_atomic`; this whole-body form is for callers/tests."""
    return "\n".join(_iter_metric_lines()) + "\n"


def _payload_path() -> Path:
    return Path(os.getenv("PYTEST_TRACE_EXPORTER_PAYLOAD_FILE", DEFAULT_PAYLOAD_FILE))


def _write_payload_atomic(path: Path) -> None:
    """Render and publish the payload to ``path`` atomically, streaming.

    Folds rendering and publishing: lines from :func:`_iter_metric_lines` are
    written to a sibling temp file as they are produced — so the full payload
    never exists in the heap as a joined string plus its encoded bytes — then
    fsync + ``os.replace`` publish it atomically. The temp file shares the
    directory so the replace is a same-filesystem rename; a crash mid-write
    leaves the previous complete payload intact (a reader sees old-or-new, never
    torn), and the trailing directory fsync makes the rename durable.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=path.name + ".", suffix=".tmp"
    )
    tmp = Path(tmp_name)
    try:
        payload_lines = 0
        payload_chars = 0
        write_seconds = 0.0
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for line in _iter_metric_lines():
                write_started = time.monotonic()
                handle.write(line)
                handle.write("\n")
                write_seconds += time.monotonic() - write_started
                payload_lines += 1
                payload_chars += len(line) + 1
            write_started = time.monotonic()
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        write_seconds += time.monotonic() - write_started
        _add_render_phase("payload_write", write_seconds)
        _set_render_count("payload_lines", payload_lines)
        _set_render_count("payload_bytes", payload_chars)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    # Persist the rename itself, not just the file contents. Best-effort: some
    # filesystems/platforms don't support directory fsync.
    try:
        dir_fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def _cache_ttl_seconds() -> float:
    raw = os.getenv("PYTEST_TRACE_EXPORTER_CACHE_SECONDS")
    if raw is None or raw == "":
        return DEFAULT_CACHE_SECONDS
    try:
        return max(0.0, float(raw))
    except ValueError:
        return DEFAULT_CACHE_SECONDS


def _refresh_cooldown_seconds() -> float:
    raw = os.getenv("PYTEST_TRACE_EXPORTER_REFRESH_COOLDOWN_SECONDS")
    if raw is None or raw == "":
        return DEFAULT_REFRESH_COOLDOWN_SECONDS
    try:
        return max(0.0, float(raw))
    except ValueError:
        return DEFAULT_REFRESH_COOLDOWN_SECONDS


def _refresh_slow_seconds() -> float:
    raw = os.getenv("PYTEST_TRACE_EXPORTER_REFRESH_SLOW_SECONDS")
    if raw is None or raw == "":
        return DEFAULT_REFRESH_SLOW_SECONDS
    try:
        return max(1.0, float(raw))
    except ValueError:
        return DEFAULT_REFRESH_SLOW_SECONDS


_WARMING_PAYLOAD = (
    "# HELP pytest_trace_exporter_up Whether the exporter could query Tempo.\n"
    "# TYPE pytest_trace_exporter_up gauge\n"
    "pytest_trace_exporter_up 1\n"
)


def render_metrics() -> str:
    """Return the most recently rendered payload instantly (never renders inline).

    Rendering runs in a background thread (:func:`_refresh_loop`) because a single
    render does a multi-second Tempo search + fetch/shape of the whole window —
    doing that inside the scrape handler made scrapes exceed Prometheus's
    scrape_timeout (target went down with "context deadline exceeded", so nothing
    landed). The payload is published to disk (:func:`_refresh_cache_once`) and
    served from there, so it never sits in the Python heap between scrapes and
    survives a restart. Until the first render lands the endpoint reports
    ``up 1`` so the target stays healthy while warming.
    """
    try:
        return _payload_path().read_text(encoding="utf-8")
    except FileNotFoundError:
        return _WARMING_PAYLOAD


# The only payload families the badge/summary endpoints read.
_BADGE_METRIC_PREFIXES = tuple(
    f"{name}{sep}"
    for name in (
        "pytest_run_start_time_seconds",
        "pytest_run_end_time_seconds",
        "pytest_run_total_tests",
        "pytest_run_failed_tests",
        "pytest_run_duration_seconds",
        "pytest_run_job_count",
        "pytest_pr_state",
    )
    for sep in ("{", " ")
)
_badge_payload_lock = threading.Lock()
_badge_payload_cache: tuple[tuple[int, int, int], str] | None = None


def _badge_payload_text() -> str:
    """The badge families of the published payload, parsed once per publish.

    Every /badge/pr and /summary/pr request used to read the whole payload
    (~35 MB) into one string and splitlines() it, once per lookup: hundreds of
    MB of transient objects per request, with requests on their own threads.
    A burst of badge views on a PR page stacked those on a heap already near
    its limit and got the pod OOMKilled (2026-09-28). This streams the file once
    per publish, keeps only the lines the badges parse, and serves every
    request from that small text; the lock makes a burst share one build.
    """
    global _badge_payload_cache
    path = _payload_path()
    try:
        stat = path.stat()
    except FileNotFoundError:
        return _WARMING_PAYLOAD
    key = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
    cached = _badge_payload_cache
    if cached is not None and cached[0] == key:
        return cached[1]
    with _badge_payload_lock:
        cached = _badge_payload_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        try:
            with open(path, encoding="utf-8") as handle:
                # Pin the inode we opened: a publish mid-read replaces the path,
                # not this file, so the text and the key stay consistent.
                stat = os.fstat(handle.fileno())
                text = "".join(
                    line for line in handle if line.startswith(_BADGE_METRIC_PREFIXES)
                )
        except FileNotFoundError:
            return _WARMING_PAYLOAD
        _badge_payload_cache = ((stat.st_ino, stat.st_mtime_ns, stat.st_size), text)
        return text


def _parse_metric_labels(raw: str) -> dict[str, str]:
    labels: dict[str, str] = {}
    index = 0
    while index < len(raw):
        match = re.match(r'\s*([a-zA-Z_:][a-zA-Z0-9_:]*)="', raw[index:])
        if match is None:
            break
        key = match.group(1)
        index += match.end()
        value_chars = []
        while index < len(raw):
            char = raw[index]
            if char == "\\" and index + 1 < len(raw):
                escaped = raw[index + 1]
                value_chars.append("\n" if escaped == "n" else escaped)
                index += 2
                continue
            if char == '"':
                index += 1
                break
            value_chars.append(char)
            index += 1
        labels[key] = "".join(value_chars)
        if index < len(raw) and raw[index] == ",":
            index += 1
    return labels


def _iter_metric_samples(
    metric_name: str, source: str | None = None
) -> Iterator[tuple[dict[str, str], float]]:
    """Yield (labels, value) for every sample of ``metric_name``.

    Reads the published payload's badge families (:func:`_badge_payload_text`)
    by default, or a caller-
    supplied Prometheus-text blob — used by the badge fallback to parse freshly
    rendered roll-up lines for a single PR without touching the global payload.
    """
    text = source if source is not None else _badge_payload_text()
    pattern = re.compile(
        rf"^{re.escape(metric_name)}(?:{{([^}}]*)}})?\s+([-+0-9.eE]+)(?:\s|$)"
    )
    for line in text.splitlines():
        match = pattern.match(line)
        if match is None:
            continue
        labels = _parse_metric_labels(match.group(1) or "")
        try:
            value = float(match.group(2))
        except ValueError:
            continue
        yield labels, value


def _latest_pr_run_summary_from_metrics(
    pr: str, text: str, event: str = DEFAULT_BADGE_EVENT
) -> dict[str, str | float | int | None] | None:
    runs: dict[tuple[str, str, str, str], dict[str, str | float | int | None]] = {}
    metric_to_field = {
        "pytest_run_start_time_seconds": "started_at_seconds",
        "pytest_run_end_time_seconds": "ended_at_seconds",
        "pytest_run_total_tests": "total_tests",
        "pytest_run_failed_tests": "failed_tests",
        "pytest_run_duration_seconds": "duration_seconds",
        "pytest_run_job_count": "job_count",
    }
    pattern = re.compile(
        r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:{([^}]*)})?\s+([-+0-9.eE]+)(?:\s|$)"
    )
    for line in text.splitlines():
        match = pattern.match(line)
        if match is None:
            continue
        field_name = metric_to_field.get(match.group(1))
        if field_name is None:
            continue
        labels = _parse_metric_labels(match.group(2) or "")
        if labels.get("pr") != pr:
            continue
        if not _badge_event_matches(event, labels.get("ci_event", "none")):
            continue
        try:
            value = float(match.group(3))
        except ValueError:
            continue
        key = (
            labels.get("service_name", ""),
            labels.get("provider", ""),
            labels.get("pr", ""),
            labels.get("run_id", ""),
        )
        summary = runs.setdefault(
            key,
            {
                "duration_seconds": None,
                "ended_at_seconds": None,
                "failed_tests": None,
                "job_count": None,
                "pr": pr,
                "provider": labels.get("provider", ""),
                "run_id": labels.get("run_id", ""),
                "service_name": labels.get("service_name", ""),
                "started_at_seconds": None,
                "total_tests": None,
            },
        )
        summary[field_name] = value

    if not runs:
        return None
    return max(
        runs.values(), key=lambda item: float(item.get("started_at_seconds") or 0)
    )


def _latest_pr_run_summary(
    pr: str, source: str | None = None, event: str = DEFAULT_BADGE_EVENT
) -> dict[str, str | float | int | None] | None:
    return _latest_pr_run_summary_from_metrics(
        pr, source if source is not None else _badge_payload_text(), event
    )


def _format_badge_count(value: object) -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    return f"{int(value):,}"


def _badge_failure_color(failed: int, total: int) -> str:
    if failed <= 0:
        return "green"
    if total <= 0:
        return "red"
    failure_rate = 100 * failed / total
    if failure_rate < 1:
        return "94B45F"
    if failure_rate < 10:
        return "orange"
    return "red"


def _badge_fill(color: str) -> str:
    """SVG ``fill`` for a palette token. The palette mixes bare CSS color names
    (``green``) with 3/6-digit hex (``94B45F``); only the latter takes a leading
    ``#``, so normalize here rather than forcing ``#`` on every branch (which
    turns ``green`` into the invalid ``#green``)."""
    if re.fullmatch(r"[0-9a-fA-F]{3}|[0-9a-fA-F]{6}", color):
        return f"#{color}"
    return color


def normalize_badge_event(raw: str) -> str | None:
    """Map a ``?event=`` value onto a stream name, or ``None`` if unrecognized.

    An *absent* value selects PR CI rather than "whichever stream ran last".
    That is what the by-PR dashboard shows, so a legacy ``/badge/pr?pr=N`` URL
    still sitting in an old PR body agrees with the dashboard it links to
    instead of flipping to a run-slow run the dashboard would then explain with
    a different set of numbers.
    """
    value = raw.strip().lower()
    if not value:
        return DEFAULT_BADGE_EVENT
    return BADGE_EVENT_ALIASES.get(value)


def _badge_event_matches(event: str, ci_event: str) -> bool:
    """Does a run's ``ci_event`` label belong to ``event``'s stream?"""
    if ci_event.startswith(RERUN_CI_EVENT_PREFIX):
        return False
    if event == BADGE_EVENT_RUN_SLOW:
        return ci_event == RUN_SLOW_CI_EVENT
    return ci_event != RUN_SLOW_CI_EVENT


def _pr_state_for_badge(pr: str) -> str | None:
    """State for ``pr`` from the published payload's ``pytest_pr_state`` gauge
    (1=open, 2=merged, 0=closed-not-merged), or ``None`` when the PR is not in
    the current render window (its state series isn't emitted) so callers can
    leave a passing badge green rather than guess a state."""
    for labels, value in _iter_metric_samples("pytest_pr_state"):
        if labels.get("pr") == pr:
            if value >= 1.5:
                return "merged"
            if value >= 0.5:
                return "open"
            return "closed"
    return None


# ---------------------------------------------------------------------------
# On-demand per-PR lookup (badge / summary fallback)
#
# A PR's last CI run is frequently older than the live render's lookback window,
# so the payload the badge normally reads holds nothing for it — and the badge
# would read "no data" even for a perfectly valid PR. When the payload misses, we
# first query the cheap Prometheus run rollups. If that is unavailable, we search
# Tempo directly, scoped to just that one PR over a wider window, re-aggregate its
# runs with the same roll-up code the render uses, and pick the latest run. The
# result (including a negative "no data") is memoized per PR so a hammered badge
# does not pound the backends.
# ---------------------------------------------------------------------------


def _badge_lookback_seconds() -> int:
    return parse_lookback_seconds(
        os.getenv("PYTEST_TRACE_EXPORTER_BADGE_LOOKBACK", DEFAULT_BADGE_LOOKBACK),
        DEFAULT_BADGE_LOOKBACK,
    )


def _badge_cache_seconds() -> float:
    raw = os.getenv("PYTEST_TRACE_EXPORTER_BADGE_CACHE_SECONDS", "")
    try:
        return max(0.0, float(raw)) if raw else DEFAULT_BADGE_CACHE_SECONDS
    except ValueError:
        return DEFAULT_BADGE_CACHE_SECONDS


def prometheus_base_url() -> str:
    return os.getenv(
        "PYTEST_TRACE_EXPORTER_PROMETHEUS_URL", DEFAULT_PROMETHEUS_URL
    ).rstrip("/")


def _badge_prometheus_lookback() -> str:
    return os.getenv(
        "PYTEST_TRACE_EXPORTER_BADGE_PROMETHEUS_LOOKBACK",
        DEFAULT_BADGE_PROMETHEUS_LOOKBACK,
    )


# Work on a batch buckets: (trace_id, nodeid) -> message key. A run's failure
# messages never change, so this is a plain bounded cache.
_packet_keys: "OrderedDict[tuple[str, str], str]" = OrderedDict()
_packet_keys_lock = threading.Lock()
PACKET_KEY_TRACES = 20


# New issue drafts by id -> the tests they reserve (see claims.py): one, or a
# packet's. Bounded like new_issue's own draft table, whose ids these are.
_draft_nodeids: "OrderedDict[str, tuple[str, ...]]" = OrderedDict()
_draft_nodeids_lock = threading.Lock()


def _remember_draft(draft_id: str, nodeids: str | list[str]) -> None:
    with _draft_nodeids_lock:
        _draft_nodeids[draft_id] = (
            (nodeids,) if isinstance(nodeids, str) else tuple(nodeids)
        )
        while len(_draft_nodeids) > 256:
            _draft_nodeids.popitem(last=False)


def _draft_tests(draft_id: str) -> tuple[str, ...]:
    with _draft_nodeids_lock:
        return _draft_nodeids.get(draft_id, ())


def _with_my_work(result: dict, nodeid: str, login: str) -> dict:
    """A draft for a test ``login`` already works on says how (Working on the
    failure shows it, with Stop working)."""
    worker = claims.store().working(nodeid)
    if result.get("status") == "ok" and worker and worker["login"] == login:
        result["working"] = worker
    return result


_claim_refresher_lock = threading.Lock()
_claim_refresher_started = False
CLAIM_REFRESH_SECONDS = 60.0


def _read_claim_issue(number: int) -> object:
    api_base = os.getenv("PYTEST_GITHUB_API_URL", DEFAULT_GITHUB_API_URL).rstrip("/")
    return _github_api_get(
        f"{api_base}/repos/{related_issues.REPOSITORY}/issues/{number}"
    )


def _ensure_claim_refresher() -> None:
    """Keep published claims in step with their GitHub issues (closed, reopened).

    Started by the first Project health request; one read per issue per
    claims.CHECK_SECONDS, with the dashboard's read-only GitHub token.
    """
    global _claim_refresher_started
    with _claim_refresher_lock:
        if _claim_refresher_started:
            return
        _claim_refresher_started = True

    def loop() -> None:
        while True:
            try:
                claims.store().refresh(_read_claim_issue)
            except Exception as exc:  # never let the loop die
                print(
                    f"[pytest-trace-exporter] claim refresh failed: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
            time.sleep(CLAIM_REFRESH_SECONDS)

    threading.Thread(target=loop, name="claim-refresh", daemon=True).start()


_fix_index_lock = threading.Lock()
_fix_index_started = False


def _ensure_fix_index() -> None:
    """Keep Project health's probable-fix index fresh (probable_fix.refresh_index).

    Started by the first Project health request; ~17 GraphQL points per
    rebuild with the read-only token. Rows show no fixes until the first build.
    """
    global _fix_index_started
    with _fix_index_lock:
        if _fix_index_started:
            return
        _fix_index_started = True

    def loop() -> None:
        while True:
            try:
                probable_fix.refresh_index(_github_graphql)
            except Exception as exc:  # the previous index stays
                print(
                    f"[pytest-trace-exporter] probable-fix index failed: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
            time.sleep(probable_fix.INDEX_REFRESH_SECONDS)

    threading.Thread(target=loop, name="fix-index", daemon=True).start()


def _slow_wdyt_prompt(
    target: tuple, emit: Callable[[dict], None]
) -> tuple[str, list[dict]]:
    """WDYT?'s prompt for a slow test: its source and timings."""
    nodeid, job, runner, durations, first_day = target
    emit({"event": "step", "text": "Reading the test's source"})
    source = new_issue.failing_test_source(nodeid, [], "", _github_api_get)
    emit(
        {
            "event": "step",
            "text": "Found the test function" if source else "Test source not found",
        }
    )
    fix = _probable_fix_for(nodeid, emit)
    prompt = wdyt.build_slow_prompt(
        nodeid, job, runner, durations, first_day, source, fix
    )
    return prompt, _fix_threads(fix)


def _fix_threads(fix: dict | None) -> list[dict]:
    """The fix PR as a thread the WDYT? popup may link (#N is linked only for
    threads the model saw)."""
    if not fix:
        return []
    return [{"number": fix["number"], "url": fix["url"], "title": fix["title"]}]


_FIX_VERDICT_TEXT = {
    "open": "open",
    "merged_after": "merged, no failure since",
    "merged_before": "merged, still failing",
}


def _probable_fix_for(
    nodeid: str, emit: Callable[[dict], None] | None = None
) -> dict | None:
    """The probable fix the column shows, for the model calls; None when the
    index or the last failure is unavailable (the call goes on without it)."""
    _ensure_fix_index()
    fix = None
    if probable_fix.index_built_at():
        try:
            last = project_health.last_failure(_prometheus_vector, nodeid)
            fix = probable_fix.for_test(nodeid, last)
        except Exception:
            fix = None
    if emit is not None and fix:
        verdict = _FIX_VERDICT_TEXT[fix["verdict"]]
        emit({"event": "step", "text": f"Probable fix: #{fix['number']} ({verdict})"})
    return fix


def claim_line(login: str) -> str:
    """Appended to a published issue: GitHub shows the dashboard App as author."""
    return f"Picked up by @{login} from the transformers-ci dashboard."


def reopen_line(login: str) -> str:
    return f"Reopened by @{login} from the transformers-ci dashboard."


# Project health reads a few wide Prometheus queries per window (30 days of
# failures is ~4 MB); every viewer shares one answer per (endpoint, days).
_PROJECT_HEALTH_CACHE_TTL_SECONDS = 60.0
_PROJECT_HEALTH_UNINDEXED_TTL_SECONDS = 5.0
# Branch Runs refreshes every 10 s in every open tab; one answer serves them all.
_BRANCH_RUNS_CACHE_TTL_SECONDS = 10.0
_branch_runs_cache: dict[tuple[int, int, bool], tuple[float, bytes]] = {}
_branch_runs_cache_lock = threading.Lock()
# common.js (theme, spinner, lane icons) is shared by the exporter's pages; each
# loads it under its own prefix, which the ingress already routes here.
COMMON_JS_PATHS = frozenset(
    f"/{page}/common.js"
    for page in ("pr-ci-view", "pr-table", "project-health", "branch-runs")
)
# Events carry GitHub counts; a day's count barely moves in ten minutes and the
# token's hourly budget is shared (one GraphQL call costs a point or two).
_PROJECT_HEALTH_EVENTS_CACHE_TTL_SECONDS = 600.0
_project_health_cache: dict[tuple[str, int], tuple[float, bytes]] = {}
_project_health_cache_lock = threading.Lock()


def _prometheus_vector(query: str) -> list[dict]:
    """Run an instant query; raise when Prometheus is unset or answers badly."""
    base_url = prometheus_base_url()
    if not base_url:
        raise RuntimeError("Prometheus URL is not configured")
    payload = _http_get_json(
        f"{base_url}/api/v1/query?{urlencode({'query': query})}",
        timeout=60,
        upstream="prometheus",
    )
    if not isinstance(payload, dict) or payload.get("status") != "success":
        raise RuntimeError("Prometheus query failed")
    result = (payload.get("data") or {}).get("result")
    if not isinstance(result, list):
        raise RuntimeError("Prometheus returned no vector")
    return result


def _prometheus_matrix(query: str, start: float, end: float, step: float) -> list[dict]:
    """Run a range query; raise when Prometheus is unset or answers badly."""
    base_url = prometheus_base_url()
    if not base_url:
        raise RuntimeError("Prometheus URL is not configured")
    params = {"query": query, "start": start, "end": end, "step": step}
    payload = _http_get_json(
        f"{base_url}/api/v1/query_range?{urlencode(params)}",
        timeout=60,
        upstream="prometheus",
    )
    if not isinstance(payload, dict) or payload.get("status") != "success":
        raise RuntimeError("Prometheus range query failed")
    result = (payload.get("data") or {}).get("result")
    if not isinstance(result, list):
        raise RuntimeError("Prometheus returned no matrix")
    return result


_pr_summary_cache_lock = threading.Lock()
# (pr, event) -> (expiry_monotonic, summary-or-None). None (a genuinely-unknown
# PR, or a PR nobody has run run-slow on) is cached too, so a miss doesn't
# re-search Tempo on every single badge hit. The event is part of the key: the
# two streams have independent answers, and "no run-slow run" is the common case
# we most want to serve from cache.
_pr_summary_cache: dict[
    tuple[str, str], tuple[float, dict[str, str | float | int | None] | None]
] = {}
_public_response_cache_lock = threading.Lock()
_public_response_cache: "OrderedDict[str, tuple[float, bytes]]" = OrderedDict()
_PUBLIC_RESPONSE_CACHE_MAX = 512


def _public_response_cache_get(key: str) -> bytes | None:
    now = time.monotonic()
    with _public_response_cache_lock:
        hit = _public_response_cache.get(key)
        if hit is None:
            return None
        expires, payload = hit
        if expires <= now:
            _public_response_cache.pop(key, None)
            return None
        _public_response_cache.move_to_end(key)
        return payload


def _queue_history(pr: str, nodeids: list[str]) -> tuple[bytes, str]:
    """Merge-queue history of ``nodeids`` (sorted, valid), cached per PR + tests."""
    key = hashlib.sha256("\n".join([pr, *nodeids]).encode()).hexdigest()
    base_url = tempo_base_url()

    def search(traceql: str, start: int, end: int) -> object:
        query = urlencode(
            {
                "q": traceql,
                "start": start,
                "end": end,
                "limit": merge_queue.SEARCH_LIMIT,
                "spss": merge_queue.SPANS_PER_TRACE,
            }
        )
        return _http_get_json(f"{base_url}/api/search?{query}")

    def build() -> tuple[bytes, bool]:
        rows, incomplete = merge_queue.fetch_rows(
            nodeids,
            search,
            service_name=os.getenv(
                "PYTEST_TRACE_EXPORTER_SERVICE_NAME", DEFAULT_SERVICE_NAME
            ),
            repository="huggingface/transformers",
        )
        payload = json.dumps(
            {
                "pr": pr,
                "window": merge_queue.WINDOW,
                "lookback_days": merge_queue.LOOKBACK_DAYS,
                "incomplete": incomplete,
                "tests": merge_queue.history(rows, nodeids, pr),
            }
        ).encode()
        return payload, incomplete

    (payload, _incomplete), state, _age = _swr_fetch(
        f"queue-history:{key}",
        build,
        fresh_seconds=_QUEUE_HISTORY_CACHE_TTL_SECONDS,
        stale_seconds=_QUEUE_HISTORY_STALE_SECONDS,
        keep=lambda value: not value[1],  # incomplete: the next view rebuilds
    )
    return payload, state


def _prefetch_queue_history(pr: str, cpu_rows: list[dict]) -> None:
    """Start the queue history the PR CI view asks for next, as the page does:
    the CPU lane's failing tests, sorted, first 60 (HISTORY_MAX_TESTS). The page
    only asks once it has the full view, ~5s of GitHub reads later, and the
    Tempo searches take ~5s, so they start as soon as the CPU test rows are in."""
    nodeids = sorted(
        {failure["nodeid"] for failure in pr_ci_view.failures(cpu_rows, None)}
    )[: merge_queue.MAX_NODEIDS]
    if not nodeids or not all(merge_queue.valid_nodeid(n) for n in nodeids):
        return

    def run() -> None:
        try:
            _queue_history(pr, nodeids)
        except Exception as error:
            print(
                f"[trace-exporter] queue history prefetch for {pr} failed: {error!r}",
                file=sys.stderr,
                flush=True,
            )

    threading.Thread(target=run, daemon=True, name="queue-history-prefetch").start()


# Merge-queue history costs a few Tempo searches per PR view and moves slowly
# (a queue run every ~40 min), so it is cached far longer than other responses.
_QUEUE_HISTORY_CACHE_TTL_SECONDS = 600.0
# /failure/history: the per-search timeout, and the last complete answer per
# query, so a partial rebuild never replaces it.
_TEST_HISTORY_SEARCH_TIMEOUT_SECONDS = 45.0
_TEST_HISTORY_COMPLETE_MAX = 500
_test_history_complete: OrderedDict[str, bytes] = OrderedDict()
_test_history_complete_lock = threading.Lock()
# Past that, an old answer is still shown at once while a fresh one is built.
_QUEUE_HISTORY_STALE_SECONDS = 6 * 3600.0


def _public_response_cache_put(key: str, payload: bytes) -> None:
    ttl = _public_response_cache_seconds()
    if ttl <= 0:
        return
    with _public_response_cache_lock:
        _public_response_cache[key] = (time.monotonic() + ttl, payload)
        _public_response_cache.move_to_end(key)
        while len(_public_response_cache) > _PUBLIC_RESPONSE_CACHE_MAX:
            _public_response_cache.popitem(last=False)


# Stale-while-revalidate for the PR CI view. A miss costs 5-6s of GitHub and
# Tempo reads (2026-10-22: 266 misses/day at 6.4s), and the panel polls every
# 30s, so a 30s TTL missed on nearly every poll. A cached value is now served at
# once however old (up to stale_seconds), and an old one is rebuilt in the
# background. One build per key at a time: concurrent requests share it.
_SWR_CACHE_MAX = 256
_swr_cache: "OrderedDict[str, tuple[float, object]]" = OrderedDict()
_swr_inflight: dict[str, threading.Event] = {}
_swr_lock = threading.Lock()


def _swr_store(key: str, value: object, built_at: float | None = None) -> None:
    with _swr_lock:
        _swr_cache[key] = (time.monotonic() if built_at is None else built_at, value)
        _swr_cache.move_to_end(key)
        while len(_swr_cache) > _SWR_CACHE_MAX:
            _swr_cache.popitem(last=False)


def _swr_build(key: str, build, event: threading.Event, keep=None) -> object:
    try:
        value = build()
        # A value that should not be kept (built while a source was failing)
        # is stored as already stale: served once more, rebuilt behind it.
        _swr_store(key, value, None if keep is None or keep(value) else float("-inf"))
        return value
    finally:
        with _swr_lock:
            if _swr_inflight.get(key) is event:
                del _swr_inflight[key]
        event.set()


def _swr_rebuild(key: str, build, event: threading.Event, keep=None) -> None:
    try:
        _swr_build(key, build, event, keep)
    except Exception as error:  # the stale value keeps being served
        print(
            f"[trace-exporter] background refresh of {key} failed: {error!r}",
            file=sys.stderr,
            flush=True,
        )


def _swr_fetch(
    key: str,
    build,
    *,
    fresh_seconds: float,
    stale_seconds: float,
    wait_seconds: float = 60.0,
    keep=None,
) -> tuple[object, str, float]:
    """``(value, state, age_seconds)``; state is ``hit``, ``stale`` or ``miss``.

    A miss builds in the caller (or waits for the build already running); a
    stale hit returns at once and starts a background rebuild. ``keep(value)``
    false marks a value for rebuilding on its next request."""
    for _attempt in range(2):
        now = time.monotonic()
        with _swr_lock:
            hit = _swr_cache.get(key)
            age = now - hit[0] if hit is not None else 0.0
            if hit is not None and hit[0] == float("-inf"):
                age = fresh_seconds  # marked for rebuilding: stale, not gone
            if hit is not None and age < stale_seconds:
                _swr_cache.move_to_end(key)
                if age < fresh_seconds:
                    return hit[1], "hit", age
                if key in _swr_inflight:
                    return hit[1], "stale", age
                event = threading.Event()
                _swr_inflight[key] = event
                threading.Thread(
                    target=_swr_rebuild,
                    args=(key, build, event, keep),
                    daemon=True,
                    name="swr-refresh",
                ).start()
                return hit[1], "stale", age
            running = _swr_inflight.get(key)
            if running is None:
                event = threading.Event()
                _swr_inflight[key] = event
        if running is None:
            return _swr_build(key, build, event, keep), "miss", 0.0
        running.wait(wait_seconds)  # then read what that build stored
    event = threading.Event()
    with _swr_lock:
        _swr_inflight.setdefault(key, event)
    return _swr_build(key, build, event, keep), "miss", 0.0


# A finished attempt's job list never changes, so it is kept far longer than the
# 30s GitHub cache. Keyed by attempt: a rerun is a new job list for the same run
# id, and the jobs endpoint answers with the latest attempt's.
_COMPLETED_JOBS_TTL_SECONDS = 6 * 3600.0
_COMPLETED_JOBS_CACHE_MAX = 128
_completed_jobs_cache: "OrderedDict[str, tuple[float, list[dict]]]" = OrderedDict()
_completed_jobs_lock = threading.Lock()
# Pages of jobs each PR CI view lane's last run had ("cpu" ~4, run-slow fewer).
_job_pages_seen: dict[str, int] = {}


def _fetch_pages(page, numbers: range) -> list:
    if not numbers:
        return []
    if len(numbers) == 1:
        return [page(numbers[0])]
    with ThreadPoolExecutor(
        max_workers=min(PR_CI_JOB_PAGE_WORKERS, len(numbers))
    ) as pool:
        return list(pool.map(page, numbers))


# GitHub's jobs endpoint costs ~0.4s + 40ms per job returned (2026-10-22:
# per_page=100 took 4.4s, per_page=30 1.6s), so small pages fetched together
# beat big pages fetched in turn: a 100-job run reads in ~3.2s instead of ~4.9s.
PR_CI_JOBS_PER_PAGE = 30
PR_CI_MAX_JOBS = 500
PR_CI_JOB_PAGE_WORKERS = 8
# A cold run can still take GitHub several seconds; at the default 5s, 46 reads
# a day timed out and the panel said "GitHub job details are temporarily
# unavailable" (2026-10-22).
PR_CI_JOBS_TIMEOUT_SECONDS = 15.0


def _pr_ci_run_jobs(
    run_id: str, completed: bool, lane: str = ""
) -> tuple[list[dict], list[str]]:
    """The GitHub jobs of one run (first 500), and notes on what is missing.

    Page 1 says how many jobs there are; the other pages are fetched together.
    The pages ``lane``'s last run needed are fetched with page 1: waiting for
    its count cost a whole GitHub round trip (~2s) on every cold view."""
    github_id = run_id.split(":", 1)[0]
    now = time.monotonic()
    capped = f"Showing the first {PR_CI_MAX_JOBS} GitHub jobs."
    if completed:
        with _completed_jobs_lock:
            hit = _completed_jobs_cache.get(run_id)
            if hit is not None and now - hit[0] < _COMPLETED_JOBS_TTL_SECONDS:
                _completed_jobs_cache.move_to_end(run_id)
                return list(hit[1]), [capped] if len(hit[1]) >= PR_CI_MAX_JOBS else []

    def page(number: int) -> tuple[list[dict], object] | str:
        try:
            payload = _rerun_github_api(
                f"actions/runs/{github_id}/jobs"
                f"?per_page={PR_CI_JOBS_PER_PAGE}&page={number}",
                timeout=PR_CI_JOBS_TIMEOUT_SECONDS,
            )
        except Exception:
            return "GitHub job details are temporarily unavailable."
        batch = payload.get("jobs") if isinstance(payload, dict) else None
        if not isinstance(batch, list):
            return "GitHub job details are unavailable."
        return [item for item in batch if isinstance(item, dict)], payload.get(
            "total_count"
        )

    last_page = -(-PR_CI_MAX_JOBS // PR_CI_JOBS_PER_PAGE)
    guess = min(last_page, _job_pages_seen.get(lane, 1)) if lane else 1
    early = _fetch_pages(page, range(1, guess + 1))
    first = early[0]
    if isinstance(first, str):
        return [], [first]
    jobs, total = first
    counted = isinstance(total, int) and not isinstance(total, bool)
    if lane and counted:
        _job_pages_seen[lane] = max(1, min(last_page, -(-total // PR_CI_JOBS_PER_PAGE)))
    notes: list[str] = []
    if len(jobs) >= PR_CI_JOBS_PER_PAGE:
        if counted:
            needed = min(last_page, -(-total // PR_CI_JOBS_PER_PAGE))
            results = early[1:needed] + _fetch_pages(page, range(guess + 1, needed + 1))
        else:  # no count: one page at a time, as far as the pages go

            def last(result) -> bool:
                return isinstance(result, str) or len(result[0]) < PR_CI_JOBS_PER_PAGE

            results = []
            for result in early[1:]:
                results.append(result)
                if last(result):
                    break
            else:
                for number in range(guess + 1, last_page + 1):
                    results.append(page(number))
                    if last(results[-1]):
                        break
        for result in results:
            if isinstance(result, str):
                notes.append(result)
                break
            jobs.extend(result[0])
    jobs = jobs[:PR_CI_MAX_JOBS]
    if len(jobs) >= PR_CI_MAX_JOBS:
        notes.append(capped)
    if completed and not [note for note in notes if note != capped]:
        with _completed_jobs_lock:
            _completed_jobs_cache[run_id] = (now, jobs)
            _completed_jobs_cache.move_to_end(run_id)
            while len(_completed_jobs_cache) > _COMPLETED_JOBS_CACHE_MAX:
                _completed_jobs_cache.popitem(last=False)
    return list(jobs), notes


PR_CI_VIEW_FRESH_SECONDS = 30.0
PR_CI_VIEW_STALE_SECONDS = 900.0
# A cold /mic/data build reads a month of Prometheus series plus every MIC run's
# records (12.5s for 30 days on 2026-10-22), while its inputs change only when a
# MIC job finishes: serve the last build and rebuild behind it.
MIC_DATA_FRESH_SECONDS = 300.0
MIC_DATA_STALE_SECONDS = 3600.0


def _prometheus_badge_lookup(
    pr: str, event: str = DEFAULT_BADGE_EVENT
) -> tuple[bool, dict[str, str | float | int | None] | None]:
    """Read a PR's latest run from Prometheus rollups.

    This is much cheaper than the Tempo fallback: the badge fields are already
    persisted as low-cardinality series, while Tempo has to scan blocks and
    fetch full traces. Returns ``(answered, summary)``: ``answered`` is False
    only when Prometheus could not be asked, the one case Tempo is for. Prefer job-level totals for the selected run because the
    PR dashboard uses those and they can be more complete than the run-level
    aggregate while a run is settling.
    """
    base_url = prometheus_base_url()
    if not base_url:
        return False, None
    metric_pattern = (
        "pytest_run_start_time_seconds|"
        "pytest_run_end_time_seconds|"
        "pytest_run_total_tests|"
        "pytest_run_failed_tests|"
        "pytest_run_duration_seconds|"
        "pytest_run_job_count|"
        "pytest_run_job_member_info|"
        "pytest_run_job_total_tests|"
        "pytest_run_job_failed_tests"
    )
    # `ci_event!~"pr-comment|rerun-failed-.*"` also matches series carrying no
    # ci_event label at all, which is what we want: runs from before the
    # attribute existed are PR CI. Targeted reruns belong to neither stream.
    ci_event_matcher = (
        f'ci_event="{RUN_SLOW_CI_EVENT}"'
        if event == BADGE_EVENT_RUN_SLOW
        else f'ci_event!~"{RUN_SLOW_CI_EVENT}|{RERUN_CI_EVENT_PREFIX}.*"'
    )
    query = (
        f'last_over_time({{__name__=~"{metric_pattern}",{ci_event_matcher},'
        f'pr="{pr}"}}[{_badge_prometheus_lookback()}])'
    )
    url = f"{base_url}/api/v1/query?{urlencode({'query': query})}"
    try:
        payload = _http_get_json(url, upstream="prometheus")
    except Exception:
        return False, None
    if not isinstance(payload, dict) or payload.get("status") != "success":
        return False, None
    data = payload.get("data")
    if not isinstance(data, dict):
        return False, None
    result = data.get("result")
    if not isinstance(result, list):
        return False, None

    lines: list[str] = []
    job_values: dict[
        tuple[tuple[str, str, str, str], str, str], dict[str, float | bool]
    ] = {}
    for item in result:
        if not isinstance(item, dict):
            continue
        metric = item.get("metric")
        value = item.get("value")
        if (
            not isinstance(metric, dict)
            or not isinstance(value, list)
            or len(value) < 2
        ):
            continue
        metric_name = metric.get("__name__")
        if not isinstance(metric_name, str):
            continue
        labels = {str(k): str(v) for k, v in metric.items() if k != "__name__"}
        try:
            metric_value = float(value[1])
        except (TypeError, ValueError):
            continue
        lines.append(f"{metric_name}{metric_labels(labels)} {value[1]}")
        if metric_name not in {
            "pytest_run_job_member_info",
            "pytest_run_job_total_tests",
            "pytest_run_job_failed_tests",
        }:
            continue
        test_job = labels.get("test_job", "")
        if not test_job:
            continue
        run_key = (
            labels.get("service_name", ""),
            labels.get("provider", ""),
            labels.get("pr", ""),
            labels.get("run_id", ""),
        )
        # `hardware` is half of a job's identity: one run_models_gpu run executes
        # the same test_job on single- *and* multi-GPU, and those are separate
        # executions with their own totals (which is why the exporter emits the
        # job rollups keyed by (test_job, hardware), and why the PR dashboard's
        # Past Runs panel counts and sums the per-hardware series). Keying on
        # test_job alone collapsed the pair into one entry, so the max() below
        # reported the worse hardware's failure count against a single
        # hardware's test count -- 7 failed / 52 tests / 1 job for a run that
        # really did 8 failed / 104 tests / 2 jobs.
        job_key = (run_key, test_job, labels.get("hardware", ""))
        aggregate = job_values.setdefault(
            job_key, {"member": False, "total_tests": 0.0, "failed_tests": 0.0}
        )
        if metric_name == "pytest_run_job_member_info":
            aggregate["member"] = True
        elif metric_name == "pytest_run_job_total_tests":
            aggregate["total_tests"] = max(
                float(aggregate["total_tests"]), metric_value
            )
        elif metric_name == "pytest_run_job_failed_tests":
            aggregate["failed_tests"] = max(
                float(aggregate["failed_tests"]), metric_value
            )
    summary = (
        _latest_pr_run_summary(pr, source="\n".join(lines), event=event)
        if lines
        else None
    )
    if summary is None:
        # Prometheus answered: this PR has no such run in the lookback.
        return True, None

    summary_key = (
        str(summary.get("service_name") or ""),
        str(summary.get("provider") or ""),
        str(summary.get("pr") or ""),
        str(summary.get("run_id") or ""),
    )
    matching_jobs = [
        aggregate
        for (run_key, _test_job, _hardware), aggregate in job_values.items()
        if run_key == summary_key
    ]
    if matching_jobs:
        summary["total_tests"] = sum(
            float(aggregate["total_tests"]) for aggregate in matching_jobs
        )
        summary["failed_tests"] = sum(
            float(aggregate["failed_tests"]) for aggregate in matching_jobs
        )
        summary["job_count"] = len(matching_jobs)
    return True, summary


def _pr_run_summary_from_prometheus(
    pr: str, event: str = DEFAULT_BADGE_EVENT
) -> dict[str, str | float | int | None] | None:
    return _prometheus_badge_lookup(pr, event)[1]


def _pr_extracted_rows(
    pr: str,
) -> list[tuple[dict[str, str | int], list[dict[str, str | float]]]]:
    """Search Tempo for this PR's traces and shape them into (trace_info, rows).

    Streams exactly like :func:`iter_traces`: each fetched trace is shaped into
    its small row set and then dropped, so the multi-MB traces never pile up on
    the heap (a single PR can return the full search limit of large traces, and a
    materialise-then-aggregate approach would spike the process toward its OOM
    ceiling). Returns [] on any search/fetch failure, which the caller renders as
    "no data" rather than erroring the badge.
    """
    base_url = tempo_base_url()
    service_name = os.getenv("PYTEST_TRACE_EXPORTER_SERVICE_NAME", DEFAULT_SERVICE_NAME)
    limit = env_int(
        "PYTEST_TRACE_EXPORTER_BADGE_TRACE_LIMIT", DEFAULT_BADGE_TRACE_LIMIT
    )
    end = int(time.time())
    start = end - _badge_lookback_seconds()
    # Handlers validate `pr` as digits-only before we get here; quote() in the
    # search keeps the TraceQL well-formed regardless.
    selector = f'resource.vcs.change.id = "{pr}"'
    try:
        trace_ids = search_trace_ids(
            base_url, service_name, start, end, limit, extra_selector=selector
        )
    except Exception:
        return []
    if not trace_ids:
        return []

    workers = max(
        1,
        min(
            env_int(
                "PYTEST_TRACE_EXPORTER_FETCH_CONCURRENCY", DEFAULT_FETCH_CONCURRENCY
            ),
            len(trace_ids),
        ),
    )
    extracted: list[tuple[dict[str, str | int], list[dict[str, str | float]]]] = []
    pending = iter(trace_ids)
    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="badge-fetch"
    ) as pool:
        inflight = {
            pool.submit(get_trace, tid, base_url) for tid in islice(pending, workers)
        }
        while inflight:
            done, inflight = wait(inflight, return_when=FIRST_COMPLETED)
            for future in done:
                nxt = next(pending, None)
                if nxt is not None:
                    inflight.add(pool.submit(get_trace, nxt, base_url))
                try:
                    trace = future.result()
                except Exception:
                    trace = None
                if trace is not None:
                    # Shape into small rows; the full trace is then dropped.
                    extracted.append(extract_trace_rows(trace))
    return extracted


def _pr_run_summary_cached(
    pr: str, event: str = DEFAULT_BADGE_EVENT
) -> dict[str, str | float | int | None] | None:
    """Latest-run summary for one of a PR's CI streams: payload, Prometheus,
    then memoized Tempo.

    The live payload is the cheap path — a PR that ran inside the render window
    is already there. Otherwise query persisted Prometheus rollups, falling back
    to a per-PR Tempo search when needed. Misses are memoized for
    :func:`_badge_cache_seconds`.
    """
    summary = _latest_pr_run_summary(pr, event=event)
    if summary is not None:
        return summary

    cache_key = (pr, event)
    now = time.monotonic()
    with _pr_summary_cache_lock:
        hit = _pr_summary_cache.get(cache_key)
        if hit is not None and hit[0] > now:
            return hit[1]

    answered, summary = _prometheus_badge_lookup(pr, event)
    if answered and summary is None:
        # Prometheus holds every run roll-up for 90 days: "no run" from it is
        # the answer. Searching Tempo instead fetched every trace of the PR
        # (PR CI ones included) to learn it has no run-slow run: 18-97 s per
        # badge (2026-09-28).
        with _pr_summary_cache_lock:
            _pr_summary_cache[cache_key] = (
                time.monotonic() + _badge_cache_seconds(),
                None,
            )
        return None
    if summary is not None:
        with _pr_summary_cache_lock:
            _pr_summary_cache[cache_key] = (
                time.monotonic() + _badge_cache_seconds(),
                summary,
            )
        return summary

    # The Tempo search is not stream-scoped: TraceQL would have to test an
    # attribute that legitimately does not exist on PR CI traces, so we fetch the
    # PR's traces once and let the roll-up filter by ci_event, exactly as the
    # payload and Prometheus paths do.
    extracted = _pr_extracted_rows(pr)
    summary = (
        _latest_pr_run_summary(
            pr,
            source="\n".join(extract_run_rollup_metrics(_extracted=extracted)),
            event=event,
        )
        if extracted
        else None
    )
    with _pr_summary_cache_lock:
        _pr_summary_cache[cache_key] = (
            time.monotonic() + _badge_cache_seconds(),
            summary,
        )
    return summary


def render_pr_badge_svg(pr: str, event: str = DEFAULT_BADGE_EVENT) -> bytes:
    summary = _pr_run_summary_cached(pr, event)
    if summary is None:
        # Every PR gets PR CI, so a missing PR-CI summary means the pipeline has
        # not ingested it (yet) — "no data", a statement about us. A run-slow run
        # only exists once a maintainer asks for one, so its absence is a fact
        # about the PR: "not run" makes the badge a usable answer to "has anyone
        # run the GPU tests on this?" instead of implying a broken exporter.
        message = "not run" if event == BADGE_EVENT_RUN_SLOW else "no data"
        color = "9f9f9f"
    else:
        failed = int(float(summary.get("failed_tests") or 0))
        total_value = int(float(summary.get("total_tests") or 0))
        total = _format_badge_count(summary.get("total_tests"))
        jobs = _format_badge_count(summary.get("job_count"))
        color = _badge_failure_color(failed, total_value)
        message = f"{failed} failed / {total} tests / {jobs} jobs"
        # Green is reserved for a still-open passing PR. A passing PR we know has
        # merged shows the merged blue; one closed without merging shows a muted
        # grey. An unknown state (PR aged out of the render window) stays green.
        if failed <= 0:
            state = _pr_state_for_badge(pr)
            if state == "merged":
                color = BADGE_MERGED_COLOR
                message = f"merged / {total} tests / {jobs} jobs"
            elif state == "closed":
                color = BADGE_CLOSED_COLOR
                message = f"closed / {total} tests / {jobs} jobs"

    # The badge lives inside the PR body, where the number is already obvious;
    # spending the label on which stream this is lets both badges sit on one line.
    label = BADGE_EVENT_LABELS.get(event, BADGE_EVENT_LABELS[DEFAULT_BADGE_EVENT])
    label_width = max(70, 7 * len(label) + 10)
    message_width = max(120, 7 * len(message) + 10)
    width = label_width + message_width
    escaped_label = html.escape(label)
    escaped_message = html.escape(message)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="20" role="img" aria-label="{escaped_label}: {escaped_message}">
  <linearGradient id="s" x2="0" y2="100%">
    <stop offset="0" stop-color="#bbb" stop-opacity=".1"/>
    <stop offset="1" stop-opacity=".1"/>
  </linearGradient>
  <clipPath id="r"><rect width="{width}" height="20" rx="3" fill="#fff"/></clipPath>
  <g clip-path="url(#r)">
    <rect width="{label_width}" height="20" fill="#555"/>
    <rect x="{label_width}" width="{message_width}" height="20" fill="{_badge_fill(color)}"/>
    <rect width="{width}" height="20" fill="url(#s)"/>
  </g>
  <g fill="#fff" text-anchor="middle" font-family="Verdana,Geneva,DejaVu Sans,sans-serif" text-rendering="geometricPrecision" font-size="11">
    <text x="{label_width / 2:.1f}" y="15" fill="#010101" fill-opacity=".3">{escaped_label}</text>
    <text x="{label_width / 2:.1f}" y="14">{escaped_label}</text>
    <text x="{label_width + message_width / 2:.1f}" y="15" fill="#010101" fill-opacity=".3">{escaped_message}</text>
    <text x="{label_width + message_width / 2:.1f}" y="14">{escaped_message}</text>
  </g>
</svg>
'''
    return svg.encode("utf-8")


def render_pr_summary_json(pr: str, event: str = DEFAULT_BADGE_EVENT) -> bytes:
    summary = _pr_run_summary_cached(pr, event)
    payload = {
        "pr": pr,
        "event": event,
        "available": summary is not None,
        "latest_run": summary,
    }
    return json.dumps(payload, sort_keys=True).encode("utf-8") + b"\n"


def _mem_soft_limit_bytes() -> int:
    """Soft RSS ceiling in bytes (0 = disabled). Default ~88% of the 640 MiB
    container limit."""
    return (
        max(0, env_int("PYTEST_TRACE_EXPORTER_MEM_SOFT_MB", DEFAULT_MEM_SOFT_MB))
        * 1024
        * 1024
    )


def _malloc_trim() -> None:
    """Hand freed heap back to the OS (glibc ``malloc_trim``); no-op elsewhere.

    Clearing a cache frees Python objects, but glibc keeps the pages, so RSS does
    not fall and the next render would see the same over-limit RSS again.
    """
    try:
        import ctypes

        ctypes.CDLL(None).malloc_trim(0)
    except (OSError, AttributeError, ValueError):
        pass


def _drop_trace_cache() -> int:
    global _trace_cache_bytes
    with _trace_cache_lock:
        dropped = len(_trace_cache)
        _trace_cache.clear()
        _trace_cache_sizes.clear()
        _trace_cache_bytes = 0
    return dropped


def _drop_shaped_cache() -> int:
    global _shaped_cache_bytes
    with _shaped_cache_lock:
        dropped = len(_shaped_cache)
        _shaped_cache.clear()
        _shaped_cache_sizes.clear()
        _shaped_meta.clear()
        _shaped_cache_bytes = 0
    return dropped


def _observe_memory_relief(cache: str) -> None:
    with _render_profile_lock:
        _memory_relief_total[cache] = _memory_relief_total.get(cache, 0) + 1


def _relieve_memory_pressure() -> None:
    """Before a render, if RSS is over the soft limit, drop reclaimable caches so
    the render reuses freed heap instead of stacking new allocations on a
    near-full process and tipping into the hard cgroup limit (an OOM-kill).

    Escalates: the raw-trace cache first (multi-MB parsed traces, the bulk of
    what is reclaimable), then — only if RSS is still over after returning the
    freed heap to the OS — the shaped cache. The shaped cache is small and is
    what lets a render skip Tempo: dropping it on every render (when RSS sat
    above a stale soft limit) made every render re-fetch its whole window, with
    zero cache hits. Tempo is the durable source, so a dropped entry is just
    re-fetched — bounded by the per-render fetch cap, and the run-settle gate
    means a run's roll-up still waits until its re-fetched shards are back.
    Best-effort — a pure safety valve under load, off when MEM_SOFT_MB <= 0.
    """
    soft = _mem_soft_limit_bytes()
    if soft <= 0:
        return
    rss = _process_resident_bytes()
    if rss is None or rss < soft:
        return
    dropped = _drop_trace_cache()
    _malloc_trim()
    _observe_memory_relief("trace")
    after = _process_resident_bytes()
    dropped_shaped = 0
    if after is None or after >= soft:
        dropped_shaped = _drop_shaped_cache()
        _malloc_trim()
        _observe_memory_relief("shaped")
        after = _process_resident_bytes()
    mib = 1024 * 1024
    print(
        f"[pytest-trace-exporter] RSS {rss // mib}MiB over soft limit "
        f"{soft // mib}MiB; dropped {dropped} raw and {dropped_shaped} shaped "
        f"cached traces; RSS now "
        f"{'?' if after is None else after // mib}MiB",
        file=sys.stderr,
        flush=True,
    )


def _refresh_cache_once() -> None:
    _begin_render()
    try:
        with _render_phase("memory_relief"):
            _relieve_memory_pressure()
        _write_payload_atomic(_payload_path())
        with _render_phase("prune_run_store"):
            _maybe_prune_run_store()
    finally:
        _finish_render()


def _refresh_loop(interval: float) -> None:
    """Re-render the payload in the background: render, then sleep `interval`.

    Renders immediately on start (so the cache fills within one render) and never
    holds the lock during the slow render — only the quick payload swap is locked.
    """
    while True:
        started = time.monotonic()
        failed = False
        try:
            _refresh_cache_once()
        except Exception:  # never let the refresher thread die
            failed = True
        elapsed = time.monotonic() - started
        if failed or elapsed >= _refresh_slow_seconds():
            reason = "error" if failed else "slow"
            pause = max(1.0, _refresh_cooldown_seconds())
        else:
            reason = "interval"
            pause = max(1.0, interval)
        _observe_refresh_pause(reason, pause)
        time.sleep(pause)


# ---------------------------------------------------------------------------
# Per-run test drill-down (/run). pytest_test_duration_seconds is no longer
# keyed by run (that caused the Prometheus cardinality blow-up), so the
# "tests in this run" tables that used to query that metric by run_id are
# served here from the run's traces instead — same pattern as /failure.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Per-run rows persistence. The render loop already reconstructs each run's
# COMPLETE test set (to keep the rollups accurate as job traces age out of the
# window); we persist those small rows keyed by run id so the /run drill-down
# can serve them directly — fast and complete over the whole retention window —
# instead of re-searching Tempo on demand. Tempo search is capped at a 26h
# window and re-fetching a large sharded run's traces per view is slow, so the
# search path is only a fallback for runs not (yet) persisted.
#
# No-op unless PYTEST_TRACE_EXPORTER_RUN_STORE points at a writable directory.
# ---------------------------------------------------------------------------

# The slim per-test fields the /run table needs (the full shaped row is larger).
_RUN_STORE_FIELDS = (
    "test_nodeid",
    "test_job",
    "hardware",
    "status_code",
    "duration_seconds",
    "trace_id",
    "pr",
)
# Exception fields are kept only on failing rows. MIC metadata is kept only on
# MIC rows, leaving ordinary pytest rows and their metric cardinality unchanged.
_RUN_STORE_OPTIONAL_FIELDS = (
    "exception_type",
    "exception_message",
    "outcome",
) + mic_page.ROW_FIELDS


def _run_store_dir() -> str:
    return os.getenv("PYTEST_TRACE_EXPORTER_RUN_STORE", "").rstrip("/")


_main_run_store_rows_cache: tuple[float, list[tuple[dict, float]]] = (0.0, [])
_main_run_store_rows_lock = threading.Lock()


def iter_recent_main_run_store_rows(
    *,
    now: float | None = None,
    directory: str | None = None,
) -> list[tuple[dict, float]]:
    """Return recent persisted main-branch rows for slowest-test metrics.

    The run store can be several GiB, so this is intentionally bounded and
    cached. It scans newest files first, keeps only rows carrying ``pr=main``,
    then caps the returned rows to the slowest durations.
    """
    global _main_run_store_rows_cache
    directory = _run_store_dir() if directory is None else directory
    if not directory:
        return []
    now = time.time() if now is None else now
    with _main_run_store_rows_lock:
        cached_at, cached_rows = _main_run_store_rows_cache
        ttl = env_int(
            "PYTEST_TRACE_EXPORTER_MAIN_DURATION_STORE_CACHE_SECONDS",
            int(DEFAULT_MAIN_DURATION_STORE_CACHE_SECONDS),
        )
        if now - cached_at < ttl:
            return list(cached_rows)
    max_files = env_int(
        "PYTEST_TRACE_EXPORTER_MAIN_DURATION_STORE_MAX_FILES",
        DEFAULT_MAIN_DURATION_STORE_MAX_FILES,
    )
    max_series = env_int(
        "PYTEST_TRACE_EXPORTER_MAIN_DURATION_MAX_SERIES",
        DEFAULT_MAIN_DURATION_STORE_MAX_SERIES,
    )
    max_age = float(
        env_int(
            "PYTEST_TRACE_EXPORTER_MAIN_DURATION_STORE_MAX_AGE_SECONDS",
            int(DEFAULT_MAIN_DURATION_STORE_MAX_AGE_SECONDS),
        )
    )
    try:
        files = [
            (entry.path, entry.stat().st_mtime)
            for entry in os.scandir(directory)
            if entry.name.endswith(".json.gz") and entry.is_file()
        ]
    except OSError:
        return []
    files.sort(key=lambda item: item[1], reverse=True)
    rows: list[tuple[dict, float]] = []
    for path, mtime in files[: max(max_files, 0)]:
        if max_age > 0 and now - mtime > max_age:
            continue
        try:
            with gzip.open(path, "rb") as fh:
                data = json.loads(fh.read())
        except (OSError, ValueError):
            continue
        stored_rows = data.get("rows")
        for row in stored_rows if isinstance(stored_rows, list) else []:
            if str(row.get("pr") or "") == "main":
                rows.append((row, mtime))
        if max_series > 0 and len(rows) > max_series * 5:
            rows = sorted(
                rows,
                key=lambda item: float(item[0].get("duration_seconds") or 0.0),
                reverse=True,
            )[:max_series]
    if max_series > 0 and len(rows) > max_series:
        rows = sorted(
            rows,
            key=lambda item: float(item[0].get("duration_seconds") or 0.0),
            reverse=True,
        )[:max_series]
    with _main_run_store_rows_lock:
        _main_run_store_rows_cache = (now, list(rows))
    return rows


def _run_store_path(directory: str, run_id: str) -> str:
    # run ids contain ':' (and could contain '/'); make a filesystem-safe name.
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", run_id)[:200]
    return os.path.join(directory, f"{safe}.json.gz")


def _load_run_store(run_id: str, directory: str) -> dict:
    """Return a run's persisted store dict (``{}`` if missing / unreadable)."""
    try:
        with gzip.open(_run_store_path(directory, run_id), "rb") as fh:
            data = json.loads(fh.read())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


_mic_store_lock = threading.Lock()


def _persist_mic_rows(run_id: str, rows, directory: str) -> None:
    mic_rows = [
        r
        for r in rows
        if r.get("test_job") == "fast-integration"
        and str(r.get("test_nodeid", "")).startswith("tests/contracts::")
    ]
    if not mic_rows:
        return
    try:
        with _mic_store_lock:
            # Retain recovered metadata when the main run store still carries
            # older rows without MIC fields. Both ingestion and backfill use this.
            previous = _load_run_store(run_id, directory).get("rows", [])
            merged = {(r.get("trace_id"), r.get("test_nodeid")): r for r in previous}
            for row in mic_rows:
                key = (row.get("trace_id"), row.get("test_nodeid"))
                merged[key] = {**merged.get(key, {}), **row}
            os.makedirs(directory, exist_ok=True)
            path = _run_store_path(directory, run_id)
            tmp = f"{path}.{os.getpid()}.tmp"
            with gzip.open(tmp, "wb") as fh:
                fh.write(
                    json.dumps(
                        {"run_id": run_id, "rows": list(merged.values())}
                    ).encode()
                )
            os.replace(tmp, path)
    except OSError:
        pass  # A MIC page cache failure must not interrupt the main run store.


def persist_run_rows(
    run_id: str,
    rows: list[dict[str, str | float]],
    *,
    failed_traces: dict[str, dict[str, str]] | None = None,
    directory: str | None = None,
) -> None:
    """Merge a run's slim test rows into the store (atomic; best-effort).

    Critically a *merge*, not an overwrite: a large run executes for longer than
    the exporter's lookback window and has more shard traces than the caches
    hold, so any single render only reconstructs the subset of shards currently
    in the window. Unioning across renders (keyed by trace_id+test_nodeid) lets
    the store accumulate the COMPLETE run as its shards rotate through the
    window, instead of being capped at one render's partial view.

    ``failed_traces`` (``trace_id -> {test_job, hardware}``) records shards whose
    run/session span errored. It is merged and persisted alongside the rows —
    NOT as synthetic test rows (which would leak into the /run drill-down) — so
    :func:`_update_run_store_counts` can hold a job's failure count at >= 1 even
    after every shard whose ERROR test rows we never read has aged out of the
    caches. The rollup's in-window run-span floor and this store-side floor are
    the two halves of the same guarantee: a failed job never renders green.
    """
    directory = _run_store_dir() if directory is None else directory
    if not directory or not run_id:
        return
    try:
        os.makedirs(directory, exist_ok=True)
        existing = _load_run_store(run_id, directory)
        merged: dict[tuple[str, str], dict[str, str | float | None]] = {}
        existing_rows = existing.get("rows")
        for r in existing_rows if isinstance(existing_rows, list) else []:
            merged[(str(r.get("trace_id", "")), str(r.get("test_nodeid", "")))] = r
        # A re-read of an in-flight trace usually brings back rows the store
        # already has; only rewrite the (multi-MB, gzipped) file when the union
        # actually changed.
        changed = not existing
        for r in rows:
            slim_row = {k: r.get(k) for k in _RUN_STORE_FIELDS}
            slim_row.update({k: r[k] for k in _RUN_STORE_OPTIONAL_FIELDS if r.get(k)})
            key = (str(r.get("trace_id", "")), str(r.get("test_nodeid", "")))
            previous = merged.get(key)
            if previous and previous.get("outcome") and not slim_row.get("outcome"):
                slim_row["outcome"] = previous["outcome"]
            if previous != slim_row:
                merged[key] = slim_row
                changed = True
        merged_failed: dict[str, dict[str, str]] = {}
        existing_failed = existing.get("failed_traces")
        if isinstance(existing_failed, dict):
            merged_failed.update(existing_failed)
        if failed_traces:
            for trace_id, failed in failed_traces.items():
                if merged_failed.get(trace_id) != failed:
                    merged_failed[trace_id] = failed
                    changed = True
        mic_directory = os.path.join(directory, "mic")
        if changed or not os.path.exists(_run_store_path(mic_directory, run_id)):
            _persist_mic_rows(run_id, merged.values(), mic_directory)
        if not changed:
            # Still (re)seed the counts after a restart, when the store is the
            # only copy of them; otherwise they are already current.
            with _run_store_counts_lock:
                known = run_id in _run_store_counts
            if not known:
                _update_run_store_counts(
                    run_id, iter(merged.values()), failed_traces=merged_failed
                )
            return
        payload = json.dumps(
            {
                "run_id": run_id,
                "rows": list(merged.values()),
                "failed_traces": merged_failed,
            }
        ).encode("utf-8")
        path = _run_store_path(directory, run_id)
        tmp = f"{path}.{os.getpid()}.tmp"
        with gzip.open(tmp, "wb") as fh:
            fh.write(payload)
        os.replace(tmp, path)  # atomic swap so a reader never sees a torn file
        # Cache the authoritative per-job counts from the union we just merged,
        # so the rollup can reconcile against them without re-reading the store.
        _update_run_store_counts(
            run_id, iter(merged.values()), failed_traces=merged_failed
        )
    except OSError:
        pass


def load_run_rows(
    run_id: str, *, directory: str | None = None
) -> list[dict[str, str | float]] | None:
    """Return a run's persisted rows, or None if not stored / unreadable."""
    directory = _run_store_dir() if directory is None else directory
    if not directory or not run_id:
        return None
    data = _load_run_store(run_id, directory)
    rows = data.get("rows")
    return rows if isinstance(rows, list) else None


# Traces read for MIC details that carried none (older runner, pruned spans):
# nothing is persisted for them, so without this every /mic/data build fetched
# them from Tempo again. A failed fetch is not remembered and is retried.
MIC_TRACE_MISS_TTL_SECONDS = 6 * 3600.0
_mic_trace_misses: dict[str, float] = {}
_mic_trace_misses_lock = threading.Lock()


def _mic_trace_rows(trace_id: str) -> list[dict]:
    now = time.monotonic()
    with _mic_trace_misses_lock:
        if _mic_trace_misses.get(trace_id, 0.0) > now:
            return []
    trace = fetch_failure_trace(trace_id)
    if not trace:
        return []
    info, rows = extract_trace_rows(trace)
    if not any(row.get("mic.failure") for row in rows):
        with _mic_trace_misses_lock:
            for key, expires in list(_mic_trace_misses.items()):
                if expires <= now:
                    del _mic_trace_misses[key]
            _mic_trace_misses[trace_id] = now + MIC_TRACE_MISS_TTL_SECONDS
    directory = _run_store_dir()
    if directory:
        _persist_mic_rows(
            str(info.get("run_id", "")), rows, os.path.join(directory, "mic")
        )
    return rows


@lru_cache(maxsize=1)
def _mic_provenance_index() -> dict:
    path = Path(__file__).parents[1] / "contracts/data/fixture-provenance.json"
    return json.loads(path.read_text())["fixtures"]


def _mic_build_metadata(pin: tuple[str, str]) -> dict:
    # Public egress is denied in production. Resolve historical build identity
    # from the exact pinned Hub records shipped with the runner; new runs emit
    # their own provenance, so an unknown pin never causes a network request.
    repo, revision = pin
    return dict(_mic_provenance_index().get(f"{repo}@{revision}", {}))


def load_mic_rows(run_id: str) -> list[dict[str, str | float]] | None:
    directory = _run_store_dir()
    if not directory:
        return None
    return load_run_rows(run_id, directory=os.path.join(directory, "mic"))


def persist_settled_runs(
    rollup_extracted: list[tuple[dict[str, str | int], list[dict[str, str | float]]]],
    *,
    directory: str | None = None,
) -> None:
    """Persist each settled run's complete rows, grouped from the render's
    complete per-run extract (one file per run, rewritten as the run settles)."""
    directory = _run_store_dir() if directory is None else directory
    if not directory:
        return
    by_run: dict[str, list[dict[str, str | float]]] = {}
    failed_by_run: dict[str, dict[str, dict[str, str]]] = {}
    for trace_info, rows in rollup_extracted:
        run_id = str(trace_info.get("run_id", ""))
        if not run_id:
            continue
        by_run.setdefault(run_id, []).extend(rows)
        # Record shards whose run/session span errored so the store keeps a
        # non-zero failure floor for their job even after every unread-failure
        # shard ages out (mirrors the rollup's in-window run-span floor).
        if int(trace_info.get("run_failed", 0) or 0):
            trace_id = str(trace_info.get("trace_id", ""))
            if trace_id:
                job = str(trace_info.get("test_job", "unknown"))
                hardware = str(trace_info.get("hardware") or hardware_from_job(job))
                failed_by_run.setdefault(run_id, {})[trace_id] = {
                    "test_job": job,
                    "hardware": hardware,
                }
    for run_id, rows in by_run.items():
        persist_run_rows(
            run_id,
            rows,
            failed_traces=failed_by_run.get(run_id),
            directory=directory,
        )


def prune_run_store(
    max_age_seconds: float, *, directory: str | None = None, now: float | None = None
) -> int:
    """Delete stored runs older than *max_age_seconds*. Returns the count removed."""
    directory = _run_store_dir() if directory is None else directory
    if not directory:
        return 0
    now = time.time() if now is None else now
    removed = 0
    try:
        names = os.listdir(directory)
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".json.gz"):
            continue
        path = os.path.join(directory, name)
        try:
            if now - os.path.getmtime(path) > max_age_seconds:
                os.remove(path)
                removed += 1
        except OSError:
            pass
    return removed


_RUN_STORE_PRUNE_INTERVAL_SECONDS = 3600.0
_last_run_store_prune = 0.0
_run_store_prune_lock = threading.Lock()


def _run_store_retention_seconds() -> float:
    return env_int("PYTEST_TRACE_EXPORTER_RUN_STORE_RETENTION_DAYS", 14) * 86400.0


def _maybe_prune_run_store() -> None:
    """Prune the run store at most once an hour (called from the render loop)."""
    global _last_run_store_prune
    if not _run_store_dir():
        return
    now = time.time()
    with _run_store_prune_lock:
        if now - _last_run_store_prune < _RUN_STORE_PRUNE_INTERVAL_SECONDS:
            return
        _last_run_store_prune = now
    try:
        prune_run_store(_run_store_retention_seconds(), now=now)
        prune_run_store(
            _run_store_retention_seconds(),
            now=now,
            directory=os.path.join(_run_store_dir(), "mic"),
        )
    except Exception:
        pass


# Tempo rejects any /api/search whose window exceeds query_frontend.search
# max_duration (26h in tempo.yaml). The /run fallback search must stay under it
# or Tempo 4xxs and the run shows empty — so both the default window and any
# caller-supplied window are clamped to this. Runs older than this can't be
# searched; /run then shows the "open in Tempo" hint.
_RUN_SEARCH_MAX_WINDOW_SECONDS = 25 * 3600
# Default fallback window when the caller passes none.
_RUN_SEARCH_FALLBACK_SECONDS = _RUN_SEARCH_MAX_WINDOW_SECONDS
# Cap traces pulled for one /run request so an enormous run can't stall it.
_RUN_SEARCH_MAX_TRACES = 500
# Per-run shaped-rows cache so repeat /run views (and the Run + Job dashboards
# hitting the same run id) don't re-fetch all of a run's traces from Tempo every
# time. A big sharded run is dozens of multi-MB traces; the first view fetches
# them concurrently, subsequent views serve from here.
_RUN_ROWS_CACHE_TTL_SECONDS = 300.0
_RUN_ROWS_ACTIVE_CACHE_TTL_SECONDS = 20.0
_RUN_ROWS_CACHE_MAX = 32
_run_rows_cache: "OrderedDict[str, tuple[float, list[dict[str, str | float]]]]" = (
    OrderedDict()
)
_run_rows_cache_lock = threading.Lock()


def _search_run_trace_ids(
    run_id: str, base_url: str, window: tuple[int, int] | None
) -> list[str]:
    """Best-effort Tempo lookup of a run's trace ids by its run-id attribute.

    Only used when the run has aged out of the in-memory membership map. The
    run id is matched against the same resource tags :func:`extract_trace_rows`
    reads it from. Returns ``[]`` on any error (the caller then renders an
    empty table with an "open in Tempo" hint).
    """
    if window is not None:
        start, end = window
    else:
        end = int(time.time())
        start = end - _RUN_SEARCH_FALLBACK_SECONDS
    # Clamp to Tempo's search max_duration — a wider window is rejected outright
    # (the dashboard can pass e.g. a 7d range), which would silently empty /run.
    if end - start > _RUN_SEARCH_MAX_WINDOW_SECONDS:
        start = end - _RUN_SEARCH_MAX_WINDOW_SECONDS
    service_name = os.getenv("PYTEST_TRACE_EXPORTER_SERVICE_NAME", DEFAULT_SERVICE_NAME)
    rid = run_id.replace('"', "")
    selector = (
        f'(resource.transformers.test.run.id = "{rid}" '
        f'|| resource.cicd.pipeline.run.id = "{rid}")'
    )
    try:
        ids, _ = search_all_trace_ids(
            base_url,
            service_name,
            start,
            end,
            _RUN_SEARCH_MAX_TRACES,
            extra_selector=selector,
        )
    except Exception:
        return []
    return ids


def gather_run_test_rows(
    run_id: str,
    *,
    base_url: str | None = None,
    window: tuple[int, int] | None = None,
) -> list[dict[str, str | float]]:
    """Collect every test row for one workflow run, for the /run drill-down.

    Source order: the in-memory run-membership map (covers any run seen in the
    last ``RUN_MEMBERSHIP_TTL_SECONDS``, i.e. the recent runs dashboards link
    to), then per trace the shaped cache, the raw trace cache, or a direct
    fetch; falling back to a Tempo search by run id for runs aged out of cache.
    """
    if not run_id:
        return []
    if base_url is None:
        base_url = tempo_base_url()

    now = time.time()
    with _run_rows_cache_lock:
        hit = _run_rows_cache.get(run_id)
        # An in-flight run's page polls itself, so its rows must not sit in
        # this cache for the full TTL between polls.
        ttl = (
            _RUN_ROWS_ACTIVE_CACHE_TTL_SECONDS
            if run_is_active(run_id)
            else _RUN_ROWS_CACHE_TTL_SECONDS
        )
        if hit is not None and now - hit[0] < ttl:
            _run_rows_cache.move_to_end(run_id)
            return hit[1]

    # Persisted store: complete rows the render loop saved when the run settled,
    # available for the whole retention window without any Tempo search/fetch.
    stored = load_run_rows(run_id)
    if stored is not None:
        _cache_run_rows(run_id, stored, now)
        return stored

    # Not persisted (yet) — reconstruct from live state, then Tempo as a fallback.
    with _run_state_lock:
        members = _run_members.get(run_id)
        trace_ids = list(members) if members else []
    if not trace_ids:
        trace_ids = _search_run_trace_ids(run_id, base_url, window)

    rows: list[dict[str, str | float]] = []
    to_fetch: list[str] = []
    for trace_id in trace_ids:
        # Cache hits (recent runs the render loop already shaped) are free;
        # everything else is fetched concurrently below, not one-at-a-time —
        # a large sharded run is dozens of traces and serial fetch timed out.
        with _shaped_cache_lock:
            entry = _shaped_cache.get(trace_id)
        if entry is None:
            cached = _trace_cache.get(trace_id)
            entry = extract_trace_rows(cached) if cached is not None else None
        if entry is not None:
            rows.extend(entry[1])
        else:
            to_fetch.append(trace_id)
    for trace in _iter_traces_by_ids(to_fetch, base_url):
        rows.extend(extract_trace_rows(trace)[1])

    _cache_run_rows(run_id, rows, now)
    return rows


def _cache_run_rows(
    run_id: str, rows: list[dict[str, str | float]], now: float
) -> None:
    with _run_rows_cache_lock:
        _run_rows_cache[run_id] = (now, rows)
        _run_rows_cache.move_to_end(run_id)
        while len(_run_rows_cache) > _RUN_ROWS_CACHE_MAX:
            _run_rows_cache.popitem(last=False)


# How /run can bucket a run's tests (the dashboards' "Group by" variable).
# "none" (or anything unknown) keeps the flat table.
RUN_GROUP_MODES = ("job", "test", "model", "test_model")

# A group this size or smaller renders expanded: the big groups are the one
# shared breakage a CI breaker wants to skip past, the small ones are the
# unrelated failures they are looking for.
_RUN_GROUP_OPEN_MAX = 5

_PARAM_SUFFIX_RE = re.compile(r"\[.*\]$")


def run_row_model(nodeid: str) -> str:
    """Model a test belongs to, from its node id's path.

    ``tests/models/bert/test_modeling_bert.py::...`` -> ``bert``. Tests outside
    ``tests/models/`` fall back to their first directory under ``tests/``
    (``generation``, ``utils``, ...) or, at the top level, the module stem.
    """
    path = nodeid.split("::", 1)[0]
    parts = [p for p in path.split("/") if p]
    if "tests" in parts:
        parts = parts[parts.index("tests") + 1 :]
    if len(parts) >= 3 and parts[0] == "models":
        return parts[1]
    if len(parts) >= 2:
        return parts[0]
    return os.path.splitext(parts[0])[0] if parts else ""


def run_row_test_name(row: dict[str, str | float]) -> str:
    """Test function name without its parametrization (``test_x[a-b]`` -> ``test_x``),
    so one test failing across every parameter or model reads as one group."""
    name = str(row.get("test_function", "") or "")
    if not name:
        name = str(row.get("test_nodeid", "")).rsplit("::", 1)[-1]
    return _PARAM_SUFFIX_RE.sub("", name)


def _run_group_key(row: dict[str, str | float], mode: str) -> str:
    if mode == "job":
        return str(row.get("test_job", ""))
    if mode == "model":
        return run_row_model(str(row.get("test_nodeid", "")))
    if mode == "test":
        return run_row_test_name(row)
    # test_model
    return (
        f"{run_row_model(str(row.get('test_nodeid', '')))} · {run_row_test_name(row)}"
    )


def _run_row_html(
    row: dict[str, str | float], run_id: str, focused: bool = False
) -> str:
    esc = html.escape
    nodeid = str(row.get("test_nodeid", ""))
    trace_id = str(row.get("trace_id", ""))
    pr = str(row.get("pr", ""))
    st = str(row.get("status_code", ""))
    is_err = st == "ERROR"
    dur = float(row.get("duration_seconds", 0) or 0)
    # The per-test page is no longer backed by per-run Prometheus series, so
    # pass the run context it needs (run_id, pr, the numeric GitHub run id)
    # as URL vars. gh_run_id is the leading digits of run_id ("12345:1" ->
    # "12345") for the "Full logs" GitHub link.
    gh_run_id = re.match(r"\d+", run_id)
    # Origin-relative link to the per-test page; opens the parent Grafana frame.
    href = (
        f"/d/pytest-test/test?orgId=1"
        f"&var-trace_id={quote(trace_id, safe='')}"
        f"&var-test_nodeid={quote(nodeid, safe='')}"
        f"&var-run_id={quote(run_id, safe='')}"
        f"&var-pr={quote(pr, safe='')}"
        f"&var-gh_run_id={gh_run_id.group(0) if gh_run_id else ''}"
    )
    st_cls = "err" if is_err else "ok"
    st_txt = "FAIL" if is_err else esc(st or "OK")
    if is_err and trace_id:
        # Loaded on click by _RUN_ERROR_TOGGLE_JS: an inline /failure frame under
        # the row, so the list never fetches a trace nobody opened.
        failure = (
            f"/failure?trace_id={quote(trace_id, safe='')}"
            f"&test_nodeid={quote(nodeid, safe='')}"
        )
        st_txt += (
            f" <button class='tb' type='button' data-src=\"{esc(failure)}\">"
            "error ▸</button>"
        )
    focus_attrs = " id='focus' class='focus'" if focused else ""
    error = ": ".join(
        x
        for x in (
            str(row.get("exception_type", "") or ""),
            str(row.get("exception_message", "") or ""),
        )
        if x
    )
    error_html = f"<div class='exc'>{esc(error)}</div>" if is_err and error else ""
    return (
        f"<tr{focus_attrs}><td class='{st_cls}'>{st_txt}</td>"
        f"<td class='nodeid'><a target='_parent' href=\"{esc(href)}\">"
        f"{esc(nodeid)}</a>{error_html}</td>"
        f"<td>{esc(str(row.get('test_job', '')))}</td>"
        f"<td>{esc(hardware_display(str(row.get('hardware', ''))))}</td>"
        f"<td class='dur'>{dur:.3f}s</td></tr>"
    )


# Toggles a failing row's traceback: inserts (or removes) a row holding an
# iframe of /failure for that test, sized to its content up to a cap.
_RUN_ERROR_TOGGLE_JS = (
    "<script>document.addEventListener('click',function(e){"
    "var b=e.target.closest('button.tb');if(!b)return;"
    "var tr=b.closest('tr'),n=tr.nextElementSibling;"
    "if(n&&n.classList.contains('tbrow')){n.remove();b.textContent='error ▸';return;}"
    "var r=document.createElement('tr');r.className='tbrow';"
    # A spinner until /failure answers (it fetches and parses the trace), then
    # the frame, sized to its content.
    'r.innerHTML=\'<td colspan="5"><div class="tbload"><i></i>Loading error '
    'details...</div><iframe title="traceback" style="display:none"></iframe>'
    "</td>';"
    "var f=r.querySelector('iframe'),l=r.querySelector('.tbload');"
    "f.onload=function(){if(l)l.remove();f.style.display='';try{f.style.height="
    "Math.min(600,f.contentDocument.documentElement.scrollHeight+4)+'px';}"
    "catch(_){}};f.src=b.dataset.src;tr.after(r);b.textContent='error ▾';"
    "});</script>"
)

# The search box above /run's table: filters the rendered rows as you type
# (every space-separated term must appear in the row: test id, so model and
# test name, job, hardware, error), hiding emptied groups. Enter reloads with
# ?q= so the server filters every row before the row limit cuts the list.
_RUN_SEARCH_JS = (
    "<script>(function(){var q=document.getElementById('q');if(!q)return;"
    "var n=document.getElementById('qn');function apply(){"
    "var t=q.value.toLowerCase().split(/\\s+/).filter(Boolean),m=0,all=0;"
    "document.querySelectorAll('#runbody tbody tr:not(.tbrow)').forEach("
    "function(tr){all++;var h=tr.textContent.toLowerCase(),ok=t.every("
    "function(x){return h.indexOf(x)>=0;});tr.hidden=!ok;"
    "var nx=tr.nextElementSibling;"
    "if(nx&&nx.classList.contains('tbrow'))nx.hidden=!ok;if(ok)m++;});"
    "document.querySelectorAll('#runbody details').forEach(function(d){"
    "var any=d.querySelector('tbody tr:not(.tbrow):not([hidden])');"
    "d.hidden=!any;if(t.length&&any)d.open=true;});"
    "var more=document.getElementById('runbody').dataset.truncated==='1';"
    "n.textContent=t.length?m+' of '+all+' listed match'"
    "+(more?' · Enter searches every test':''):'';}"
    "q.addEventListener('input',apply);"
    "q.addEventListener('keydown',function(e){if(e.key!=='Enter')return;"
    "var u=new URL(location.href),v=q.value.trim();"
    "if(v)u.searchParams.set('q',v);else u.searchParams.delete('q');"
    "location.replace(u);});window.tciRunFilter=apply;apply();})();</script>"
)


def run_row_matches(row: dict[str, str | float], query: str) -> bool:
    """Server half of the search box: every term in the fields a row shows."""
    haystack = " ".join(
        str(row.get(key, "") or "")
        for key in ("test_nodeid", "test_job", "exception_type", "exception_message")
    )
    haystack = f"{haystack} {hardware_display(str(row.get('hardware', '')))}".lower()
    return all(term in haystack for term in query.lower().split())


# The row a Test page link pointed at (?focus=): scroll to it, open its group
# and its traceback, once, on load.
_RUN_FOCUS_JS = (
    "<script>(function(){var f=document.getElementById('focus');if(!f)return;"
    "var d=f.closest('details');if(d)d.open=true;"
    "f.scrollIntoView({block:'center'});"
    "var b=f.querySelector('button.tb');if(b)b.click();})();</script>"
)


def _pick_focus_row(
    rows: list[dict[str, str | float]], focus: str, focus_trace: str
) -> dict[str, str | float] | None:
    """The row ?focus= names: its trace's row when given (the same test can run
    on both hardware classes in one job), else the first with that node id."""
    if not focus:
        return None
    matches = [r for r in rows if str(r.get("test_nodeid", "")) == focus]
    for r in matches:
        if focus_trace and str(r.get("trace_id", "")) == focus_trace:
            return r
    return matches[0] if matches else None


# While the run is in flight (#runbody data-live="1") the page re-fetches itself
# every 30s and swaps the body in place, keeping what the reader opened: groups
# they expanded or collapsed (by data-key) and tracebacks they opened (by
# data-src). Skips hidden tabs; stops once a fetched page says the run is done.
_RUN_LIVE_POLL_JS = (
    "<script>(function(){var cur=document.getElementById('runbody');"
    "if(!cur||cur.dataset.live!=='1')return;var last=cur.innerHTML;"
    "function tick(){if(document.hidden)return setTimeout(tick,30000);"
    "fetch(location.href,{cache:'no-store'}).then(function(r){return r.text();})"
    ".then(function(t){var nb=new DOMParser().parseFromString(t,'text/html')"
    ".getElementById('runbody');if(!nb)return setTimeout(tick,30000);"
    "if(nb.innerHTML!==last){last=nb.innerHTML;var st={},tb={};"
    "cur.querySelectorAll('details[data-key]').forEach(function(d){"
    "st[d.dataset.key]=d.open;});"
    "cur.querySelectorAll('tr.tbrow').forEach(function(r){"
    "var b=r.previousElementSibling&&r.previousElementSibling"
    ".querySelector('button.tb');if(b)tb[b.dataset.src]=r;});"
    "cur.innerHTML=nb.innerHTML;"
    "cur.querySelectorAll('details[data-key]').forEach(function(d){"
    "if(d.dataset.key in st)d.open=st[d.dataset.key];});"
    "cur.querySelectorAll('button.tb').forEach(function(b){var r=tb[b.dataset.src];"
    "if(r){b.closest('tr').after(r);b.textContent='error ▾';}});"
    "if(window.tciRunFilter)window.tciRunFilter();}"
    "cur.dataset.live=nb.dataset.live;"
    "if(nb.dataset.live==='1')setTimeout(tick,30000);})"
    ".catch(function(){setTimeout(tick,30000);});}"
    "setTimeout(tick,30000);})();</script>"
)

_RUN_TABLE_HEAD = (
    "<table><thead><tr><th>Status</th><th>Test</th><th>Job</th>"
    "<th>Hardware</th><th style='text-align:right'>Duration</th></tr></thead><tbody>"
)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _render_run_groups(
    rows: list[dict[str, str | float]],
    run_id: str,
    mode: str,
    limit: int,
    focus_row: dict[str, str | float] | None = None,
) -> list[str]:
    """Bucket rows by ``mode``, largest failing bucket first, one <details> each.

    Every group is always listed (the counts are over all rows); ``limit`` caps
    the rows rendered inside each group, not the number of groups — otherwise
    one big shared breakage would use the whole budget and hide the rest.
    """
    esc = html.escape
    groups: dict[str, list[dict[str, str | float]]] = {}
    for row in rows:
        groups.setdefault(_run_group_key(row, mode), []).append(row)

    def failing(members: list[dict[str, str | float]]) -> int:
        return sum(1 for r in members if str(r.get("status_code", "")) == "ERROR")

    ordered = sorted(
        groups.items(), key=lambda kv: (-failing(kv[1]), -len(kv[1]), kv[0])
    )
    # What each summary line counts besides the tests themselves: the spread
    # across the other dimension is what tells a base-class typo (one test,
    # every model) from a broken model (one model, every test).
    spread = {
        "test": ("model", lambda r: run_row_model(str(r.get("test_nodeid", "")))),
        "model": ("job", lambda r: str(r.get("test_job", ""))),
        "job": ("model", lambda r: run_row_model(str(r.get("test_nodeid", "")))),
        "test_model": ("job", lambda r: str(r.get("test_job", ""))),
    }[mode]
    out = []
    for key, members in ordered:
        n_fail = failing(members)
        members.sort(key=lambda r: str(r.get("test_nodeid", "")))
        shown = members[: max(0, limit)] if limit else members
        has_focus = any(r is focus_row for r in members)
        if has_focus and not any(r is focus_row for r in shown):
            shown = [*shown, focus_row]
        parts = [_plural(len(members), "test")]
        if n_fail and n_fail != len(members):
            parts.append(f"{n_fail} failing")
        n_spread = len({spread[1](r) for r in members})
        if n_spread > 1:
            parts.append(_plural(n_spread, spread[0]))
        exc: dict[str, int] = {}
        for r in members:
            t = str(r.get("exception_type", "") or "")
            if t:
                exc[t] = exc.get(t, 0) + 1
        exc_txt = ", ".join(
            f"{esc(t)} ×{c}" if c > 1 else esc(t)
            for t, c in sorted(exc.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
        )
        if len(exc) > 3:
            exc_txt += f", +{len(exc) - 3} more"
        more = (
            f"<p class='meta'>… {len(members) - len(shown)} more not shown "
            f"(raise <b>Row limit</b>)</p>"
            if len(shown) < len(members)
            else ""
        )
        is_open = " open" if has_focus or len(members) <= _RUN_GROUP_OPEN_MAX else ""
        cls = "err" if n_fail else "ok"
        out.append(
            f"<details{is_open} data-key=\"{esc(key)}\"><summary><span class='{cls}'>"
            f"{esc(key) or '(unknown)'}</span> "
            f"<span class='meta'>— {' · '.join(parts)}"
            f"{' · ' + exc_txt if exc_txt else ''}</span></summary>"
            + _RUN_TABLE_HEAD
            + "".join(_run_row_html(r, run_id, r is focus_row) for r in shown)
            + f"</tbody></table>{more}</details>"
        )
    return out


_RUN_GROUP_LABELS = (
    ("none", "None"),
    ("test", "Test"),
    ("model", "Model"),
    ("test_model", "Test + Model"),
    ("job", "Job"),
)


_RUN_STATUS_LABELS = (("ERROR", "Errors"), (".+", "All"))


def _render_run_toolbar(query: dict[str, list[str]], status: str, group: str) -> str:
    """The panel's own Show / Group by selectors: each option links to the same
    query with that one parameter swapped; the current option is the selected (filled) button."""
    base = {k: v[0] for k, v in query.items() if v}

    def options(param: str, current: str, labels: tuple[tuple[str, str], ...]) -> str:
        links = []
        for value, label in labels:
            if value == current:
                links.append(f"<b class='btn on' aria-current='true'>{label}</b>")
            else:
                href = "?" + urlencode({**base, param: value})
                links.append(f'<a class="btn" href="{html.escape(href)}">{label}</a>')
        return f"<span class='seg'>{''.join(links)}</span>"

    return (
        "<div class='toolbar'><span class='tl'>Show</span>"
        + options("status", status, _RUN_STATUS_LABELS)
        + "<span class='tl'>Group by</span>"
        + options("group", group, _RUN_GROUP_LABELS)
        + "</div>"
    )


class LiveCounts(NamedTuple):
    """What Prometheus knows about a run ahead of the exporter's rows."""

    tests: int
    failures: int
    # The counts moved in the last 30 minutes: a gap on a run still streaming
    # closes within minutes; one on an old run is traces the exporter never got
    # whole, and will not.
    recent: bool
    # ci-github-status's run status (1 queued, 2 in progress, 3 completed), 0
    # when it does not follow the run's workflow (e.g. run-slow).
    run_status: int


_LIVE_COUNTS_TTL_SECONDS = 10.0
_live_counts_cache: dict[tuple[str, str, str], tuple[float, LiveCounts | None]] = {}
_live_counts_lock = threading.Lock()


def live_test_counts(
    run_id: str, job: str = "", hardware: str = ""
) -> LiveCounts | None:
    """otelcol's counts for a run (optionally one job / hardware), from
    ``ci_live_calls_total``, plus GitHub's run status, in one query.

    Ahead of the exporter by minutes: otelcol counts spans on arrival, while
    /run waits for the job's trace to be searched, fetched and shaped. Summed
    over the otelcol replicas (each holds a share). ``None`` when Prometheus
    cannot be asked or has nothing: callers then show only what the exporter
    has. Cached briefly, since a live /run page polls every 30 s.
    """
    base_url = prometheus_base_url()
    if not run_id or not base_url:
        return None
    key = (run_id, job, hardware)
    now = time.monotonic()
    with _live_counts_lock:
        hit = _live_counts_cache.get(key)
        if hit is not None and now - hit[0] < _LIVE_COUNTS_TTL_SECONDS:
            return hit[1]
    matchers = [f'run_id="{run_id}"']
    if job:
        matchers.append(f'test_job="{job}"')
    if hardware:
        matchers.append(f'hardware="{hardware}"')
    selector = "ci_live_calls_total{" + ",".join(matchers) + "}"
    query = (
        f"sum by (status_code) (last_over_time({selector}[6h]))"
        f' or label_replace(sum(increase({selector}[30m])), "status_code",'
        ' "__recent__", "", "")'
        f' or label_replace(max(ci_github_run_status{{run_id="{run_id}"}}),'
        ' "status_code", "__run_status__", "", "")'
    )
    counts: LiveCounts | None = None
    try:
        payload = _http_get_json(
            f"{base_url}/api/v1/query?{urlencode({'query': query})}",
            timeout=3,
            upstream="prometheus",
        )
        result = (
            payload.get("data", {}).get("result", [])
            if isinstance(payload, dict)
            else []
        )
        tests = failures = run_status = 0
        recent = False
        for item in result:
            status = item["metric"].get("status_code")
            value = float(item["value"][1])
            if status == "__recent__":
                recent = value > 0
            elif status == "__run_status__":
                run_status = int(value)
            else:
                tests += int(value)
                if status == "STATUS_CODE_ERROR":
                    failures += int(value)
        if tests or run_status:
            counts = LiveCounts(tests, failures, recent, run_status)
    except Exception:
        counts = None
    with _live_counts_lock:
        _live_counts_cache[key] = (time.monotonic(), counts)
    return counts


def render_run_html(
    run_id: str,
    rows: list[dict[str, str | float]],
    *,
    job: str = "",
    status: str = "",
    limit: int = 200,
    hardware: str = "",
    group: str = "",
    query: dict[str, list[str]] | None = None,
    live: bool = False,
    live_counts: LiveCounts | None = None,
    focus: str = "",
    focus_trace: str = "",
    q: str = "",
) -> str:
    """Render the per-run test table (sortable, links to the per-test page).

    Self-contained dark HTML, embedded via ``<iframe>`` in the Run/Job/PR
    dashboards. Links are origin-relative (the exporter is served under the
    Grafana host via ingress) and open in the parent frame. ``group`` (one of
    ``RUN_GROUP_MODES``) buckets the tests into collapsible groups instead.
    ``query`` is the request's own query string: when given, the page renders
    its own "Group by" links (same query, ``group`` swapped), so the choice
    lives in the panel rather than in a dashboard variable. ``live`` (the run
    is still in flight) makes the page poll itself and update in place.
    ``live_counts`` (:func:`live_test_counts`) adds a banner when the live stream
    has seen failures the exporter has no rows for yet. ``focus`` (a node id,
    with ``focus_trace`` to pick its hardware's row) is the row a Test page link
    came from: always shown, highlighted, scrolled to, its traceback opened.
    ``q`` (the search box, on Enter) keeps only rows matching every term.
    """
    esc = html.escape
    # Optional hardware filter (raw name, e.g. "single-gpu"). Sentinels from the
    # dashboard's includeAll variable mean "no filter".
    hardware_active = bool(hardware) and hardware not in (".+", ".*", "All", "$__all")
    job_rows = [
        r
        for r in rows
        if (not job or str(r.get("test_job", "")) == job)
        and (not hardware_active or str(r.get("hardware", "")) == hardware)
    ]
    # The Run/Job dashboards pass $status_filter as either "ERROR" (Failing) or a
    # regex-all sentinel (".+"/".*"/"All") meaning no filter.
    status_active = bool(status) and status not in (".+", ".*", "All")
    rows = (
        [r for r in job_rows if str(r.get("status_code", "")) == status]
        if status_active
        else job_rows
    )
    unsearched = len(rows)
    if q:
        rows = [r for r in rows if run_row_matches(r, q)]
    rows.sort(key=lambda r: float(r.get("duration_seconds", 0) or 0), reverse=True)
    total = len(rows)
    grouped = group in RUN_GROUP_MODES
    shown = rows if grouped else (rows[: max(0, limit)] if limit else rows)
    focus_row = _pick_focus_row(rows, focus, focus_trace)
    top = len(shown)
    if focus_row is not None and not grouped and not any(r is focus_row for r in shown):
        shown = [*shown, focus_row]  # below the cut: still listed, last
    show_label = "Failing" if status == "ERROR" else esc(status)

    out = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        f"<title>Run {esc(run_id)} tests</title>",
        "<style>"
        "body{margin:0;padding:10px 12px;background:#0b0c0e;color:#d8d9da;"
        "font:13px/1.5 system-ui,sans-serif}"
        "table{width:100%;border-collapse:collapse;table-layout:fixed}"
        "th,td{text-align:left;padding:5px 8px;border-bottom:1px solid #24262b;"
        "white-space:nowrap}"
        "th:first-child,td:first-child{width:102px}"
        "th:nth-child(3),td:nth-child(3){width:150px;overflow-wrap:anywhere}"
        "th:nth-child(4),td:nth-child(4){width:92px}"
        "th:nth-child(5),td:nth-child(5){width:82px}"
        "td:nth-child(3){white-space:normal}"
        "th{color:#8e9197;font:600 11px system-ui,sans-serif;text-transform:uppercase;"
        "letter-spacing:.04em;position:sticky;top:0;background:#0b0c0e}"
        "td.nodeid{white-space:normal;word-break:break-word;"
        "font-family:ui-monospace,Menlo,Consolas,monospace}"
        "td.dur{text-align:right;font-variant-numeric:tabular-nums}"
        "a{color:#6ab0ff;text-decoration:none}a:hover{text-decoration:underline}"
        ".ok{color:#73bf69}.err{color:#ff8a80;font-weight:600}"
        ".meta{margin:0 0 8px;color:#8e9197}"
        "details{border-bottom:1px solid #24262b;padding:4px 0}"
        "summary{cursor:pointer;padding:3px 0;"
        "font-family:ui-monospace,Menlo,Consolas,monospace}"
        "summary .meta{font-family:system-ui,sans-serif}"
        "details table{margin:4px 0 8px 14px;width:calc(100% - 14px)}"
        "button.tb{margin-left:6px;padding:0 6px;background:none;cursor:pointer;"
        "border:1px solid #3a3d44;border-radius:3px;color:#8e9197;"
        "font:11px system-ui,sans-serif}button.tb:hover{color:#d8d9da}"
        "tr.tbrow td{padding:0 0 6px;white-space:normal}"
        ".tbload{padding:10px 12px;color:#8e9197;font:12px system-ui,sans-serif}"
        ".tbload i{display:inline-block;width:10px;height:10px;margin-right:8px;"
        "vertical-align:-1px;border:2px solid #2f3338;border-top-color:#6ab0ff;"
        "border-radius:50%;animation:tbspin .8s linear infinite}"
        "@keyframes tbspin{to{transform:rotate(360deg)}}"
        "tr.focus td{background:rgba(61,113,217,.16)}"
        "td .exc{margin-top:2px;color:#ff8a80;font:12px system-ui,sans-serif;"
        "white-space:normal;overflow-wrap:anywhere}"
        ".search{display:flex;align-items:center;gap:8px;margin:0 0 10px}"
        ".search input{flex:0 1 420px;height:24px;box-sizing:border-box;"
        "padding:0 8px;border:1px solid rgba(204,204,220,.3);border-radius:2px;"
        "background:#111217;color:#d8d9da;font:12px Inter,Helvetica,Arial,sans-serif}"
        ".search input:focus{outline:none;border-color:#3d71d9}"
        "tr.focus td:first-child{box-shadow:inset 3px 0 #3d71d9}"
        "tr.tbrow iframe{width:100%;height:120px;border:1px solid #24262b;"
        "border-radius:4px;background:#0b0c0e}"
        # Grafana's outline secondary button (measured off the dashboards' own
        # "Back to Overview"), joined into a radio-style group; the selected
        # option takes Grafana's primary-button blue.
        ".toolbar{display:flex;flex-wrap:wrap;align-items:center;gap:8px;"
        "margin:0 0 10px}"
        ".toolbar .tl{color:#8e9197;font:500 12px Inter,Helvetica,Arial,sans-serif;"
        "margin-left:8px}.toolbar .tl:first-child{margin-left:0}"
        ".seg{display:inline-flex}"
        ".btn{display:inline-block;height:24px;padding:0 8px;"
        "box-sizing:border-box;border:1px solid rgba(204,204,220,.3);"
        "background:transparent;color:#ccccdc;text-decoration:none;"
        "font:500 12px/22px Inter,Helvetica,Arial,sans-serif;white-space:nowrap}"
        ".seg .btn+.btn{margin-left:-1px}"
        ".seg .btn:first-child{border-radius:2px 0 0 2px}"
        ".seg .btn:last-child{border-radius:0 2px 2px 0}"
        "a.btn:hover{background:rgba(204,204,220,.08);"
        "border-color:rgba(153,153,165,.3);text-decoration:none}"
        ".btn.on{position:relative;z-index:1;background:#3d71d9;color:#fff;"
        "border-color:#3d71d9}"
        ".done{color:#8e9197}"
        ".pending{margin:0 0 10px;padding:6px 10px;border-radius:4px;"
        "background:rgba(255,138,128,.12);color:#ff8a80;font-weight:600}"
        ".live{color:#73bf69;animation:livepulse 2s ease-in-out infinite}"
        ".live .dot{display:inline-block;animation:livedot 1s ease-in-out infinite}"
        "@keyframes livepulse{50%{opacity:.55}}"
        "@keyframes livedot{50%{opacity:.2;transform:scale(.7)}}"
        "@media (prefers-reduced-motion:reduce){.live,.live .dot{animation:none}}"
        "</style></head><body>",
    ]
    if query is not None:
        # Outside #runbody: the live refresh swaps that, not what is being typed.
        out.append(
            "<div class='search'><input id='q' type='search' autocomplete='off' "
            "placeholder='Search: model, test name or error' aria-label='Search tests'"
            f" value=\"{esc(q)}\"><span id='qn' class='meta' role='status'></span>"
            "</div>"
        )
    truncated = bool(limit) and total > limit
    out.append(
        f"<div id='runbody' data-live='{1 if live else 0}' "
        f"data-truncated='{1 if truncated else 0}'>"
    )
    tail = (
        "</div>"
        + _RUN_ERROR_TOGGLE_JS
        + _RUN_FOCUS_JS
        + _RUN_SEARCH_JS
        + _RUN_LIVE_POLL_JS
        + "</body></html>"
    )
    tempo_link = (
        f" <a target='_parent' href=\"/explore?schemaVersion=1&orgId=1&"
        f"panes=%7B%22jg%22:%7B%22datasource%22:%22tempo%22,%22queries%22:"
        f"%5B%7B%22query%22:%22%7B%20resource.transformers.test.run.id%3D"
        f"%5C%22{esc(run_id)}%5C%22%20%7D%22,%22queryType%22:%22traceql%22,"
        f'%22refId%22:%22A%22%7D%5D%7D%7D">Search this run in Tempo ↗</a>'
        if run_id
        else ""
    )
    # The run id opens the Grafana run page (in the parent frame, like the
    # per-test links).
    run_link = (
        f"<a target='_parent' href=\"/d/pytest-observability-by-run/"
        f'pytest-observability-run?orgId=1&var-run_id={quote(run_id, safe="")}">'
        f"<code>{esc(run_id)}</code></a>"
    )
    # The run's state, next to its id: live while GitHub reports it in flight,
    # finished once it is not and it has recorded tests. With no tests there is
    # nothing to call finished (a run that has not sent its first trace yet
    # reads the same), so it says nothing.
    if live:
        live_note = (
            "<span class='live'><span class='dot'>●</span> live, "
            "updates every 30s</span> · "
        )
    elif job_rows:
        live_note = "<span class='done'>✓ finished</span> · "
    else:
        live_note = ""
    if query is not None:
        out.append(
            _render_run_toolbar(
                query,
                "ERROR" if status == "ERROR" else ".+",
                group if grouped else "none",
            )
        )

    if live_counts is not None and live_counts.tests:
        known_failures = sum(
            1 for r in job_rows if str(r.get("status_code", "")) == "ERROR"
        )
        missing = live_counts.failures - known_failures
        if missing > 0 and live_counts.recent:
            out.append(
                "<p class='pending'>⚠ "
                f"{_plural(missing, 'failing test')} reported by the live stream "
                "that this list does not have yet — details arriving "
                f"({len(job_rows):,} of {live_counts.tests:,} tests in so far)</p>"
            )
        elif missing > 0:
            out.append(
                "<p class='pending stale'>⚠ "
                f"{_plural(missing, 'failing test')} counted by the live stream "
                "missing from this list: its traces reached the exporter "
                f"incomplete ({len(job_rows):,} of {live_counts.tests:,} tests)</p>"
            )

    if not rows:
        if q and unsearched:
            msg = (
                f"No test matches <b>{esc(q)}</b> among {unsearched:,}. "
                "Clear the search and press Enter to list them all."
            )
        elif status_active and job_rows:
            # Tests ran, but the Show filter hid them all (e.g. Failing on a
            # green job). Point the user at the filter rather than implying the
            # run has no data.
            where = "" if query is None else " above"
            msg = (
                f"No <b>{show_label}</b> tests in this view — "
                f"{len(job_rows):,} test{'s' if len(job_rows) != 1 else ''} ran. "
                f"Set <b>Show</b> to <b>All</b>{where} to list them."
            )
        elif job:
            msg = (
                f"No tests recorded for job <code>{esc(job)}</code> in this run."
                + tempo_link
            )
        else:
            msg = (
                "No tests found for this run in the exporter's recent window."
                + tempo_link
            )
        # Same live marker and run link as the populated views: an in-flight
        # run with no failures (yet) is exactly when "live" matters most.
        run_note = f" · {live_note}run {run_link}" if run_id else ""
        out.append(f"<p class='meta'>{msg}{run_note}</p>")
        out.append(tail)
        return "".join(out)

    if grouped:
        groups = _render_run_groups(rows, run_id, group, limit, focus_row)
        out.append(
            f"<p class='meta'>{_plural(total, 'test')} in "
            f"{_plural(len(groups), 'group')}, largest first · {live_note}"
            f"run {run_link}</p>"
        )
        out.extend(groups)
        out.append(tail)
        return "".join(out)

    suffix = f" (showing top {top})" if total > top else ""
    out.append(
        f"<p class='meta'>{total} test{'s' if total != 1 else ''}{suffix} · "
        f"{live_note}"
        f"run {run_link}</p>"
    )
    out.append(_RUN_TABLE_HEAD)
    out.extend(_run_row_html(row, run_id, row is focus_row) for row in shown)
    out.append("</tbody></table>" + tail)
    return "".join(out)


RERUN_GITHUB_CACHE_SECONDS = 30.0
_rerun_github_cache: dict[str, tuple[float, object]] = {}
_rerun_github_cache_lock = threading.Lock()


class GitHubRateLimited(Exception):
    """GitHub refused a read because the token's core budget is spent."""

    def __init__(self, reset: float | None) -> None:
        super().__init__("GitHub API rate limit exceeded")
        self.reset = reset


def _rerun_github_api(
    path: str, *, fresh: bool = False, timeout: float = 5.0
) -> object:
    """GET under the rerun repository's REST root, with the exporter's token.

    Cached for RERUN_GITHUB_CACHE_SECONDS: a picker open costs 10-25 reads on a
    token whose budget is shared. ``fresh`` skips the cache but still refills it,
    so the reload after a ``stale`` answer sees what the action saw."""
    now = time.monotonic()
    if not fresh:
        with _rerun_github_cache_lock:
            cached = _rerun_github_cache.get(path)
        if cached is not None and now - cached[0] < RERUN_GITHUB_CACHE_SECONDS:
            return cached[1]
    try:
        payload = _github_api_get(
            f"https://api.github.com/repos/{rerun_failed.REPOSITORY}/{path}",
            timeout=timeout,
        )
    except HTTPError as error:
        headers = error.headers
        if error.code in (403, 429) and headers.get("X-RateLimit-Remaining") == "0":
            try:
                reset = float(headers.get("X-RateLimit-Reset"))
            except (TypeError, ValueError):
                reset = None
            raise GitHubRateLimited(reset) from error
        raise
    with _rerun_github_cache_lock:
        if len(_rerun_github_cache) > 512:
            for key in [
                k
                for k, (at, _) in _rerun_github_cache.items()
                if now - at >= RERUN_GITHUB_CACHE_SECONDS
            ]:
                del _rerun_github_cache[key]
        _rerun_github_cache[path] = (now, payload)
    return payload


def _rerun_source_error(error: Exception) -> tuple[int, dict]:
    """The reply for a snapshot that could not be built, logged once here."""
    print(
        f"[pytest-trace-exporter] rerun-failed snapshot failed: "
        f"{type(error).__name__}: {error}",
        file=sys.stderr,
        flush=True,
    )
    if isinstance(error, GitHubRateLimited):
        body: dict = {"status": "github_rate_limited"}
        if error.reset is not None:
            body["retry_after"] = max(0, int(error.reset - time.time()))
        return 503, body
    return 503, {"status": "source_unavailable"}


def _slack_failure(trace_id: str, nodeid: str | None) -> dict | None:
    trace = get_trace(trace_id)
    if trace is None or trace_repository(trace) != rerun_failed.REPOSITORY:
        return None
    failures = extract_failure_details(trace, nodeid or "")
    if len(failures) != 1:
        raise ValueError(
            "Use a link to one failing test, including test_nodeid, or paste its traceback."
        )
    return {**failures[0], "nodeid": failures[0]["test_nodeid"]}


def submit_rerun(body: dict, login: str, reply, snapshot=None) -> None:
    """Shared authorized rerun path; Slack refuses cancellation of active runs."""
    snapshot = snapshot or (
        lambda pr, api: MetricsHandler._rerun_snapshot(None, pr, api)
    )
    pr = str(body["pr"])
    version = body.get("version")
    idempotency_key = body["idempotency_key"]
    confirmed = body.get("confirm_active") or []
    try:
        db = rerun_actions.store()
        existing = db.by_idempotency_key(idempotency_key)
        if existing is not None:
            if existing["actor"] != login or existing["pr"] != pr:
                reply(409, {"status": "invalid"})
            else:
                reply(
                    200,
                    {
                        "status": "accepted",
                        "action": rerun_actions.public_view(existing),
                    },
                )
            return
        if not rerun_actions.can_write(rerun_actions.default_serge(), login):
            reply(403, {"status": "no_write_access"})
            return
        hour_ago = time.time() - 3600
        if (
            db.count_since("actor", login, hour_ago)
            >= rerun_actions.MAX_ACTIONS_PER_HOUR
            or db.count_since("pr", pr, hour_ago) >= rerun_actions.MAX_ACTIONS_PER_HOUR
        ):
            reply(429, {"status": "rate_limited"})
            return
        snap = snapshot(pr, lambda path: _rerun_github_api(path, fresh=True))
    except Exception as error:
        reply(*_rerun_source_error(error))
        return
    if snap["pr_state"] != "open":
        reply(409, {"status": "pr_not_open", "detail": "The PR is not open."})
        return
    if version is not None and snap["version"] != version:
        reply(409, {"status": "stale"})
        return
    try:
        lanes = rerun_failed.plan(snap, body.get("keys"))
    except rerun_failed.SelectionError as error:
        reply(422, {"status": error.code, "detail": str(error)})
        return
    if "gpu" in lanes and db.live_gpu_actions() >= rerun_actions.MAX_LIVE_GPU_ACTIONS:
        reply(429, {"status": "gpu_busy"})
        return
    # Cancel only what the person saw and confirmed; a run that appeared
    # since needs a fresh confirmation.
    active = [
        {**run, "lane": lane}
        for lane, data in sorted(lanes.items())
        for run in data["active_runs"]
    ]
    if not {run["run_id"] for run in active} <= set(confirmed):
        reply(409, {"status": "confirm", "active_runs": active})
        return
    record = rerun_actions.new_record(
        pr=pr,
        actor=login,
        idempotency_key=idempotency_key,
        snap=snap,
        lanes=lanes,
    )
    try:
        record, _ = db.create(record)
    except rerun_actions.Busy:
        latest = db.latest_for_pr(pr)
        reply(
            409,
            {
                "status": "busy",
                "action": rerun_actions.public_view(latest) if latest else None,
            },
        )
        return
    rerun_actions.start(record["id"])
    reply(202, {"status": "accepted", "action": rerun_actions.public_view(record)})


class MetricsHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        self._request_started = time.monotonic()
        self._request_route = "notfound"
        self._request_cache = "none"
        if slack_bot.handle(
            self,
            _latest_pr_run_summary,
            lambda operation, pr, actor, command_id: slack_commands.execute(
                operation,
                pr,
                actor,
                command_id,
                summary=_pr_run_summary_cached,
                github=_rerun_github_api,
                submit_rerun=submit_rerun,
                dashboard=os.getenv("TCI_SLACK_PUBLIC_URL", "").rstrip("/"),
                serge=os.getenv("TCI_SLACK_SERGE_PUBLIC_URL", "").rstrip("/"),
            ),
            investigation=lambda owner, user, actor, command_id, evidence: (
                slack_investigations.begin(
                    owner,
                    user,
                    actor,
                    command_id,
                    evidence,
                    _slack_failure,
                )
            ),
        ):
            return
        if slack_accounts.handle(self, "POST"):
            return
        if dashboard_auth.handle(self, "POST"):
            return
        if mic_jobs.handle(self, "POST"):
            return
        if agent_work.handle(self, "POST"):
            return
        if benchmark_bisect.handle(self, "POST"):
            return
        path = urlparse(self.path).path
        if path not in (
            "/serge-actions/fix-it",
            "/serge-actions/wdyt",
            "/serge-actions/wdyt/cache",
            "/serge-actions/wdyt/cost",
            "/serge-actions/who-can-help",
            "/serge-actions/new-issue/draft",
            "/serge-actions/new-issue/publish",
            "/serge-actions/new-issue/release",
            "/serge-actions/new-issue/reopen",
            "/serge-actions/new-issue/agent",
            "/serge-actions/new-issue/stop",
            "/serge-actions/work/give-up",
            "/serge-actions/work/pick-up",
            "/project-health/packets",
            "/rerun-failed",
        ):
            self._send(404, JSON_CONTENT_TYPE, b'{"error":"not found"}')
            return
        self._request_route = path
        if path == "/serge-actions/fix-it":
            self._serve_fix_it()
        elif path == "/rerun-failed":
            self._serve_rerun_failed_action()
        elif path == "/project-health/packets":
            self._serve_packet_keys()
        elif path == "/serge-actions/wdyt/cache":
            self._serve_wdyt_cache_clear()
        elif path == "/serge-actions/wdyt/cost":
            self._serve_wdyt_cost(parse_qs(urlparse(self.path).query))
        elif path == "/serge-actions/who-can-help":
            if parse_qs(urlparse(self.path).query).get("kind") == ["slow"]:
                self._serve_slow_who_can_help()
            else:
                self._serve_who_can_help()
        elif path == "/serge-actions/new-issue/draft":
            self._serve_new_issue_draft()
        elif path == "/serge-actions/new-issue/publish":
            self._serve_new_issue_publish()
        elif path == "/serge-actions/new-issue/release":
            self._serve_new_issue_release()
        elif path == "/serge-actions/new-issue/reopen":
            self._serve_new_issue_reopen()
        elif path == "/serge-actions/new-issue/agent":
            self._serve_new_issue_agent()
        elif path == "/serge-actions/new-issue/stop":
            self._serve_new_issue_stop()
        elif path == "/serge-actions/work/give-up":
            self._serve_work_give_up()
        elif path == "/serge-actions/work/pick-up":
            self._serve_work_pick_up()
        elif parse_qs(urlparse(self.path).query).get("kind") == ["slow"]:
            self._serve_slow_wdyt()
        else:
            self._serve_wdyt()

    def _serve_fix_it(self) -> None:
        if not self._action_allowed():
            return
        login = self._action_user()
        if not login:
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length)) if 0 < length <= 8192 else None
            if not isinstance(body, dict):
                raise ValueError
            trace_id, nodeid, key = (
                body.get("trace_id"),
                body.get("test_nodeid"),
                body.get("idempotency_key"),
            )
            if (
                not isinstance(trace_id, str)
                or not re.fullmatch(r"[a-fA-F0-9]{32}", trace_id)
                or not isinstance(nodeid, str)
                or not 1 <= len(nodeid) <= 2000
                or not isinstance(key, str)
                or not re.fullmatch(r"[A-Za-z0-9.-]{8,64}", key)
            ):
                raise ValueError
        except (ValueError, TypeError):
            self._reply_json(
                400,
                {
                    "status": "invalid",
                    "detail": "Open a failing test with its trace and test ID first.",
                },
            )
            return
        if not os.getenv("TCI_SLACK_BOT_TOKEN"):
            self._reply_json(
                503,
                {
                    "status": "disabled",
                    "detail": "Slack investigations are not configured yet.",
                },
            )
            return
        try:
            identity = dashboard_auth.identity(self.headers)
            owners = slack_accounts.owners_for(
                login, identity["user_id"] if identity else None
            )
            if len(owners) != 1:
                self._reply_json(
                    409,
                    {
                        "status": "slack_account_not_linked",
                        "detail": "Send `connect` to @askserge in Slack and link your GitHub account, then retry.",
                    },
                )
                return
            owner = owners[0]
            team, user = owner.split(":")
            evidence = (
                os.getenv("TCI_SLACK_PUBLIC_URL", "").rstrip("/")
                + "/test?"
                + urlencode({"trace_id": trace_id, "test_nodeid": nodeid})
            )
            fields = {
                "team_id": [team],
                "user_id": [user],
                "text": ["look at the traceback: " + evidence],
            }
            raw = json.dumps(
                {
                    "source": "dashboard",
                    "owner": owner,
                    "key": key,
                    "trace": trace_id,
                    "nodeid": nodeid,
                },
                sort_keys=True,
            ).encode()
            reply = slack_commands.queue(
                fields,
                raw,
                lambda operation, argument, actor, command_id: (
                    slack_investigations.begin(
                        owner, user, actor, command_id, argument, _slack_failure
                    )
                ),
                notify=lambda message: slack_investigations.reply(
                    owner, hashlib.sha256(raw).hexdigest()[:24], user, message
                ),
            )
        except Exception:
            self._reply_json(
                503,
                {
                    "status": "unavailable",
                    "detail": "Could not queue the investigation. Try again shortly.",
                },
            )
            return
        if reply == "The bot is busy. Try again shortly.":
            self._reply_json(429, {"status": "busy", "detail": reply})
            return
        self._reply_json(
            202,
            {
                "status": "accepted",
                "detail": reply + " Follow @askserge in your Slack DMs.",
            },
        )

    def _reply_json(self, status: int, body: dict) -> None:
        self._send(
            status,
            JSON_CONTENT_TYPE,
            json.dumps(body).encode(),
            cache_control="no-store",
        )

    def _stream_action(
        self, run: Callable[[Callable[[dict], None]], dict], initial_step: str
    ) -> None:
        """Stream real action steps and finish with one result event."""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.close_connection = True
        sent = 0

        def emit(event: dict) -> None:
            nonlocal sent
            line = (json.dumps(event) + "\n").encode()
            try:
                self.wfile.write(line)
                self.wfile.flush()
                sent += len(line)
            except OSError:
                pass

        emit({"event": "step", "text": initial_step})
        try:
            result = run(emit)
        except Exception as error:  # the dialog still gets an answer
            llm.log_failure("serge-action", self.path, error)
            result = {"status": "unavailable"}
        emit({"event": "done", **result})
        self._observe_response(200, sent)

    def _action_allowed(self) -> bool:
        """CSRF gate for Serge action POSTs, replying 403 when it fails: a
        cross-site page can neither set the custom header without a preflight
        nor pass the Origin check, and Grafana's cookie is SameSite=Lax."""
        origin = self.headers.get("Origin", "")
        host = self.headers.get("Host", "")
        if self.headers.get("X-TCI-Action") == "1" and (
            not origin or urlparse(origin).netloc == host
        ):
            return True
        self._reply_json(403, {"status": "forbidden"})
        return False

    def _action_user(self) -> str | None:
        """The dashboard-owned GitHub identity; browser actions reject CLI tokens."""
        login = dashboard_auth.browser_login(self.headers)
        if not login:
            self._reply_json(401, {"status": "unauthorized"})
        return login

    def _serve_wdyt_cache_clear(self) -> None:
        if self._action_allowed() and self._action_user():
            self._reply_json(200, {"status": "ok", "cleared": wdyt.clear_cache()})

    def _serve_wdyt_cost(self, params: dict[str, list[str]]) -> None:
        session_id = (params.get("session_id") or [""])[0]
        if not re.fullmatch(r"[0-9a-f-]{36}", session_id):
            self._reply_json(400, {"status": "invalid"})
        elif self._action_allowed() and self._action_user():
            self._reply_json(200, wdyt.fetch_cost(session_id))

    def _serve_who_can_help(self) -> None:
        if not self._action_allowed():
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if not 0 < length <= 8192:
            self._reply_json(400, {"status": "invalid"})
            return
        try:
            body = json.loads(self.rfile.read(length))
        except ValueError:
            body = None
        if not isinstance(body, dict):
            self._reply_json(400, {"status": "invalid"})
            return
        trace_id = normalize_trace_id(str(body.get("trace_id") or ""))
        nodeid = str(body.get("test_nodeid") or "").strip()
        if (
            not re.fullmatch(r"[0-9a-fA-F]{32}", trace_id)
            or not re.fullmatch(
                r"tests/[\w./-]+\.py(?:::[^\x00-\x1f]{1,1800})?", nodeid
            )
            or ".." in nodeid.split("::", 1)[0].split("/")
        ):
            self._reply_json(400, {"status": "invalid"})
            return
        login = self._action_user()
        if not login:
            return
        trace = get_trace(trace_id)
        if not trace or trace_repository(trace) != related_issues.REPOSITORY:
            self._reply_json(404, {"status": "invalid"})
            return
        details = extract_failure_details(trace, nodeid)
        self._stream_action(
            lambda emit: who_can_help.suggest(
                login,
                trace_id,
                nodeid,
                details,
                github_get=_github_api_get,
                emit=emit,
                fix=_probable_fix_for(nodeid, emit),
            ),
            "Reading the selected failure",
        )

    def _serve_new_issue_draft(self) -> None:
        if not self._action_allowed():
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            # A packet carries up to new_issue.PACKET_LIMIT tests.
            body = json.loads(self.rfile.read(length)) if 0 < length <= 32768 else None
        except (ValueError, TypeError):
            body = None
        if not isinstance(body, dict):
            self._reply_json(400, {"status": "invalid"})
            return
        # Work on it (Project health): related threads instead of people, plus
        # Serge's WDYT? answer in the draft.
        work = body.get("work") is True
        if "packet" in body:
            self._serve_packet_draft(body.get("packet"))
            return
        if body.get("kind") == "slow":
            self._serve_slow_issue_draft(body, work)
            return
        trace_id = normalize_trace_id(str(body.get("trace_id") or ""))
        nodeid = str(body.get("test_nodeid") or "").strip()
        if (
            not re.fullmatch(r"[0-9a-fA-F]{32}", trace_id)
            or not re.fullmatch(
                r"tests/[\w./-]+\.py(?:::[^\x00-\x1f]{1,1800})?", nodeid
            )
            or ".." in nodeid.split("::", 1)[0].split("/")
        ):
            self._reply_json(400, {"status": "invalid"})
            return
        login = self._action_user()
        if not login:
            return
        trace = get_trace(trace_id)
        if not trace or trace_repository(trace) != related_issues.REPOSITORY:
            self._reply_json(404, {"status": "invalid"})
            return
        details = extract_failure_details(trace, nodeid)
        if not details:
            self._reply_json(404, {"status": "invalid"})
            return
        # One issue per test: whoever starts the draft holds the test until
        # they publish or close it; everyone else is told who has it.
        reservation = claims.store().reserve(nodeid, login)
        if reservation["status"] != "ok":
            self._reply_json(409, reservation)
            return
        environment = issue_environment(trace, nodeid)

        def draft(emit: Callable[[dict], None]) -> dict:
            result = new_issue.prepare(
                login,
                trace_id,
                nodeid,
                details,
                _github_api_get,
                emit=emit,
                environment=environment,
                fix=_probable_fix_for(nodeid, emit),
                work=work,
            )
            if result.get("status") == "ok":
                _remember_draft(result["draft_id"], nodeid)
            else:
                claims.store().release(nodeid, login)
            return _with_my_work(result, nodeid, login)

        self._stream_action(draft, "Reading the selected failure")

    def _serve_packet_keys(self) -> None:
        """Each test's message key (project_health.message_key), for the Work
        on all buckets of one open group. One trace read serves every test of
        that run; at most PACKET_KEY_TRACES are read per request, and a test
        whose trace is not read has no key (it buckets by error type alone)."""
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length)) if 0 < length <= 65536 else None
        except (ValueError, TypeError):
            body = None
        tests = body.get("tests") if isinstance(body, dict) else None
        if not isinstance(tests, list) or len(tests) > 400:
            self._reply_json(400, {"status": "invalid"})
            return
        wanted: dict[str, set[str]] = {}
        keys: dict[str, str] = {}
        for test in tests:
            trace_id = normalize_trace_id(str((test or {}).get("trace_id") or ""))
            nodeid = str((test or {}).get("test_nodeid") or "")
            if not re.fullmatch(r"[0-9a-fA-F]{32}", trace_id) or not nodeid:
                continue
            with _packet_keys_lock:
                cached = _packet_keys.get((trace_id, nodeid))
            if cached is not None:
                keys[nodeid] = cached
            else:
                wanted.setdefault(trace_id, set()).add(nodeid)
        for trace_id in list(wanted)[:PACKET_KEY_TRACES]:
            try:
                trace = get_trace(trace_id)
            except Exception:
                trace = None
            if not trace or trace_repository(trace) != related_issues.REPOSITORY:
                continue
            found = {}
            for detail in extract_failure_details(trace):
                nodeid = detail.get("test_nodeid", "")
                if nodeid in wanted[trace_id] and nodeid not in found:
                    found[nodeid] = project_health.message_key(
                        detail.get("exception_message", "")
                    )
            with _packet_keys_lock:
                for nodeid, key in found.items():
                    _packet_keys[(trace_id, nodeid)] = key
                    _packet_keys.move_to_end((trace_id, nodeid))
                while len(_packet_keys) > 8192:
                    _packet_keys.popitem(last=False)
            keys.update(found)
        self._reply_json(200, {"status": "ok", "keys": keys})

    def _serve_packet_draft(self, packet: object) -> None:
        """Work on it for several tests (Project health): one group, one error.

        Reserves every test it can; a test someone else already has is left
        out, not a reason to refuse. The draft is built from the first one.
        """
        tests = packet.get("tests") if isinstance(packet, dict) else None
        if not isinstance(tests, list) or not 2 <= len(tests) <= new_issue.PACKET_LIMIT:
            self._reply_json(400, {"status": "invalid"})
            return
        pairs: list[tuple[str, str]] = []
        for test in tests:
            trace_id = normalize_trace_id(str((test or {}).get("trace_id") or ""))
            nodeid = str((test or {}).get("test_nodeid") or "").strip()
            if (
                not re.fullmatch(r"[0-9a-fA-F]{32}", trace_id)
                or not re.fullmatch(
                    r"tests/[\w./-]+\.py(?:::[^\x00-\x1f]{1,1800})?", nodeid
                )
                or ".." in nodeid.split("::", 1)[0].split("/")
                or nodeid in (pair[1] for pair in pairs)
            ):
                self._reply_json(400, {"status": "invalid"})
                return
            pairs.append((trace_id, nodeid))
        signal = re.sub(r"\s+", " ", str(packet.get("signal") or "")).strip()[:200]
        group = re.sub(r"\s+", " ", str(packet.get("group") or "")).strip()[:200]
        if not signal or not group:
            self._reply_json(400, {"status": "invalid"})
            return
        login = self._action_user()
        if not login:
            return
        store = claims.store()
        held, refused = [], None
        for pair in pairs:
            reservation = store.reserve(pair[1], login)
            if reservation["status"] == "ok":
                held.append(pair)
            elif refused is None:
                refused = reservation
        if not held:
            self._reply_json(409, refused)
            return

        def release_all() -> None:
            for _trace, nodeid in held:
                store.release(nodeid, login)

        trace_id, nodeid = held[0]
        trace = get_trace(trace_id)
        details = (
            extract_failure_details(trace, nodeid)
            if trace and trace_repository(trace) == related_issues.REPOSITORY
            else []
        )
        if not details:
            release_all()
            self._reply_json(404, {"status": "invalid"})
            return
        environment = issue_environment(trace, nodeid)

        def draft(emit: Callable[[dict], None]) -> dict:
            if len(held) < len(pairs):
                emit(
                    {
                        "event": "step",
                        "text": f"Left out {len(pairs) - len(held)} tests someone else has",
                    }
                )
            fix = _probable_fix_for(nodeid, emit)
            # The column's lookup per test; the first few are enough for Related.
            fixes = [_probable_fix_for(other) for _trace, other in held[1:10]]
            result = new_issue.prepare(
                login,
                trace_id,
                nodeid,
                details,
                _github_api_get,
                emit=emit,
                environment=environment,
                fix=fix,
                packet={
                    "signal": signal,
                    "group": group,
                    "tests": held,
                    "fixes": [item for item in fixes if item],
                },
            )
            if result.get("status") == "ok":
                _remember_draft(result["draft_id"], [test for _trace, test in held])
            else:
                release_all()
            return _with_my_work(result, nodeid, login)

        self._stream_action(
            draft, f"Reading {len(held)} failing tests ({signal} in {group})"
        )

    @staticmethod
    def _slow_target(body: dict) -> tuple | None:
        """(nodeid, job, runner, durations, first_day) of a Slow row, or None."""
        nodeid = str(body.get("test_nodeid") or "").strip()
        job = str(body.get("job") or "")
        runner = str(body.get("runner") or "")
        first_day = str(body.get("first_day") or "")
        durations = body.get("durations")
        if (
            not re.fullmatch(r"tests/[\w./-]+\.py(?:::[^\x00-\x1f]{1,1800})?", nodeid)
            or ".." in nodeid.split("::", 1)[0].split("/")
            or not re.fullmatch(r"[\w.-]{1,100}", job)
            or runner not in ("GPU", "CPU")
            or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", first_day)
            or not isinstance(durations, list)
            or not 1 <= len(durations) <= 31
            or not all(
                value is None
                or (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and 0 <= value < 10**6
                )
                for value in durations
            )
            or all(value is None for value in durations)
        ):
            return None
        return nodeid, job, runner, durations, first_day

    def _read_slow_body(self) -> tuple | None:
        """Parse a slow action's body; None after replying 403/400."""
        if not self._action_allowed():
            return None
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length)) if 0 < length <= 8192 else None
        except (ValueError, TypeError):
            body = None
        target = self._slow_target(body) if isinstance(body, dict) else None
        if target is None:
            self._reply_json(400, {"status": "invalid"})
        return target

    def _serve_slow_issue_draft(self, body: dict, work: bool = False) -> None:
        """New issue for a slow test (Project health): timings, no trace."""
        target = self._slow_target(body)
        if target is None:
            self._reply_json(400, {"status": "invalid"})
            return
        nodeid, job, runner, durations, first_day = target
        login = self._action_user()
        if not login:
            return
        reservation = claims.store().reserve(nodeid, login)
        if reservation["status"] != "ok":
            self._reply_json(409, reservation)
            return

        def draft(emit: Callable[[dict], None]) -> dict:
            take = None
            if work:
                # Through _in_parallel for its keepalives: the answer can take
                # longer than the load balancer's idle timeout.
                (answer,) = new_issue._in_parallel(
                    [
                        (
                            new_issue.TAKE_STEP,
                            lambda: wdyt.answer(
                                login,
                                "slow",
                                nodeid,
                                lambda _emit: _slow_wdyt_prompt(
                                    target, lambda event: None
                                ),
                                system=wdyt.SLOW_SYSTEM_PROMPT,
                            ),
                        )
                    ],
                    emit,
                )
                take = (
                    answer.get("answer", "")
                    if isinstance(answer, dict) and answer.get("status") == "ok"
                    else ""
                )
            emit({"event": "step", "text": "Drafting the issue from the timings"})
            result = new_issue.slow_draft(
                login,
                nodeid,
                job,
                runner,
                durations,
                first_day,
                _probable_fix_for(nodeid, emit),
                take,
            )
            _remember_draft(result["draft_id"], nodeid)
            return _with_my_work(result, nodeid, login)

        self._stream_action(draft, "Reading the test's timings on main")

    def _serve_slow_who_can_help(self) -> None:
        """Who can help for a slow test: people around the test method itself."""
        target = self._read_slow_body()
        if target is None:
            return
        login = self._action_user()
        if not login:
            return
        nodeid = target[0]
        self._stream_action(
            lambda emit: who_can_help.suggest(
                login,
                "slow",
                nodeid,
                [],
                github_get=_github_api_get,
                emit=emit,
                fix=_probable_fix_for(nodeid, emit),
            ),
            "Reading the slow test",
        )

    def _serve_slow_wdyt(self) -> None:
        """WDYT? for a slow test: the test's source and timings, a slow prompt."""
        target = self._read_slow_body()
        if target is None:
            return
        login = self._action_user()
        if not login:
            return
        nodeid = target[0]
        self._stream_action(
            lambda emit: wdyt.answer(
                login,
                "slow",
                nodeid,
                lambda emit: _slow_wdyt_prompt(target, emit),
                emit,
                wdyt.SLOW_SYSTEM_PROMPT,
            ),
            "Reading the slow test",
        )

    def _serve_new_issue_publish(self) -> None:
        if not self._action_allowed():
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length)) if 0 < length <= 35000 else None
        except (ValueError, TypeError):
            body = None
        if not isinstance(body, dict):
            self._reply_json(400, {"status": "invalid"})
            return
        login = self._action_user()
        if not login:
            return
        if any(
            not isinstance(body.get(key), str) for key in ("draft_id", "title", "body")
        ):
            self._reply_json(400, {"status": "invalid"})
            return
        nodeids = _draft_tests(body["draft_id"])
        for nodeid in nodeids:
            # The reservation may have lapsed and been taken while the draft sat open.
            reservation = claims.store().reserve(nodeid, login)
            if reservation["status"] != "ok":
                self._reply_json(409, reservation)
                return
        text = body["body"].rstrip()
        if claim_line(login) not in text:
            text = f"{text}\n\n{claim_line(login)}"
        result = new_issue.publish(
            login, body["draft_id"], body["title"], text, _github_create_issue
        )
        if result.get("status") == "ok" and isinstance(result.get("number"), int):
            url = str(result.get("url") or "")
            for nodeid in nodeids:
                claims.store().confirm(nodeid, login, result["number"], url)
                # Who is on it is the dashboard's record, not GitHub's assignees.
                claims.store().start(nodeid, login, "issue", result["number"], url)
        self._reply_json(200, result)

    def _read_draft_body(self, limit: int) -> tuple[dict, str] | None:
        """(body, login) of a request about one of the caller's drafts, or None
        after replying."""
        if not self._action_allowed():
            return None
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length)) if 0 < length <= limit else None
        except (ValueError, TypeError):
            body = None
        if not isinstance(body, dict) or not isinstance(body.get("draft_id"), str):
            self._reply_json(400, {"status": "invalid"})
            return None
        login = self._action_user()
        if not login:
            return None
        return body, login

    def _serve_new_issue_agent(self) -> None:
        """Coding agent: work on the draft's tests with one's own agent. No
        issue; the dashboard records who is on them and hands back a prompt."""
        read = self._read_draft_body(35000)
        if read is None:
            return
        body, login = read
        title, text = body.get("title"), body.get("body")
        nodeids = _draft_tests(body["draft_id"])
        if (
            not isinstance(title, str)
            or not isinstance(text, str)
            or not text.strip()
            or not nodeids
            or not new_issue.owns(login, body["draft_id"])
        ):
            self._reply_json(400, {"status": "invalid"})
            return
        store = claims.store()
        for nodeid in nodeids:
            # The reservation may have lapsed and been taken while the draft sat open.
            reservation = store.reserve(nodeid, login)
            if reservation["status"] != "ok":
                self._reply_json(409, reservation)
                return
        for nodeid in nodeids:
            store.start(nodeid, login, "agent")
        self._reply_json(
            200, {"status": "ok", "prompt": new_issue.agent_prompt(title, text)}
        )

    def _serve_new_issue_stop(self) -> None:
        """Stop working on the draft's tests: they are free for others again."""
        read = self._read_draft_body(1024)
        if read is None:
            return
        body, login = read
        for nodeid in _draft_tests(body["draft_id"]):
            claims.store().stop(nodeid, login)
        self._reply_json(200, {"status": "ok"})

    def _serve_new_issue_release(self) -> None:
        """Closing a draft without publishing frees the test for others."""
        if not self._action_allowed():
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length)) if 0 < length <= 1024 else None
        except (ValueError, TypeError):
            body = None
        if not isinstance(body, dict) or not isinstance(body.get("draft_id"), str):
            self._reply_json(400, {"status": "invalid"})
            return
        login = self._action_user()
        if not login:
            return
        for nodeid in _draft_tests(body["draft_id"]):
            claims.store().release(nodeid, login)
        self._reply_json(200, {"status": "ok"})

    def _read_work_tests(self) -> tuple[list[str], str] | None:
        """(node ids, login) of a Fix failures Give up / Pick up, or None after
        replying: one test, or a batch's (up to new_issue.PACKET_LIMIT)."""
        if not self._action_allowed():
            return None
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length)) if 0 < length <= 131072 else None
        except (ValueError, TypeError):
            body = None
        nodeids = body.get("test_nodeids") if isinstance(body, dict) else None
        if (
            not isinstance(nodeids, list)
            or not 1 <= len(nodeids) <= new_issue.PACKET_LIMIT
            or not all(
                isinstance(nodeid, str) and 0 < len(nodeid) <= 2000
                for nodeid in nodeids
            )
        ):
            self._reply_json(400, {"status": "invalid"})
            return None
        login = self._action_user()
        if not login:
            return None
        return nodeids, login

    def _serve_work_give_up(self) -> None:
        """Give up: the caller stops working on these tests (a row, or a batch).
        An issue stays open, with nobody on it."""
        read = self._read_work_tests()
        if read is None:
            return
        nodeids, login = read
        released = sum(claims.store().stop(nodeid, login) for nodeid in nodeids)
        self._reply_json(200, {"status": "ok", "released": released})

    def _serve_work_pick_up(self) -> None:
        """Pick up a test whose issue is open and that nobody works on."""
        read = self._read_work_tests()
        if read is None:
            return
        nodeids, login = read
        if len(nodeids) != 1:
            self._reply_json(400, {"status": "invalid"})
            return
        taken = claims.store().pick_up(nodeids[0], login)
        status = {"ok": 200, "invalid": 400}.get(taken["status"], 409)
        self._reply_json(status, taken)

    def _serve_new_issue_reopen(self) -> None:
        """Reopen a test's closed issue instead of opening a second one; the
        person who reopens it becomes the one on it."""
        if not self._action_allowed():
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length)) if 0 < length <= 2048 else None
        except (ValueError, TypeError):
            body = None
        nodeid = body.get("test_nodeid") if isinstance(body, dict) else None
        if not isinstance(nodeid, str) or not 0 < len(nodeid) <= 1000:
            self._reply_json(400, {"status": "invalid"})
            return
        login = self._action_user()
        if not login:
            return
        store = claims.store()
        taken = store.reopen(nodeid, login)
        if taken["status"] != "ok":
            self._reply_json(400 if taken["status"] == "invalid" else 409, taken)
            return
        try:
            _github_reopen_issue(taken["number"], login)
        except Exception as error:
            llm.log_failure("reopen", f"{nodeid} #{taken['number']}", error)
            store.undo_reopen(nodeid, taken["number"], taken["previous"])
            self._reply_json(200, {"status": "unavailable"})
            return
        self._reply_json(
            200, {"status": "ok", "number": taken["number"], "url": taken["url"]}
        )

    def _serve_wdyt(self) -> None:
        reply = self._reply_json
        if not self._action_allowed():
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if not 0 < length <= 8192:
            reply(400, {"status": "invalid"})
            return
        try:
            body = json.loads(self.rfile.read(length))
        except ValueError:
            body = None
        if not isinstance(body, dict):
            reply(400, {"status": "invalid"})
            return
        trace_id = normalize_trace_id(str(body.get("trace_id") or ""))
        nodeid = str(body.get("test_nodeid") or "").strip()
        if (
            not nodeid
            or len(nodeid) > 2048
            or any(ord(c) < 32 for c in nodeid)
            or not re.fullmatch(r"[0-9a-fA-F]{32}", trace_id)
        ):
            reply(400, {"status": "invalid"})
            return
        login = self._action_user()
        if not login:
            return
        labels = {
            label: str(body.get(key) or "")[:200].replace("\n", " ")
            for key, label in (
                ("status", "Status"),
                ("job", "Job"),
                ("module", "Module"),
                ("pr", "PR"),
                ("run_id", "Run"),
            )
        }

        # From here the reply is NDJSON: progress events, then one "done".
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.close_connection = True
        sent = [0]

        def emit(event: dict) -> None:
            line = (json.dumps(event) + "\n").encode()
            try:
                self.wfile.write(line)
                self.wfile.flush()
                sent[0] += len(line)
            except OSError:
                pass  # viewer left; the answer still lands in the cache

        def make_prompt(emit: Callable[[dict], None]) -> str:
            emit(
                {
                    "event": "step",
                    "text": f"Reading the failure from trace {trace_id[:8]}…",
                }
            )
            trace = get_trace(trace_id)
            if not trace or trace_repository(trace) != related_issues.REPOSITORY:
                raise ValueError("trace unavailable")
            details = extract_failure_details(trace, nodeid)
            emit(
                {
                    "event": "step",
                    "text": (
                        f"Found {details[0].get('exception_type') or 'an exception'}"
                        " and its traceback"
                        if details
                        else "No exception recorded in the trace"
                    ),
                }
            )
            emit({"event": "step", "text": "Searching related issues and PRs"})
            related = related_issues.lookup(trace_id, nodeid, lambda: details)
            count = len(related["hits"])
            emit(
                {
                    "event": "step",
                    "text": f"Found {count} related thread{'s' if count != 1 else ''}",
                }
            )
            fix = _probable_fix_for(nodeid, emit)
            return (
                wdyt.build_prompt(nodeid, labels, details, related["hits"], fix),
                related["hits"] + _fix_threads(fix),
            )

        result = wdyt.answer(login, trace_id, nodeid, make_prompt, emit)
        emit({"event": "done", **result})
        self._observe_response(200, sent[0])

    def do_GET(self) -> None:  # noqa: N802
        self._request_started = time.monotonic()
        self._request_route = "notfound"
        self._request_cache = "none"
        self.path = _normalize_trace_query(self.path)
        if slack_accounts.handle(self, "GET"):
            return
        if dashboard_auth.handle(self, "GET"):
            return
        if mic_jobs.handle(self, "GET"):
            return
        if benchmark_bisect.handle(self, "GET"):
            return
        parsed = urlparse(self.path)
        if parsed.path in {
            "/patch-view",
            "/patch-view/script.js",
            "/patch-view/pr-view.js",
            "/patch-view/data",
            "/patch-view/comments",
        }:
            self._request_route = parsed.path
            if parsed.path == "/patch-view":
                self._send(
                    200,
                    "text/html; charset=utf-8",
                    patch_view.PAGE_HTML.encode(),
                    cache_control="no-store",
                )
            elif parsed.path in {"/patch-view/script.js", "/patch-view/pr-view.js"}:
                self._send(
                    200,
                    "text/javascript; charset=utf-8",
                    (
                        patch_view.PR_VIEW_SCRIPT
                        if parsed.path == "/patch-view/pr-view.js"
                        else patch_view.SCRIPT
                    ).encode(),
                    cache_control="no-store",
                )
            else:
                params = parse_qs(parsed.query)
                repository = (params.get("repository") or ["huggingface/transformers"])[
                    0
                ]
                pr = (params.get("pr") or [""])[0]
                try:
                    if repository not in public_repositories():
                        raise ValueError(
                            "This repository is not available on this dashboard."
                        )
                    if parsed.path == "/patch-view/comments":
                        comments = patch_view.fetch_comments(
                            repository, pr, github_api_token()
                        )
                        self._send(
                            200,
                            "application/json; charset=utf-8",
                            json.dumps(comments).encode(),
                            cache_control="no-store",
                        )
                        return
                    diff = patch_view.fetch_diff(repository, pr, github_api_token())
                    self._send(
                        200,
                        "text/plain; charset=utf-8",
                        diff.encode(),
                        cache_control="no-store",
                    )
                except ValueError as exc:
                    self._send(
                        400,
                        "text/plain; charset=utf-8",
                        str(exc).encode(),
                        cache_control="no-store",
                    )
                except HTTPError as exc:
                    message = (
                        "PR not found."
                        if exc.code == 404
                        else "GitHub could not return this diff. Try again or open it on GitHub."
                    )
                    self._send(
                        404 if exc.code == 404 else 502,
                        "text/plain; charset=utf-8",
                        message.encode(),
                        cache_control="no-store",
                    )
                except OSError:
                    self._send(
                        502,
                        "text/plain; charset=utf-8",
                        b"Could not reach GitHub. Try again.",
                        cache_control="no-store",
                    )
            return
        if parsed.path == "/badge/pr":
            self._request_route = "/badge/pr"
            self._serve_pr_badge(parse_qs(parsed.query))
            return
        if parsed.path == "/summary/pr":
            self._request_route = "/summary/pr"
            self._serve_pr_summary(parse_qs(parsed.query))
            return
        if parsed.path in FAVICONS:
            self._request_route = "/favicon"
            self._send(
                200,
                "image/png",
                FAVICONS[parsed.path],
                cache_control="public, max-age=86400",
            )
            return
        if parsed.path.startswith("/benchmarks/memory/"):
            self._request_route = "/benchmarks/memory"
            theme = (parse_qs(parsed.query).get("theme") or [""])[0]
            status, payload, content_type, headers = benchmark_page.memory_file(
                parsed.path, "light" if theme == "light" else "dark"
            )
            self._send(
                status,
                content_type,
                payload,
                cache_control="public, max-age=3600" if status == 200 else "no-store",
                headers=headers,
            )
            return
        if parsed.path == "/benchmarks" or parsed.path.startswith("/benchmarks/"):
            self._request_route = "/benchmarks"
            status, body = benchmark_page.render(parsed.path, parse_qs(parsed.query))
            self._send(
                status,
                "text/html; charset=utf-8",
                body.encode(),
                cache_control="no-store",
            )
            return
        if parsed.path in {"/mic", "/mic/app.js", "/mic/data"}:
            self._request_route = parsed.path
            if parsed.path == "/mic/data":
                self._serve_mic_data(parse_qs(parsed.query))
            else:
                script = parsed.path == "/mic/app.js"
                self._send(
                    200,
                    "text/javascript; charset=utf-8"
                    if script
                    else "text/html; charset=utf-8",
                    (mic_page.SCRIPT if script else mic_page.PAGE_HTML).encode(),
                    cache_control="no-store",
                )
            return
        if parsed.path == "/test":
            self._request_route = "/test"
            self._serve_test_page(parse_qs(parsed.query))
            return
        if parsed.path == "/failure":
            self._request_route = "/failure"
            self._serve_failure(parse_qs(parsed.query))
            return
        if parsed.path == "/failure/job-page":
            self._request_route = "/failure/job-page"
            self._serve_failure_job_page(parse_qs(parsed.query))
            return
        # Under /failure, not /test: the ingress routes /test as an exact path
        # and every other path to Grafana, while /failure is a prefix.
        if parsed.path == "/failure/markers":
            self._request_route = "/failure/markers"
            self._serve_test_markers(parse_qs(parsed.query))
            return
        if parsed.path == "/failure/history":
            self._request_route = "/failure/history"
            self._serve_test_history(parse_qs(parsed.query))
            return
        if parsed.path == "/failure/context":
            self._request_route = "/failure/context"
            self._serve_failure_context(parse_qs(parsed.query))
            return
        if parsed.path == "/related-issues":
            self._request_route = "/related-issues"
            self._serve_related_issues(parse_qs(parsed.query))
            return
        if parsed.path == "/serge-actions/admin":
            self._request_route = "/serge-actions/admin"
            self._send(
                200,
                "text/html; charset=utf-8",
                serge_actions.ADMIN_HTML.encode(),
                cache_control="no-store",
            )
            return
        if parsed.path == "/serge-actions/fix-prs":
            self._request_route = "/serge-actions/fix-prs"
            self._serve_fix_prs(parse_qs(parsed.query))
            return
        if parsed.path == "/serge-actions/probable-fix":
            self._request_route = "/serge-actions/probable-fix"
            self._serve_probable_fix(parse_qs(parsed.query))
            return
        if parsed.path == "/serge-actions/logo.png":
            self._request_route = "/serge-actions/logo.png"
            self._send(
                200,
                "image/png",
                serge_actions.LOGO_PNG,
                cache_control="public, max-age=86400",
            )
            return
        if parsed.path == "/serge-actions":
            self._request_route = "/serge-actions"
            self._send(
                200,
                "text/html; charset=utf-8",
                serge_actions.PAGE_HTML.encode(),
                cache_control="no-store",
            )
            return
        if parsed.path.startswith("/rerun-failed/actions/"):
            self._request_route = "/rerun-failed/actions"
            self._serve_rerun_failed_status(parsed.path.rsplit("/", 1)[1])
            return
        if parsed.path in {
            "/project-health",
            "/project-health/app.js",
            "/project-health/monitoring",
            "/project-health/monitoring.js",
            "/project-health/rows",
            "/project-health/trend",
            "/project-health/events",
        }:
            self._request_route = parsed.path
            if parsed.path in {
                "/project-health/rows",
                "/project-health/trend",
                "/project-health/events",
            }:
                self._serve_project_health_data(parsed.path, parse_qs(parsed.query))
            else:
                # Fix failures (/project-health) and Monitoring share the data.
                name, content_type = {
                    "/project-health": (
                        "project_health.html",
                        "text/html; charset=utf-8",
                    ),
                    "/project-health/app.js": (
                        "project_health.js",
                        "text/javascript; charset=utf-8",
                    ),
                    "/project-health/monitoring": (
                        "monitoring.html",
                        "text/html; charset=utf-8",
                    ),
                    "/project-health/monitoring.js": (
                        "monitoring.js",
                        "text/javascript; charset=utf-8",
                    ),
                }[parsed.path]
                self._send(
                    200,
                    content_type,
                    Path(__file__).with_name(name).read_bytes(),
                    cache_control="public, max-age=60",
                )
            return
        if parsed.path == "/rerun-failed/data":
            self._request_route = "/rerun-failed/data"
            self._serve_rerun_failed_data(parse_qs(parsed.query))
            return
        if parsed.path == "/pr-ci-view/queue-history":
            self._request_route = "/pr-ci-view/queue-history"
            self._serve_queue_history(parse_qs(parsed.query))
            return
        if parsed.path in {"/pr-ci-view", "/pr-ci-view/app.js", "/pr-ci-view/data"}:
            self._request_route = "/pr-ci-view"
            if parsed.path == "/pr-ci-view/data":
                self._serve_pr_ci_view(parse_qs(parsed.query))
            else:
                name, content_type = (
                    ("pr_ci_view.html", "text/html; charset=utf-8")
                    if parsed.path == "/pr-ci-view"
                    else ("pr_ci_view.js", "text/javascript; charset=utf-8")
                )
                self._send(
                    200,
                    content_type,
                    Path(__file__).with_name(name).read_bytes(),
                    cache_control="public, max-age=60",
                )
            return
        if parsed.path == "/rerun-failed":
            self._request_route = "/rerun-failed"
            self._send(
                200,
                "text/html; charset=utf-8",
                rerun_failed.PAGE_HTML.encode(),
                cache_control="no-store",
            )
            return
        if parsed.path == "/run":
            self._request_route = "/run"
            self._serve_run(parse_qs(parsed.query))
            return
        if parsed.path == "/pr-search/mine":
            self._request_route = "/pr-search/mine"
            login = self._action_user()
            if not login:
                return
            try:
                prs = my_stuff.candidates(
                    login,
                    public_repositories(),
                    lambda query: search_github_issues(
                        query, sort="updated", limit=100
                    ),
                )
                self._reply_json(200, {"login": login, "prs": prs})
            except ValueError as error:
                self._reply_json(502, {"error": str(error)})
            except Exception:
                self._reply_json(
                    502, {"error": "Could not load your PR activity. Try again."}
                )
            return
        if parsed.path == "/pr-search/labels":
            self._request_route = "/pr-search/labels"
            params = parse_qs(parsed.query)
            repository = (params.get("repository") or [""])[0]
            pr = (params.get("pr") or [""])[0]
            if repository not in public_repositories() or not re.fullmatch(
                r"[1-9][0-9]*", pr
            ):
                self._reply_json(400, {"error": "Invalid pull request"})
                return
            info = fetch_github_pr_info_swr(repository, pr)
            try:
                labels = clean_pr_labels(json.loads(info.get("labels_json", "[]")))
            except (TypeError, ValueError):
                labels = []
            self._reply_json(
                200,
                {
                    "labels": labels,
                    "new_model": info.get("new_model") == "true",
                    "category": info.get("category", ""),
                },
            )
            return
        if parsed.path == "/pr-search/categories.js":
            self._request_route = "/pr-search/categories.js"
            self._send(
                200,
                "text/javascript; charset=utf-8",
                Path(__file__).with_name("overview_categories.js").read_bytes(),
                cache_control="public, max-age=60",
            )
            return
        if parsed.path == "/pr-search":
            self._request_route = "/pr-search"
            self._send(
                200,
                "text/html; charset=utf-8",
                SEARCH_HTML.encode("utf-8"),
                cache_control=_public_cache_control_header(),
            )
            return
        if parsed.path == "/pr-table/auth-complete":
            self._request_route = "/pr-table"
            self._send(
                200,
                "text/html; charset=utf-8",
                (
                    "<!doctype html><title>Signed in</title>"
                    "<p>Signed in. You can return to the dashboard.</p>"
                    "<script>localStorage.setItem('tci-pr-auth-complete', String(Date.now()));"
                    "window.close()</script>"
                ).encode(),
                cache_control="no-store",
            )
            return
        if parsed.path in COMMON_JS_PATHS:
            self._request_route = "/common.js"
            self._send(
                200,
                "text/javascript; charset=utf-8",
                Path(__file__).with_name("common.js").read_bytes(),
                cache_control="public, max-age=60",
            )
            return
        if parsed.path in {"/branch-runs", "/branch-runs/app.js", "/branch-runs/rows"}:
            self._request_route = parsed.path
            if parsed.path == "/branch-runs/rows":
                self._serve_branch_runs(parse_qs(parsed.query))
                return
            name, content_type = (
                ("branch_runs.html", "text/html; charset=utf-8")
                if parsed.path == "/branch-runs"
                else ("branch_runs.js", "text/javascript; charset=utf-8")
            )
            self._send(
                200,
                content_type,
                Path(__file__).with_name(name).read_bytes(),
                cache_control="public, max-age=60",
            )
            return
        if parsed.path in {"/pr-table", "/pr-table/app.js", "/pr-table/queries"}:
            self._request_route = "/pr-table"
            name, content_type = {
                "/pr-table": ("pr_table.html", "text/html; charset=utf-8"),
                "/pr-table/app.js": ("pr_table.js", "text/javascript; charset=utf-8"),
                "/pr-table/queries": ("pr_table_queries.json", "application/json"),
            }[parsed.path]
            self._send(
                200,
                content_type,
                Path(__file__).with_name(name).read_bytes(),
                cache_control="public, max-age=60",
            )
            return
        if parsed.path == "/page-view":
            self._request_route = "/page-view"
            dashboard = (parse_qs(parsed.query).get("d") or [""])[0]
            status = 204 if _observe_page_view(dashboard) else 400
            self.send_response(status)
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self._observe_response(status, 0)
            return
        if parsed.path == "/healthz":
            # For the kubelet probes and the ALB target health check. They used
            # to GET "/", which streams the whole multi-MB payload, 8+ times a
            # minute, and hang up after the first bytes (a ConnectionResetError
            # traceback each time).
            self._request_route = "/healthz"
            self._send(200, "text/plain; charset=utf-8", b"ok\n")
            return
        if parsed.path in {"/metrics", "/"}:
            self._request_route = "/metrics"
            self._serve_metrics()
            return
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()
        self._observe_response(404, 0)

    def _observe_response(self, status: int, response_bytes: int) -> None:
        started = getattr(self, "_request_started", time.monotonic())
        _observe_http_request(
            getattr(self, "_request_route", "unknown"),
            status,
            time.monotonic() - started,
            response_bytes,
            getattr(self, "_request_cache", "none"),
        )

    def _serve_metrics(self) -> None:
        """Stream the published payload file straight to the socket.

        Opening the file first pins that inode: if the refresher os.replace()s a
        new payload in mid-response, this handler keeps streaming the complete
        file it opened (and Content-Length still matches), so a scrape can never
        see a torn body. Streaming also keeps the multi-MB payload off the heap —
        we never materialize it as a single Python string per request.
        """
        try:
            handle = open(_payload_path(), "rb")
        except FileNotFoundError:
            self._send(200, METRICS_CONTENT_TYPE, _WARMING_PAYLOAD.encode("utf-8"))
            return
        with handle:
            size = os.fstat(handle.fileno()).st_size
            self.send_response(200)
            self.send_header("Content-Type", METRICS_CONTENT_TYPE)
            self.send_header("Content-Length", str(size))
            self.end_headers()
            shutil.copyfileobj(handle, self.wfile, 64 * 1024)
            self._observe_response(200, size)

    def _serve_pr_badge(self, params: dict[str, list[str]]) -> None:
        pr = (params.get("pr") or [""])[0].strip()
        event = normalize_badge_event((params.get("event") or [""])[0])
        if not pr.isdigit() or event is None:
            self._send(400, SVG_CONTENT_TYPE, render_pr_badge_svg("unknown"))
            return
        cache_key = f"badge:{event}:{pr}"
        payload = _public_response_cache_get(cache_key)
        if payload is None:
            self._request_cache = "miss"
            payload = render_pr_badge_svg(pr, event)
            _public_response_cache_put(cache_key, payload)
        else:
            self._request_cache = "hit"
        self._send(
            200,
            SVG_CONTENT_TYPE,
            payload,
            cache_control=_public_cache_control_header(),
        )

    def _serve_pr_summary(self, params: dict[str, list[str]]) -> None:
        pr = (params.get("pr") or [""])[0].strip()
        if not pr.isdigit():
            self._send(400, JSON_CONTENT_TYPE, b'{"error":"missing numeric pr"}\n')
            return
        event = normalize_badge_event((params.get("event") or [""])[0])
        if event is None:
            self._send(400, JSON_CONTENT_TYPE, b'{"error":"unknown event"}\n')
            return
        cache_key = f"summary:{event}:{pr}"
        payload = _public_response_cache_get(cache_key)
        if payload is None:
            self._request_cache = "miss"
            payload = render_pr_summary_json(pr, event)
            _public_response_cache_put(cache_key, payload)
        else:
            self._request_cache = "hit"
        self._send(
            200,
            JSON_CONTENT_TYPE,
            payload,
            cache_control=_public_cache_control_header(),
        )

    def _serve_fix_prs(self, params: dict[str, list[str]]) -> None:
        nodeid = (params.get("test_nodeid") or [""])[0].strip()
        if not nodeid or len(nodeid) > 512 or any(ord(c) < 32 for c in nodeid):
            self._send(400, JSON_CONTENT_TYPE, b'{"error":"invalid test context"}')
            return
        result = serge_actions.fix_prs(nodeid, search_github_issues)
        self._send(
            200,
            JSON_CONTENT_TYPE,
            json.dumps(result).encode(),
            cache_control="no-store",
        )

    def _serve_probable_fix(self, params: dict[str, list[str]]) -> None:
        """The Test page's probable fix: Project health's rule and index."""
        trace_id = (params.get("trace_id") or [""])[0].strip()
        nodeid = (params.get("test_nodeid") or [""])[0].strip()
        if (
            not probable_fix.test_file(nodeid)
            or len(nodeid) > 2048
            or any(ord(c) < 32 for c in nodeid)
            or (trace_id and not re.fullmatch(r"[0-9a-fA-F]{32}", trace_id))
        ):
            self._reply_json(400, {"status": "invalid"})
            return
        _ensure_fix_index()
        if not probable_fix.index_built_at():
            self._reply_json(200, {"status": "pending"})
            return
        try:
            last = project_health.last_failure(_prometheus_vector, nodeid)
        except Exception:
            # Without the last failure a merged PR cannot be judged.
            self._reply_json(200, {"status": "unavailable"})
            return
        fix = probable_fix.for_test(nodeid, last)
        self._reply_json(
            200, {"status": "ok", "pr": fix} if fix else {"status": "none"}
        )

    def _serve_related_issues(self, params: dict[str, list[str]]) -> None:
        if (params.get("format") or [""])[0] != "json":
            page = (
                related_issues.SUMMARY_HTML
                if (params.get("view") or [""])[0] == "summary"
                else related_issues.PAGE_HTML
            )
            self._send(
                200,
                "text/html; charset=utf-8",
                page.encode(),
                cache_control="no-store",
            )
            return
        trace_id = (params.get("trace_id") or [""])[0].strip()
        nodeid = (params.get("test_nodeid") or [""])[0].strip()
        if (
            not nodeid
            or len(nodeid) > 2048
            or any(ord(c) < 32 for c in nodeid)
            or (trace_id and not re.fullmatch(r"[0-9a-fA-F]{32}", trace_id))
        ):
            self._send(400, JSON_CONTENT_TYPE, b'{"error":"invalid test context"}')
            return

        def load_details() -> list[dict[str, str]]:
            trace = get_trace(trace_id)
            # The panel is scoped to the public transformers issue tracker.
            if not trace or trace_repository(trace) != related_issues.REPOSITORY:
                return []
            return extract_failure_details(trace, nodeid)

        result = related_issues.lookup(trace_id, nodeid, load_details)
        self._send(
            200,
            JSON_CONTENT_TYPE,
            json.dumps(result).encode(),
            cache_control="no-store",
        )

    def _serve_failure(self, params: dict[str, list[str]]) -> None:
        trace_id = (params.get("trace_id") or [""])[0].strip()
        test_nodeid = (params.get("test_nodeid") or [""])[0].strip()
        trace = fetch_failure_trace(trace_id) if trace_id else None
        details = extract_failure_details(trace, test_nodeid) if trace else []
        if trace and details:
            annotate_github_links(trace, details)
            context = failure_context(trace, test_nodeid)
            for detail in details:
                detail["job_log_url"] = context.get("job_url", "")
                detail["run_url"] = context.get("run_url", "")
        if (params.get("format") or [""])[0] == "json":
            # For agents (the MCP server): the same details, no HTML to scrape,
            # plus where it ran and the Expectations device key.
            environment = issue_environment(trace, test_nodeid) if trace else {}
            self._send(
                200,
                JSON_CONTENT_TYPE,
                json.dumps(
                    {
                        "trace_id": trace_id,
                        "test_nodeid": test_nodeid,
                        "found": bool(trace),
                        "details": details,
                        "environment": environment,
                        "device": test_history.device_key(
                            environment.get("gpu_model", ""),
                            environment.get("hardware", ""),
                        ),
                    }
                ).encode("utf-8"),
                cache_control="public, max-age=300",
            )
            return
        self._send(
            200,
            "text/html; charset=utf-8",
            render_failure_html(trace_id, details).encode("utf-8"),
            cache_control="public, max-age=300",
        )

    def _serve_test_page(self, params: dict[str, list[str]]) -> None:
        def param(name: str) -> str:
            return (params.get(name) or [""])[0].strip()

        nodeid = param("test_nodeid")
        trace_id = param("trace_id") or param("latest_trace")
        if (
            not nodeid
            or len(nodeid) > 2048
            or any(ord(c) < 32 for c in nodeid)
            or (trace_id and not re.fullmatch(r"[0-9a-fA-F]{32}", trace_id))
        ):
            self._send(
                400,
                "text/plain; charset=utf-8",
                b"/test needs a test_nodeid and, optionally, a 32-hex trace_id",
            )
            return
        trace = fetch_failure_trace(trace_id) if trace_id else None
        context = failure_context(trace, nodeid) if trace else {}
        details = extract_failure_details(trace, nodeid) if trace else []
        if trace and details:
            annotate_github_links(trace, details)
            for detail in details:
                detail["job_log_url"] = context.get("job_url", "")
                detail["run_url"] = context.get("run_url", "")
        job = ""
        for process in ((trace or {}).get("processes") or {}).values():
            if isinstance(process, dict):
                tags = tag_map(process.get("tags", []))
                job = tags.get(
                    "transformers.test.job", tags.get("transformers.test.suite", "")
                )
                if job:
                    break
        # The trace wins; the URL's values fill in what it lacks.
        data: dict[str, object] = {
            "trace_id": trace_id,
            "test_nodeid": nodeid,
            "status": param("status"),
            "job": job or param("job"),
            "pr": param("pr"),
            "run_id": param("run_id"),
            "module": split_pytest_nodeid(nodeid)["test_module"],
            "has_trace": trace is not None,
            "details": details,
        }
        for key, value in context.items():
            if value and not (key == "pr" and value == "none"):
                data[key] = value
        data.update(test_span_facts(trace, nodeid) if trace else {})
        # The commit the test ran at, so its labels come from that source.
        commit = issue_environment(trace, nodeid).get("commit", "") if trace else ""
        if _FULL_SHA.match(commit):
            data["commit"] = commit
        self._send(
            200,
            "text/html; charset=utf-8",
            test_page.render_test_page(data).encode("utf-8"),
            cache_control="public, max-age=300" if trace else "no-store",
        )

    def _serve_test_markers(self, params: dict[str, list[str]]) -> None:
        """The @slow / @is_flaky labels of a test, read from its source."""
        nodeid = (params.get("test_nodeid") or [""])[0].strip()
        commit = (params.get("commit") or [""])[0].strip()
        if (
            not re.fullmatch(r"tests/[\w./-]+\.py::[^\x00-\x1f]{1,1800}", nodeid)
            or ".." in nodeid.split("::", 1)[0].split("/")
            or (commit and not _FULL_SHA.match(commit))
        ):
            self._reply_json(400, {"markers": []})
            return
        try:
            found = test_markers.markers(nodeid, commit, _github_api_get)
        except (OSError, ValueError, KeyError, TypeError):
            found = []
        self._send(
            200,
            "application/json",
            json.dumps({"markers": found}).encode(),
            # A commit's source never changes; main's does.
            cache_control="public, max-age=86400" if commit else "public, max-age=600",
        )

    def _serve_failure_context(self, params: dict[str, list[str]]) -> None:
        trace_id = (params.get("trace_id") or [""])[0].strip()
        nodeid = (params.get("test_nodeid") or [""])[0].strip()
        if not re.fullmatch(r"[0-9a-fA-F]{32}", trace_id) or (
            len(nodeid) > 2048 or any(ord(c) < 32 for c in nodeid)
        ):
            self._send(400, JSON_CONTENT_TYPE, b'{"error":"invalid test context"}')
            return
        trace = failure_context_trace(trace_id)
        self._send(
            200,
            JSON_CONTENT_TYPE,
            json.dumps(failure_context(trace, nodeid)).encode(),
            cache_control="public, max-age=300" if trace else "no-store",
        )

    def _serve_failure_job_page(self, params: dict[str, list[str]]) -> None:
        """Redirect the Test page's Job link to the Job page scoped to the
        test's hardware, its row focused. The hardware is only in the trace (no
        test metric carries it), read the way /failure/context reads it."""

        def arg(name: str) -> str:
            value = (params.get(name) or [""])[0].strip()
            return "" if len(value) > 2048 or any(ord(c) < 32 for c in value) else value

        trace_id = next(
            (
                t
                for t in (arg("trace_id"), arg("latest_trace"))
                if re.fullmatch(r"[0-9a-fA-F]{32}", t)
            ),
            "",
        )
        nodeid = arg("test_nodeid")
        context = failure_context(
            failure_context_trace(trace_id) if trace_id else None, nodeid
        )
        query = {
            "orgId": "1",
            "var-job": arg("job"),
            "var-run_id": context.get("run_id") or arg("run_id"),
            "var-pr": arg("pr") or context.get("pr", ""),
            "var-hardware": context.get("hardware") or "$__all",
            # A passing test is not in the default Failing view.
            "var-status_filter": "ERROR" if arg("status") in ("", "ERROR") else ".+",
            "var-focus": nodeid,
            "var-focus_trace": trace_id,
        }
        self.send_response(302)
        self.send_header(
            "Location",
            "/d/pytest-observability-by-job/pytest-observability-job?"
            + urlencode(query),
        )
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self._observe_response(302, 0)

    def _rerun_snapshot(self, pr: str, api: Callable[[str], object]) -> dict:
        base_url = prometheus_base_url()
        if not base_url:
            raise ValueError("Prometheus unavailable")

        def query(expr: str) -> list[dict]:
            url = f"{base_url}/api/v1/query?{urlencode({'query': expr})}"
            payload = _http_get_json(url, upstream="prometheus")
            if not isinstance(payload, dict) or payload.get("status") != "success":
                raise ValueError("Prometheus query failed")
            data = payload.get("data")
            if not isinstance(data, dict) or not isinstance(data.get("result"), list):
                raise ValueError("Prometheus response incomplete")
            return data["result"]

        return rerun_failed.snapshot(
            pr, query=query, api=api, get_rows=gather_run_test_rows
        )

    def _pr_ci_sources(self, pr: str) -> dict:
        # The rerun picker also loads 90 days of commit metadata, checks
        # queued workflows, and enumerates every failed test. This view
        # only needs the newest source run in each lane.
        def active_cpu_runs() -> list[dict]:
            # The status exporter can lose its in-memory run list during a
            # restart. GitHub's current head and workflow list are authoritative
            # even before any test span exists for a queued run.
            try:
                pull = _rerun_github_api(f"pulls/{pr}")
                head = pull.get("head") if isinstance(pull, dict) else None
                sha = str(head.get("sha") or "") if isinstance(head, dict) else ""
                if not re.fullmatch(r"[0-9a-f]{40}", sha):
                    return []
                payload = _rerun_github_api(
                    "actions/workflows/pr-ci-caller.yml/runs"
                    f"?event=pull_request&head_sha={sha}&per_page=10"
                )
                runs = (
                    payload.get("workflow_runs") if isinstance(payload, dict) else None
                )
                if not isinstance(runs, list):
                    return []
                return [
                    rerun_failed._run_summary(
                        raw, f"{raw['id']}:{raw.get('run_attempt') or 1}"
                    )
                    for raw in runs
                    if isinstance(raw, dict)
                    and raw.get("status") in rerun_failed.ACTIVE_STATUSES
                    and raw.get("head_sha") == sha
                    and rerun_failed._source_run(raw, "cpu")
                ][:3]
            except Exception:
                return []

        # GitHub's PR head and queued runs (~2s) do not depend on Prometheus.
        pool = ThreadPoolExecutor(max_workers=3)
        active_cpu = pool.submit(active_cpu_runs)
        try:
            return self._pr_ci_sources_with(pr, pool, active_cpu)
        finally:
            pool.shutdown(wait=False)

    def _pr_ci_sources_with(self, pr: str, pool, active_cpu) -> dict:
        base_url = prometheus_base_url()
        if not base_url:
            raise ValueError("Prometheus unavailable")
        expr = (
            f'last_over_time(pytest_run_start_time_seconds{{pr="{pr}",'
            'ci_event!~"rerun-failed-.*"}[90d])'
        )
        prometheus = _http_get_json(
            f"{base_url}/api/v1/query?{urlencode({'query': expr})}",
            upstream="prometheus",
        )
        if not isinstance(prometheus, dict) or prometheus.get("status") != "success":
            raise ValueError("Prometheus query failed")
        results = prometheus.get("data", {}).get("result", [])
        if not isinstance(results, list):
            raise ValueError("Prometheus response incomplete")
        candidates = rerun_failed.source_candidates(pr, lambda _expr: results)

        def source_for(key: str) -> dict:
            source_run = None
            notes = []
            for run_id in candidates[key][0]:
                try:
                    raw = _rerun_github_api(f"actions/runs/{run_id.split(':', 1)[0]}")
                except Exception:
                    if source_run is None:
                        source_run = {
                            "run_id": run_id,
                            "url": f"https://github.com/huggingface/transformers/actions/runs/{run_id.split(':', 1)[0]}",
                            "status": "unknown",
                            "conclusion": "",
                            "created_at": "",
                        }
                    notes.append("GitHub run status is temporarily unavailable.")
                    continue
                if rerun_failed._source_run(raw, key):
                    source_run = rerun_failed._run_summary(raw, run_id)
                    break
            return {
                "source_run": source_run,
                "active_runs": [],
                "notes": notes,
            }

        cpu = pool.submit(source_for, "cpu")
        gpu = pool.submit(source_for, "gpu")
        cpu_lane = cpu.result()
        cpu_lane["active_runs"] = active_cpu.result()
        return {"cpu": cpu_lane, "gpu": gpu.result()}

    def _serve_queue_history(self, params: dict[str, list[str]]) -> None:
        pr = (params.get("pr") or [""])[0].strip()
        nodeids = sorted({value for value in params.get("t", []) if value})
        if not re.fullmatch(r"[1-9][0-9]*", pr) or not nodeids:
            self._reply_json(400, {"error": "Invalid pull request or tests"})
            return
        if len(nodeids) > merge_queue.MAX_NODEIDS or not all(
            merge_queue.valid_nodeid(nodeid) for nodeid in nodeids
        ):
            self._reply_json(400, {"error": "Too many or invalid test ids"})
            return
        payload, state = _queue_history(pr, nodeids)
        self._request_cache = state
        self._send(200, JSON_CONTENT_TYPE, payload, cache_control="no-store")

    def _serve_test_history(self, params: dict[str, list[str]]) -> None:
        def param(name: str) -> str:
            return (params.get(name) or [""])[0].strip()

        nodeid, run_id, scope = param("test_nodeid"), param("run_id"), param("scope")
        try:
            days = int(param("days") or test_history.DEFAULT_DAYS)
            if not merge_queue.valid_nodeid(nodeid):
                raise ValueError("test_nodeid must be a pytest node id")
            if scope and scope not in test_history.SCOPES:
                raise ValueError(f"scope must be one of {test_history.SCOPES}")
            if run_id:
                test_history.run_id_pattern(run_id)
        except ValueError as error:
            self._reply_json(400, {"error": str(error)})
            return
        days = max(1, min(days, test_history.MAX_DAYS))
        scope = scope or "all"
        base_url = tempo_base_url()

        def search(traceql: str, start: int, end: int) -> object:
            query = urlencode(
                {
                    "q": traceql,
                    "start": start,
                    "end": end,
                    "limit": test_history.SEARCH_LIMIT,
                    "spss": test_history.SPANS_PER_TRACE,
                }
            )
            # On demand, unlike the render loop: a cold one-day search can take
            # longer than the shared HTTP timeout (20s in prod).
            return _http_get_json(
                f"{base_url}/api/search?{query}",
                timeout=max(_http_timeout(), _TEST_HISTORY_SEARCH_TIMEOUT_SECONDS),
            )

        def build() -> tuple[bytes, bool]:
            body = test_history.fetch(
                nodeid,
                search,
                service_name=os.getenv(
                    "PYTEST_TRACE_EXPORTER_SERVICE_NAME", DEFAULT_SERVICE_NAME
                ),
                repository="huggingface/transformers",
                days=days,
                run_id=run_id,
                scope=scope,
            )
            if not body["incomplete"]:
                payload = json.dumps(body).encode()
                with _test_history_complete_lock:
                    _test_history_complete[key] = payload
                    _test_history_complete.move_to_end(key)
                    while len(_test_history_complete) > _TEST_HISTORY_COMPLETE_MAX:
                        _test_history_complete.popitem(last=False)
                return payload, False
            with _test_history_complete_lock:
                previous = _test_history_complete.get(key)
            if previous is not None:
                # A partial rebuild must not replace a complete answer: serve the
                # last complete one (its generated_at says how old) and rebuild
                # on the next request.
                kept = json.loads(previous)
                kept["note"] = (
                    "the latest rebuild was incomplete; this is the last complete "
                    "result, from generated_at"
                )
                return json.dumps(kept).encode(), True
            return json.dumps(body).encode(), True

        key = hashlib.sha256(
            "\n".join([nodeid, run_id, scope, str(days)]).encode()
        ).hexdigest()
        (payload, _incomplete), state, _age = _swr_fetch(
            f"test-history:{key}",
            build,
            fresh_seconds=_QUEUE_HISTORY_CACHE_TTL_SECONDS,
            stale_seconds=_QUEUE_HISTORY_STALE_SECONDS,
            keep=lambda value: not value[1],
        )
        self._request_cache = state
        self._send(200, JSON_CONTENT_TYPE, payload, cache_control="no-store")

    def _serve_branch_runs(self, params: dict[str, list[str]]) -> None:
        key = branch_runs.parse_params(params)
        now = time.monotonic()
        with _branch_runs_cache_lock:
            hit = _branch_runs_cache.get(key)
        if hit is not None and hit[0] > now:
            self._request_cache = "hit"
            payload = hit[1]
        else:
            try:
                body = branch_runs.build_rows(_prometheus_vector, *key)
            except Exception as exc:
                self._reply_json(502, {"error": f"Prometheus unavailable: {exc}"})
                return
            payload = json.dumps(body, separators=(",", ":")).encode()
            with _branch_runs_cache_lock:
                _branch_runs_cache[key] = (
                    now + _BRANCH_RUNS_CACHE_TTL_SECONDS,
                    payload,
                )
        self._send(200, JSON_CONTENT_TYPE, payload, cache_control="no-store")

    def _serve_mic_data(self, params: dict[str, list[str]]) -> None:
        days = mic_page.parse_days((params.get("days") or [""])[0])
        scope = mic_page.parse_scope((params.get("scope") or ["main"])[0])
        group = mic_page.parse_group((params.get("group") or ["model"])[0])
        variant, platform, failure_type = (
            sorted({value[:100] for value in params.get(name, [])[:20] if value})
            for name in ("variant", "platform", "failure_type")
        )
        sticky_only = (params.get("sticky_only") or ["true"])[0] != "false"
        key = json.dumps(
            ["mic", days, scope, variant, platform, failure_type, sticky_only, group]
        )

        # Only the gzipped body is cached (~10x smaller: a 30-day build is 1 MB
        # of JSON); the rare client without gzip gets it decompressed.
        def build() -> bytes:
            body = mic_page.build_rows(
                _prometheus_vector,
                load_mic_rows,
                days=days,
                scope=scope,
                variant=variant,
                platform=platform,
                failure_type=failure_type,
                sticky_only=sticky_only,
                group=group,
                trace_rows=_mic_trace_rows,
                build_metadata=_mic_build_metadata,
            )
            payload = json.dumps(body, separators=(",", ":")).encode()
            return gzip.compress(payload, compresslevel=6)

        try:
            payload, state, age = _swr_fetch(
                key,
                build,
                fresh_seconds=MIC_DATA_FRESH_SECONDS,
                stale_seconds=MIC_DATA_STALE_SECONDS,
            )
        except Exception:
            self._reply_json(
                502,
                {"error": "MIC failure data is temporarily unavailable. Try again."},
            )
            return
        self._request_cache = state
        headers = {
            "Vary": "Accept-Encoding",
            "X-Cache-State": state,
            "X-Cache-Age": str(int(age)),
        }
        if "gzip" in self.headers.get("Accept-Encoding", ""):
            headers["Content-Encoding"] = "gzip"
        else:
            payload = gzip.decompress(payload)
        self._send(
            200, JSON_CONTENT_TYPE, payload, cache_control="no-store", headers=headers
        )

    def _serve_project_health_data(
        self, path: str, params: dict[str, list[str]]
    ) -> None:
        days = project_health.parse_days((params.get("days") or [""])[0])
        key = (path, days)
        now = time.monotonic()
        with _project_health_cache_lock:
            hit = _project_health_cache.get(key)
        if hit is not None and hit[0] > now:
            self._request_cache = "hit"
            payload = hit[1]
        else:
            try:
                if path == "/project-health/rows":
                    _ensure_fix_index()
                    body = project_health.build_rows(
                        _prometheus_vector,
                        now=time.time(),
                        days=days,
                        query_range=_prometheus_matrix,
                    )
                    for row in body["rows"]:
                        fix = probable_fix.for_test(row["nodeid"], row["last_seen"])
                        if fix:
                            row["fix"] = fix
                    body["fix_index_at"] = probable_fix.index_built_at()
                elif path == "/project-health/events":
                    body = project_health.build_events(
                        _prometheus_vector, _github_graphql, now=time.time(), days=days
                    )
                else:
                    body = project_health.build_trend(
                        _prometheus_vector, now=time.time(), days=days
                    )
            except Exception as exc:
                self._reply_json(502, {"error": f"Prometheus unavailable: {exc}"})
                return
            payload = json.dumps(body, separators=(",", ":")).encode()
            ttl = (
                _PROJECT_HEALTH_EVENTS_CACHE_TTL_SECONDS
                if path == "/project-health/events"
                else _PROJECT_HEALTH_CACHE_TTL_SECONDS
            )
            if path == "/project-health/rows" and not body.get("fix_index_at"):
                # The fix index takes ~40 s after a restart: rows built before it
                # would hold an empty Probable fix column for the full TTL.
                ttl = _PROJECT_HEALTH_UNINDEXED_TTL_SECONDS
            with _project_health_cache_lock:
                _project_health_cache[key] = (now + ttl, payload)
        if path == "/project-health/rows":
            _ensure_claim_refresher()
            _ensure_fix_index()
            # Claims change by the second (someone just clicked New issue), so
            # they are joined per request, never cached with the rows.
            live = json.dumps(claims.store().snapshot(), separators=(",", ":"))
            # Importance is rebuilt in the background once a day: joined per
            # request too, so a fresh ranking shows without waiting on the rows TTL.
            ranking = json.dumps(
                model_importance.current(_github_api_get), separators=(",", ":")
            )
            payload = (
                payload[:-1]
                + b',"claims":'
                + live.encode()
                + b',"importance":'
                + ranking.encode()
                + b"}"
            )
        self._send(200, JSON_CONTENT_TYPE, payload, cache_control="no-store")

    def _serve_pr_ci_view(self, params: dict[str, list[str]]) -> None:
        pr = (params.get("pr") or [""])[0].strip()
        stage = (params.get("stage") or ["full"])[0]
        if not re.fullmatch(r"[1-9][0-9]*", pr) or stage not in ("full", "runs"):
            self._reply_json(400, {"error": "Invalid pull request"})
            return
        build = self._pr_ci_view_runs if stage == "runs" else self._pr_ci_view_payload
        try:
            body, state, age = _swr_fetch(
                f"pr-ci-view:{stage}:{pr}",
                lambda: build(pr),
                fresh_seconds=PR_CI_VIEW_FRESH_SECONDS,
                stale_seconds=PR_CI_VIEW_STALE_SECONDS,
                keep=lambda body: b"temporarily unavailable" not in body,
            )
        except Exception as error:
            self._reply_json(*_rerun_source_error(error))
            return
        self._request_cache = state
        self._send(
            200,
            JSON_CONTENT_TYPE,
            body,
            cache_control="no-store",
            # A stale body is already being rebuilt: the page asks again soon.
            headers={"X-Cache-State": state, "X-Cache-Age": str(int(age))},
        )

    def _pr_ci_view_sources(self, pr: str) -> dict:
        """The newest runs per lane, shared by both stages of one page load
        (single flight) and copied, since the full build adds runs to it."""
        sources, _state, _age = _swr_fetch(
            f"pr-ci-sources:{pr}",
            lambda: self._pr_ci_sources(pr),
            fresh_seconds=20.0,
            stale_seconds=20.0,
        )
        return copy.deepcopy(sources)

    def _pr_ci_view_runs(self, pr: str) -> bytes:
        """The first stage of the view: each lane's run, before its jobs and
        failures are read. About a second, where the full view takes several."""
        sources = self._pr_ci_view_sources(pr)
        lanes = [
            {
                "id": key,
                "label": label,
                "run": pr_ci_view.newest_run(sources[key]),
                "jobs": [],
                "failures": [],
                "comparison": None,
                "notes": sources[key].get("notes", []),
                "pending": True,
            }
            for key, label in (("cpu", "CPU · PR CI"), ("gpu", "Nvidia · run-slow"))
        ]
        return json.dumps({"pr": pr, "lanes": lanes, "pending": True}).encode()

    def _pr_ci_comments(self, pr: str, nvidia_run: dict | None) -> list[dict]:
        """PR comments since the Nvidia run started, newest first, stopping at
        the comment that reports on that run."""
        since = (
            f"{nvidia_run['created_at'][:10]}T00:00:00Z"
            if nvidia_run and nvidia_run.get("created_at")
            else time.strftime(
                "%Y-%m-%dT00:00:00Z", time.gmtime(time.time() - 90 * 86400)
            )
        )
        comments: list[dict] = []
        for page in range(1, 4):
            try:
                batch = _rerun_github_api(
                    f"issues/{pr}/comments?per_page=100&sort=updated&direction=desc&since={since}&page={page}"
                )
            except Exception:
                break
            if not isinstance(batch, list):
                break
            comments.extend(item for item in batch if isinstance(item, dict))
            if len(batch) < 100 or (
                nvidia_run
                and pr_ci_view.matching_comment(comments, nvidia_run["run_id"])
            ):
                break
        return comments

    def _pr_ci_amd_lane(self, amd_comparison: dict) -> dict | None:
        amd_id = amd_comparison["run_id"]
        amd_notes = []
        try:
            raw_run = _rerun_github_api(f"actions/runs/{amd_id}")
        except Exception:
            raw_run = {
                "path": ".github/workflows/self-comment-ci-amd.yml",
                "event": "issue_comment",
                "html_url": f"https://github.com/huggingface/transformers/actions/runs/{amd_id}",
                "status": "unknown",
            }
            amd_notes.append("GitHub run status is temporarily unavailable.")
        path = (
            str(raw_run.get("path") or "").split("@", 1)[0]
            if isinstance(raw_run, dict)
            else ""
        )
        if not (
            path == ".github/workflows/self-comment-ci-amd.yml"
            and raw_run.get("event") == "issue_comment"
        ):
            return None
        raw_jobs, notes = _pr_ci_run_jobs(
            amd_id, raw_run.get("status") == "completed", "amd"
        )
        amd_run = rerun_failed._run_summary(raw_run, amd_id)
        attributed = [
            {
                "nodeid": item["nodeid"],
                "hardware": "amd-2gpu"
                if item["hardware"] == "multi-gpu"
                else "amd-1gpu"
                if item["hardware"] == "single-gpu"
                else "amd-gpu",
                "job": "run_models_gpu",
                "trace_id": "",
                "specific": True,
            }
            for item in amd_comparison["specific"]
        ]
        return {
            "id": "amd",
            "label": "AMD · run-slow",
            "run": amd_run,
            "jobs": pr_ci_view.summarize_jobs(raw_jobs, [], "amd"),
            "failures": attributed,
            "comparison": amd_comparison,
            "notes": amd_notes
            + notes
            + [
                "AMD failures come from the run-slow comparison report; full test telemetry is not available."
            ],
        }

    def _pr_ci_view_payload(self, pr: str) -> bytes:
        """The full view. Once the runs are known, two branches run at once:
        the CPU lane (jobs + test rows), and the run-slow lanes, which first
        need the PR comment that reports on the Nvidia run."""
        sources = self._pr_ci_view_sources(pr)
        runs: dict[str, dict | None] = {"cpu": pr_ci_view.newest_run(sources["cpu"])}
        with ThreadPoolExecutor(max_workers=6) as pool:

            def lane_reads(run: dict | None, lane: str):
                if not run:
                    return None, None
                return (
                    pool.submit(
                        _pr_ci_run_jobs,
                        run["run_id"],
                        run.get("status") == "completed",
                        lane,
                    ),
                    pool.submit(gather_run_test_rows, run["run_id"]),
                )

            reads = {"cpu": lane_reads(runs["cpu"], "cpu")}
            if reads["cpu"][1] is not None:
                reads["cpu"][1].add_done_callback(
                    lambda rows: (
                        rows.exception() or _prefetch_queue_history(pr, rows.result())
                    )
                )
            # The comments only change the Nvidia run when they report a newer
            # one, so its reads start now instead of after the comments (~1s).
            expected_gpu = pr_ci_view.newest_run(sources["gpu"])
            early_gpu = lane_reads(expected_gpu, "gpu")
            comments = self._pr_ci_comments(pr, expected_gpu)
            latest_nvidia = pr_ci_view.latest_platform_comment(comments, "nvidia")
            latest_nvidia_body = (
                str(latest_nvidia.get("body") or "") if latest_nvidia else ""
            )
            latest_nvidia_id = pr_ci_view.comparison(latest_nvidia_body, "nvidia")[
                "run_id"
            ]
            nvidia_run = pr_ci_view.newest_run(sources["gpu"])
            if latest_nvidia_id and (
                not nvidia_run
                or latest_nvidia_id != nvidia_run["run_id"].split(":", 1)[0]
            ):
                try:
                    raw = _rerun_github_api(f"actions/runs/{latest_nvidia_id}")
                    if rerun_failed._source_run(raw, "gpu"):
                        attempt = raw.get("run_attempt") or 1
                        sources["gpu"]["active_runs"].append(
                            rerun_failed._run_summary(
                                raw, f"{latest_nvidia_id}:{attempt}"
                            )
                        )
                except Exception:
                    pass
            runs["gpu"] = pr_ci_view.newest_run(sources["gpu"])
            reads["gpu"] = (
                early_gpu
                if (runs["gpu"] or {}).get("run_id")
                == (expected_gpu or {}).get("run_id")
                else lane_reads(runs["gpu"], "gpu")
            )

            comment = (
                pr_ci_view.matching_comment(comments, runs["gpu"]["run_id"])
                if runs["gpu"]
                else None
            )
            body = str(comment.get("body") or "") if comment else ""
            amd_comment = (
                comment
                if pr_ci_view.section(body, "amd")
                else pr_ci_view.latest_platform_comment(comments, "amd")
            )
            amd_body = str(amd_comment.get("body") or "") if amd_comment else ""
            nvidia_comparison = (
                pr_ci_view.comparison(body, "nvidia") if runs["gpu"] else None
            )
            amd_comparison = (
                pr_ci_view.comparison(amd_body, "amd") if amd_body else None
            )
            amd_lane = (
                pool.submit(self._pr_ci_amd_lane, amd_comparison)
                if amd_comparison and amd_comparison["run_id"]
                else None
            )

            lanes = []
            for key, label, comparison_platform in (
                ("cpu", "CPU · PR CI", ""),
                ("gpu", "Nvidia · run-slow", "nvidia"),
            ):
                run = runs[key]
                jobs_future, rows_future = reads[key]
                raw_jobs, notes = jobs_future.result() if jobs_future else ([], [])
                rows = rows_future.result() if rows_future else []
                comparison_data = nvidia_comparison if comparison_platform else None
                lanes.append(
                    {
                        "id": key,
                        "label": label,
                        "run": run,
                        "jobs": pr_ci_view.summarize_jobs(
                            raw_jobs, rows, key, (run or {}).get("conclusion", "")
                        ),
                        "failures": pr_ci_view.failures(rows, comparison_data),
                        "comparison": comparison_data,
                        "notes": sources[key].get("notes", []) + notes,
                    }
                )
            if amd_lane is not None:
                lane = amd_lane.result()
                if lane is not None:
                    lanes.append(lane)
        for lane in lanes:
            for failure in lane["failures"]:
                nodeid = failure["nodeid"]
                failure["model"] = run_row_model(nodeid)
                failure["test_name"] = run_row_test_name({"test_nodeid": nodeid})
        return json.dumps({"pr": pr, "lanes": lanes}).encode()

    def _serve_rerun_failed_data(self, params: dict[str, list[str]]) -> None:
        pr = (params.get("pr") or [""])[0].strip()
        if not re.fullmatch(r"[1-9][0-9]*", pr):
            self._reply_json(400, {"status": "invalid_pr"})
            return

        try:
            result = self._rerun_snapshot(pr, _rerun_github_api)
        except Exception as error:
            self._reply_json(*_rerun_source_error(error))
            return
        enabled, reason = rerun_actions.dispatch_enabled()
        latest = None
        if enabled:
            try:
                record = rerun_actions.store().latest_for_pr(pr)
                latest = rerun_actions.public_view(record) if record else None
            except Exception:
                latest = None
        self._reply_json(
            200,
            {
                "status": "ok",
                **result,
                "dispatch": {"enabled": enabled, "reason": reason},
                "latest_action": latest,
            },
        )

    def _serve_rerun_failed_status(self, action_id: str) -> None:
        if not re.fullmatch(r"[0-9a-f]{16}", action_id):
            self._reply_json(404, {"status": "not_found"})
            return
        if not rerun_actions.database_path():
            self._reply_json(503, {"status": "disabled"})
            return
        try:
            record = rerun_actions.store().get(action_id)
        except Exception:
            self._reply_json(503, {"status": "store_unavailable"})
            return
        if record is None:
            self._reply_json(404, {"status": "not_found"})
            return
        self._reply_json(
            200, {"status": "ok", "action": rerun_actions.public_view(record)}
        )

    def _serve_rerun_failed_action(self) -> None:
        """Start a rerun: the server re-derives everything from GitHub and
        telemetry; the browser only names which listed failures to run."""
        reply = self._reply_json
        if not self._action_allowed():
            return
        enabled, reason = rerun_actions.dispatch_enabled()
        if not enabled:
            reply(503, {"status": "disabled", "detail": reason})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if not 0 < length <= 65536:
            reply(400, {"status": "invalid"})
            return
        try:
            body = json.loads(self.rfile.read(length))
        except ValueError:
            body = None
        if not isinstance(body, dict):
            reply(400, {"status": "invalid"})
            return
        pr = str(body.get("pr") or "")
        version = body.get("version")
        idempotency_key = body.get("idempotency_key")
        confirmed = body.get("confirm_active") or []
        if (
            not re.fullmatch(r"[1-9][0-9]{0,9}", pr)
            or not isinstance(version, str)
            or not isinstance(idempotency_key, str)
            or not re.fullmatch(r"[A-Za-z0-9.-]{8,64}", idempotency_key)
            or not isinstance(confirmed, list)
            or len(confirmed) > 50
            or not all(isinstance(r, str) for r in confirmed)
        ):
            reply(400, {"status": "invalid"})
            return
        login = self._action_user()
        if not login:
            return
        submit_rerun(body, login, reply, self._rerun_snapshot)

    def _serve_run(self, params: dict[str, list[str]]) -> None:
        run_id = (params.get("run_id") or [""])[0].strip()
        job = (params.get("job") or [""])[0].strip()
        status = (params.get("status") or [""])[0].strip()
        hardware = (params.get("hardware") or [""])[0].strip()
        group = (params.get("group") or [""])[0].strip()
        focus = (params.get("focus") or [""])[0].strip()
        focus_trace = (params.get("focus_trace") or [""])[0].strip()
        q = (params.get("q") or [""])[0].strip()[:200]
        try:
            limit = int((params.get("limit") or ["200"])[0])
        except ValueError:
            limit = 200

        def _ts(name: str) -> int | None:
            raw = (params.get(name) or [""])[0].strip()
            # Grafana passes from/to as unix milliseconds.
            try:
                return int(raw) // 1000 if raw else None
            except ValueError:
                return None

        from_s, to_s = _ts("from"), _ts("to")
        window = (from_s, to_s) if from_s is not None and to_s is not None else None
        rows = gather_run_test_rows(run_id, window=window) if run_id else []
        hardware_filter = (
            hardware if hardware not in ("", ".+", ".*", "All", "$__all") else ""
        )
        live_counts = live_test_counts(run_id, job, hardware_filter)
        known = sum(
            1
            for r in rows
            if (not job or str(r.get("test_job", "")) == job)
            and str(r.get("status_code", "")) == "ERROR"
        )
        # GitHub's own run status (ci-github-status) beats the exporter's
        # trace-derived view, which lags a run that just started a new job.
        if (params.get("format") or [""])[0] == "json":
            # For agents: the run's failing tests (or all, with status=all).
            wanted = [
                r
                for r in rows
                if (not job or str(r.get("test_job", "")) == job)
                and (status == "all" or str(r.get("status_code", "")) == "ERROR")
            ]
            fields = (
                "test_nodeid",
                "trace_id",
                "test_job",
                "hardware",
                "status_code",
                "duration_seconds",
                "exception_type",
                "exception_message",
                "pr",
            )
            self._send(
                200,
                JSON_CONTENT_TYPE,
                json.dumps(
                    {
                        "run_id": run_id,
                        "total_rows": len(rows),
                        "matched_rows": len(wanted),
                        "live": run_is_active(run_id),
                        "rows": [
                            {k: r[k] for k in fields if r.get(k) not in (None, "")}
                            for r in wanted[: max(1, min(limit, 5000))]
                        ],
                    }
                ).encode("utf-8"),
                cache_control=_public_cache_control_header(),
            )
            return
        github_running = live_counts is not None and live_counts.run_status in (1, 2)
        github_done = live_counts is not None and live_counts.run_status == 3
        # Keep polling while the live stream is ahead and still moving, even
        # once the run is over, or it would stop before its failures arrive.
        pending = (
            live_counts is not None
            and live_counts.recent
            and live_counts.failures > known
        )
        self._send(
            200,
            "text/html; charset=utf-8",
            render_run_html(
                run_id,
                rows,
                job=job,
                status=status,
                limit=limit,
                hardware=hardware,
                group=group,
                query=params,
                live=github_running
                or pending
                or (run_is_active(run_id) and not github_done),
                live_counts=live_counts,
                focus=focus,
                focus_trace=focus_trace,
                q=q,
            ).encode("utf-8"),
            cache_control=_public_cache_control_header(),
        )

    def _send(
        self,
        status: int,
        content_type: str,
        payload: bytes,
        *,
        cache_control: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        if cache_control:
            self.send_header("Cache-Control", cache_control)
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(payload)
        self._observe_response(status, len(payload))

    def log_message(self, format: str, *args: object) -> None:  # noqa: A003
        return


def _limit_malloc_arenas() -> None:
    """Cap glibc malloc arenas before threads start.

    Threaded use (the fetch pool + the per-request HTTP server) otherwise lets
    glibc spin up to ~8*nproc arenas, inflating RSS far above live heap. We set
    this in code via ``mallopt`` rather than relying on a ``MALLOC_ARENA_MAX``
    env from the launcher, so the protection holds however the exporter is run
    (bare ``python -m ...``, systemd, docker, ...). A ``MALLOC_ARENA_MAX`` env,
    if present, still applies (glibc honours it at startup) and is respected
    here as an override. No-op on non-glibc platforms (e.g. macOS).
    """
    try:
        max_arenas = int(os.getenv("MALLOC_ARENA_MAX", "") or 2)
    except ValueError:
        max_arenas = 2
    if max_arenas <= 0:
        return
    try:
        import ctypes

        m_arena_max = -8  # glibc mallopt M_ARENA_MAX
        ctypes.CDLL(None).mallopt(m_arena_max, max_arenas)
    except (OSError, AttributeError, ValueError):
        pass  # mallopt unavailable (not glibc) — fine, just skip


def main() -> None:
    # Bound malloc arenas before any worker threads are created.
    _limit_malloc_arenas()
    port = env_int("PYTEST_TRACE_EXPORTER_PORT", DEFAULT_PORT)
    # Render in the background so scrapes serve the cached payload instantly.
    refresher = threading.Thread(
        target=_refresh_loop, args=(_cache_ttl_seconds(),), daemon=True
    )
    refresher.start()
    rerun_actions.resume_all()
    slack_investigations.start()
    server = ThreadingHTTPServer(("0.0.0.0", port), MetricsHandler)
    server.serve_forever()


if __name__ == "__main__":
    main()
