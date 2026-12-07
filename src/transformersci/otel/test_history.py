"""One test's recent executions, from Tempo, for /failure/history (agents, MCP).

For a pytest node id this lists every run in the window that executed it:
status, the exception it raised, where it ran (branch/PR, job, hardware, GPU)
and the trace id to open the full traceback with. Given a run id it finds that
run's trace for the test, which is how an agent holding only ``nodeid +
run_id`` gets to the failure.

Tempo answers one search per <= 26h window and keeps 90 days (block_retention
2160h), so the window is searched one day per request and capped at ``MAX_DAYS``.
A cold 90-day search is ~90 one-day searches: a minute or two, then cached.

A skipped test is exported as an ``ok`` span, exactly like a pass (a ``@slow``
test skipped by PR CI is the common case), so an ``ok`` row is reported as
``passed`` with ``may_be_skipped`` when it finished too fast to have run.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from transformersci.otel import merge_queue

MAX_DAYS = 90
DEFAULT_DAYS = 7
SEARCH_LIMIT = 500  # traces per one-day search; one test is in few traces a day
SPANS_PER_TRACE = 20  # a test runs once per trace, more only with reruns
MESSAGE_CHARS = 4000
# An ok span shorter than this may be a skip rather than a pass.
SKIP_SUSPECT_SECONDS = 0.05
# Runs at least this long certainly executed; they set the test's skip cutoff.
REAL_RUN_SECONDS = 1.0
SCOPES = ("all", "main", "prs")

_SELECT = (
    "select(status, duration, event.exception.type, event.exception.message, "
    "resource.vcs.change.id, resource.vcs.ref.head.name, "
    "resource.cicd.pipeline.run.id, resource.transformers.test.ci_event, "
    "resource.transformers.test.job, resource.transformers.test.hardware, "
    "resource.transformers.test.runner.type, "
    "resource.transformers.test.runner.gpu_model, span.pytest.nodeid)"
)

# transformers' get_device_properties() key, as Expectations uses it, for the
# GPU models CI runs on (runners.py). CUDA reports compute capability, ROCm the
# gfx major/minor.
_DEVICES = (
    (re.compile(r"\bA10G?\b"), ("cuda", (8, 6))),
    (re.compile(r"\bL40S?\b|\bL4\b"), ("cuda", (8, 9))),
    (re.compile(r"\bA100\b"), ("cuda", (8, 0))),
    (re.compile(r"\bH100\b|\bH200\b"), ("cuda", (9, 0))),
    (re.compile(r"\bB200\b"), ("cuda", (10, 0))),
    (re.compile(r"\bT4\b"), ("cuda", (7, 5))),
    (re.compile(r"gfx942|MI300|MI325"), ("rocm", (9, 4))),
    (re.compile(r"gfx950|MI355"), ("rocm", (9, 5))),
)


def device_key(gpu_model: str = "", hardware: str = "") -> dict | None:
    """``{"type": "cuda", "major_minor": [8, 6], "gpu": ...}`` or None for CPU/unknown."""
    for pattern, (device, version) in _DEVICES:
        if gpu_model and pattern.search(gpu_model):
            return {"type": device, "major_minor": list(version), "gpu": gpu_model}
    if gpu_model:
        return {"type": "unknown", "major_minor": None, "gpu": gpu_model}
    if hardware and hardware != "cpu" and "gpu" in hardware:
        return {"type": "unknown", "major_minor": None, "gpu": ""}
    return None


def run_id_pattern(run_id: str) -> str:
    """``47598193027`` or ``47598193027:1`` -> a regex over Tempo's run ids."""
    base, _, attempt = run_id.partition(":")
    if not base.isdigit() or (attempt and not attempt.isdigit()):
        raise ValueError("run_id must look like 47598193027 or 47598193027:1")
    return re.escape(base) + (f":{attempt}" if attempt else "(:[0-9]+)?")


def query(
    nodeid: str,
    *,
    service_name: str,
    repository: str,
    run_id: str = "",
    scope: str = "all",
) -> str:
    q = merge_queue._traceql_string
    terms = [
        f'resource.service.name = "{q(service_name)}"',
        f'resource.vcs.repository.name = "{q(repository)}"',
        f'span.pytest.nodeid = "{q(nodeid)}"',
    ]
    if run_id:
        terms.append(f'resource.cicd.pipeline.run.id =~ "{q(run_id_pattern(run_id))}"')
    if scope == "main":
        terms.append('resource.vcs.ref.head.name = "main"')
    elif scope == "prs":
        terms.append('resource.vcs.change.id =~ "[0-9]+"')
    return "{ " + " && ".join(terms) + " } | " + _SELECT


def parse_search(payload: object, nodeid: str) -> list[dict]:
    if not isinstance(payload, dict):
        return []
    rows = []
    for trace in payload.get("traces") or []:
        if not isinstance(trace, dict):
            continue
        trace_id = str(trace.get("traceID") or "").rjust(32, "0")
        seen = set()
        for span_set in trace.get("spanSets") or [trace.get("spanSet") or {}]:
            for span in (span_set or {}).get("spans") or []:
                if not isinstance(span, dict) or span.get("spanID") in seen:
                    continue
                seen.add(span.get("spanID"))
                a = merge_queue._attributes(span)
                if a.get("pytest.nodeid", nodeid) != nodeid:
                    continue
                try:
                    start = int(span.get("startTimeUnixNano") or 0) / 1e9
                    duration = int(span.get("durationNanos") or 0) / 1e9
                except ValueError:
                    continue
                status = a.get("status", "unset")
                exception_type = a.get("exception.type", "")
                outcome = merge_queue.outcome(
                    {"status": status, "exception_type": exception_type, "start": start}
                )
                pr = a.get("vcs.change.id", "")
                row = {
                    "outcome": outcome,
                    "started_at": start,
                    "duration_seconds": round(duration, 3),
                    "run_id": a.get("cicd.pipeline.run.id", ""),
                    "trace_id": trace_id,
                    "branch": a.get("vcs.ref.head.name", ""),
                    "pr": pr if pr.isdigit() else "",
                    "ci_event": a.get("transformers.test.ci_event", ""),
                    "job": a.get("transformers.test.job", ""),
                    "hardware": a.get("transformers.test.hardware", ""),
                    "runner_type": a.get("transformers.test.runner.type", ""),
                    "device": device_key(
                        a.get("transformers.test.runner.gpu_model", ""),
                        a.get("transformers.test.hardware", ""),
                    ),
                }
                if exception_type:
                    row["exception_type"] = exception_type
                    row["exception_message"] = a.get("exception.message", "")[
                        :MESSAGE_CHARS
                    ]
                if outcome == "passed" and duration < SKIP_SUSPECT_SECONDS:
                    row["may_be_skipped"] = True
                rows.append(row)
    return rows


def _flag_skips(runs: list[dict]) -> None:
    """Mark passes too fast to have run, relative to the test's real runs.

    A fixed cutoff misses most skips of a slow test: an ``@slow`` GPU test that
    PR CI's CPU job skips takes 0.001-0.1 s there and 90-150 s when it runs.
    So when the test has runs that took real time, a pass under a tenth of
    their median is a skip; otherwise only the absolute cutoff applies.
    """
    real = sorted(
        r["duration_seconds"] for r in runs if r["duration_seconds"] >= REAL_RUN_SECONDS
    )
    cutoff = SKIP_SUSPECT_SECONDS
    if real:
        cutoff = max(cutoff, real[len(real) // 2] / 10)
    for row in runs:
        row.pop("may_be_skipped", None)
        if row["outcome"] == "passed" and row["duration_seconds"] < cutoff:
            row["may_be_skipped"] = True


def fetch(
    nodeid: str,
    search: Callable[[str, int, int], object],
    *,
    service_name: str,
    repository: str,
    days: int = DEFAULT_DAYS,
    run_id: str = "",
    scope: str = "all",
    now: float | None = None,
) -> dict:
    """Search ``days`` one-day windows (newest first) and summarize."""
    days = max(1, min(int(days), MAX_DAYS))
    traceql = query(
        nodeid,
        service_name=service_name,
        repository=repository,
        run_id=run_id,
        scope=scope,
    )
    end = int(now if now is not None else time.time())
    windows = [(end - (d + 1) * 86400, end - d * 86400) for d in range(days)]
    full_windows = 0

    def one(window: tuple[int, int]) -> list[dict] | None:
        """The window's rows, or None when the search failed."""
        nonlocal full_windows
        try:
            payload = search(traceql, *window)
        except Exception:
            return None
        traces = payload.get("traces") if isinstance(payload, dict) else None
        if isinstance(traces, list) and len(traces) >= SEARCH_LIMIT:
            full_windows += 1
        return parse_search(payload, nodeid)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(one, windows))
    # A cold search occasionally outlives the timeout; the retry usually finds
    # Tempo warm. One at a time, so a struggling Tempo is not hit 4-wide again.
    for index, rows in enumerate(results):
        if rows is None:
            results[index] = one(windows[index])
    failed_windows = sum(1 for rows in results if rows is None)
    incomplete = bool(failed_windows or full_windows)
    found = [row for rows in results if rows for row in rows]
    unique = {(r["trace_id"], r["started_at"]): r for r in found}
    runs = sorted(unique.values(), key=lambda r: r["started_at"], reverse=True)
    _flag_skips(runs)
    counts: dict[str, int] = {}
    for row in runs:
        counts[row["outcome"]] = counts.get(row["outcome"], 0) + 1
    messages: dict[str, int] = {}
    for row in runs:
        if row.get("exception_message"):
            key = row["exception_message"]
            messages[key] = messages.get(key, 0) + 1
    return {
        "test_nodeid": nodeid,
        "days": days,
        "scope": scope,
        "run_id": run_id,
        "incomplete": incomplete,
        # Why incomplete: day windows whose search failed twice, or hit the limit.
        "failed_windows": failed_windows,
        "full_windows": full_windows,
        "generated_at": end,
        "counts": counts,
        # How many of the passes are probably skips (see may_be_skipped).
        "may_be_skipped": sum(1 for r in runs if r.get("may_be_skipped")),
        # How many distinct failure messages: 1 = steady, >1 = output drifting.
        "distinct_messages": len(messages),
        "last_failed_at": next(
            (r["started_at"] for r in runs if r["outcome"] != "passed"), None
        ),
        "last_passed_at": next(
            (
                r["started_at"]
                for r in runs
                if r["outcome"] == "passed" and not r.get("may_be_skipped")
            ),
            None,
        ),
        "runs": runs,
    }
