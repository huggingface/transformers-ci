"""The nightly triage's candidates, read from the dashboard's Fix failures page.

``/project-health/rows`` is the page's own data: one row per failing test on
main, with its sticky flag, its failing days, who is on it (``claims``) and the
model importance ranking the page sorts by. The triage takes what a person
would see there with the defaults on — failures that are **sticky** and
**unclaimed** — narrowed to its own scope (integration tests of the GPU model
job), in **importance** order. Each picked row's traceback comes from the same
``/failure`` JSON the page's ``?`` popup shows.

Serge's own entries (``via='serge'``) are not "claimed" for this purpose: a
group serge already has an open PR for is re-dispatched as a follow-up, as
before. :func:`sync_plan` decides which of serge's entries to drop or update.
"""

from __future__ import annotations

import datetime
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from transformersci.otel.project_health import message_key

DAY = 86400
PAGE_DAYS = (7, 14, 30)
GPU_JOB = "run_models_gpu"
SERGE = "serge"
_INTEGRATION_RE = re.compile(r"IntegrationTests?::")
# A serge entry younger than this is never dropped for lack of a PR: its task
# may still be running (a same-day re-run of the nightly).
SYNC_GRACE_SECONDS = 12 * 3600
TRACE_WORKERS = 4

Fetch = Callable[[str], object]


def _get_json(url: str, timeout: float = 60.0) -> object:
    request = Request(url, headers={"User-Agent": "transformersci-itf"})
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def page_days(window: int) -> int:
    """The page's own window that covers ``window`` days."""
    return next((d for d in PAGE_DAYS if d >= window), PAGE_DAYS[-1])


def fetch_page(base_url: str, days: int, fetch: Fetch = _get_json) -> dict:
    data = fetch(f"{base_url.rstrip('/')}/project-health/rows?days={days}")
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        raise ValueError("unexpected /project-health/rows answer")
    return data


def claim_state(claim: dict | None) -> str:
    """The page's own claimState (project_health.js), plus ``serge``."""
    if not claim:
        return "free"
    if claim.get("state") == "working":
        return SERGE if claim.get("via") == SERGE else "on-it"
    if claim.get("state") != "claimed":
        return "drafting"
    return "closed" if claim.get("issue_state") == "closed" else "open"


def importance_rank(page: dict, model: str) -> float:
    info = ((page.get("importance") or {}).get("models") or {}).get(model)
    return info["rank"] if info and isinstance(info.get("rank"), int) else float("inf")


def eligible_rows(page: dict, *, min_days: int = 0) -> list[dict]:
    """Sticky, unclaimed, GPU-job integration-test failures, most important
    model first, then most failing runs (the page's Importance sort)."""
    claims = page.get("claims") or {}
    rows = [
        row
        for row in page["rows"]
        if row.get("category") == "failure"
        and row.get("job") == GPU_JOB
        and row.get("sticky")
        and _INTEGRATION_RE.search(row.get("nodeid") or "")
        and row.get("trace_id")
        and int(row.get("bad_days") or 0) >= min_days
        and claim_state(claims.get(row["nodeid"])) in ("free", "open", "closed", SERGE)
    ]
    return sorted(
        rows,
        key=lambda row: (
            importance_rank(page, row.get("model") or ""),
            -int(row.get("fails") or 0),
            -int(row.get("bad_days") or 0),
            row["nodeid"],
        ),
    )


def _day(ts: float) -> str:
    return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).date().isoformat()


def _gpu(hardware: object) -> str:
    """``multi-gpu`` -> ``multi``; the dataset's single/multi keys."""
    return "multi" if str(hardware or "").startswith("multi") else "single"


def failure_detail(
    base_url: str, row: dict, fetch: Fetch = _get_json
) -> tuple[str, str, str]:
    """(traceback, gpu, message key) of the row's latest failing run. The key
    is the one the page's Work on a batch buckets by (project_health)."""
    query = urlencode(
        {"format": "json", "trace_id": row["trace_id"], "test_nodeid": row["nodeid"]}
    )
    data = fetch(f"{base_url.rstrip('/')}/failure?{query}")
    if not isinstance(data, dict):
        return "", "single", ""
    details = [d for d in data.get("details") or [] if isinstance(d, dict)]
    detail = next(
        (d for d in details if d.get("test_nodeid") == row["nodeid"]),
        details[0] if details else {},
    )
    trace = (detail.get("exception_stacktrace") or "").strip()
    kind = detail.get("exception_type") or row.get("signal") or ""
    message = (detail.get("exception_message") or "").strip()
    if kind:
        # The trace span's stack stops at the raising frame; pytest's
        # ``E   <Exc>: <message>`` lines, which classify() and
        # terminal_exception() key on, are carried separately: put them back.
        lines = f"{kind}: {message}".rstrip(": ").splitlines() or [kind]
        error = "\n".join(f"E   {line}" if line else "E" for line in lines)
        trace = f"{trace}\n{error}" if trace else error
    hardware = (data.get("environment") or {}).get("hardware")
    return trace, _gpu(hardware), message_key(message)


def to_failure(page: dict, row: dict, trace: str, gpu: str, key: str = "") -> dict:
    """The record ``cluster_failures`` takes (the dataset's intersect output)."""
    first_day = int(page.get("first_day") or 0)
    days = row.get("days") or []
    red = [i for i, count in enumerate(days) if count]
    first = first_day + (red[0] if red else 0) * DAY
    last = row.get("last_seen") or (first_day + (red[-1] if red else 0) * DAY)
    return {
        "model": row.get("model") or "",
        "gpu": gpu,
        "test": row["nodeid"],
        "trace": trace,
        "days_seen": int(row.get("bad_days") or len(red)),
        "first_seen": _day(first),
        "latest_seen": _day(last),
        "latest_trace": trace,
        "importance": importance_rank(page, row.get("model") or ""),
        "dashboard_trace_id": row["trace_id"],
        # Work on a batch's bucket: the page's error type + message key.
        "signal": row.get("signal") or "",
        "message_key": key,
    }


def load_failures(
    base_url: str,
    *,
    window: int,
    min_days: int,
    fetch: Fetch = _get_json,
    workers: int = TRACE_WORKERS,
) -> tuple[list[dict], dict]:
    """(failure records, the page payload) for the nightly's candidates."""
    page = fetch_page(base_url, page_days(window), fetch)
    rows = eligible_rows(page, min_days=min_days)

    def one(row: dict) -> dict:
        try:
            trace, gpu, key = failure_detail(base_url, row, fetch)
        except Exception:  # noqa: BLE001 — one unreadable trace is one weaker record
            trace, gpu, key = row.get("signal") or "", "single", ""
        return to_failure(page, row, trace, gpu, key)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        failures = list(pool.map(one, rows))
    return failures, page


def target_importance(target: dict) -> float:
    return min(
        (f.get("importance", float("inf")) for f in target.get("failures") or []),
        default=float("inf"),
    )


def serge_entries(page: dict) -> dict[str, dict]:
    return {
        nodeid: claim
        for nodeid, claim in (page.get("claims") or {}).items()
        if claim_state(claim) == SERGE
    }


def sync_plan(
    page: dict,
    open_prs: Iterable[tuple[dict, set[str]]],
    *,
    now: float,
) -> tuple[list[str], dict[int, tuple[str, list[str]]]]:
    """What to do with serge's entries before a run: ``(drop, update)``.

    A test serge holds stays held while an open serge fix PR covers it (and the
    entry points at that PR); otherwise it is dropped, so the page shows it free
    again — unless the entry is younger than :data:`SYNC_GRACE_SECONDS`.
    ``open_prs`` is ``(pr, its tests)`` for each open ITF PR."""
    held = serge_entries(page)
    by_test: dict[str, dict] = {}
    for pr, tests in open_prs:
        for test in tests:
            by_test.setdefault(test, pr)
    drop: list[str] = []
    update: dict[int, tuple[str, list[str]]] = {}
    for nodeid, claim in sorted(held.items()):
        pr = by_test.get(nodeid)
        if pr is not None:
            if claim.get("number") != pr["number"]:
                url = pr.get("html_url") or ""
                update.setdefault(pr["number"], (url, []))[1].append(nodeid)
            continue
        if now - float(claim.get("since") or 0) >= SYNC_GRACE_SECONDS:
            drop.append(nodeid)
    return drop, update


def post_work(
    serge_url: str,
    token: str,
    body: dict,
    *,
    timeout: float = 30.0,
) -> dict:
    """Relay a Fix failures entry through serge (``/dashboard/itf-work``)."""
    request = Request(
        f"{serge_url.rstrip('/')}/dashboard/itf-work",
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "transformersci-itf",
        },
        method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def mark(
    serge_url: str,
    token: str,
    action: str,
    tests: list[str],
    *,
    url: str = "",
    number: int | None = None,
    post: Callable[..., dict] = post_work,
    mint: Callable[[], str | None] | None = None,
) -> list[str]:
    """Best-effort: the tests the dashboard took, [] on any failure (logged).

    The nightly marks its picks after dispatching them, hours after it minted
    its OIDC bearer, which lives for minutes: on 2026-12-11 every mark came
    back 401. So, like ``serge_dispatch.dispatch_to_serge``, a 401 re-mints
    once and the fresh bearer serves the remaining chunks."""
    if mint is None:
        from .serge_dispatch import mint_serge_oidc_token as mint
    done: list[str] = []
    reminted = False
    for start in range(0, len(tests), 100):
        chunk = tests[start : start + 100]
        body: dict = {"action": action, "tests": chunk}
        if url:
            body["url"] = url
        if number is not None:
            body["number"] = number
        try:
            try:
                done += post(serge_url, token, body).get("done") or []
            except HTTPError as exc:
                if exc.code != 401 or reminted:
                    raise
                reminted = True
                fresh = mint()
                if not fresh or fresh == token:
                    raise
                token = fresh
                done += post(serge_url, token, body).get("done") or []
        except Exception as exc:  # noqa: BLE001 — marking never costs the run
            print(
                f"      warning: could not {action} {len(chunk)} Fix failures "
                f"entr{'y' if len(chunk) == 1 else 'ies'}: {exc}",
                flush=True,
            )
    return done


# Work on a batch takes at most this many tests (new_issue.PACKET_LIMIT).
BATCH_LIMIT = 60


def batch_targets(report: dict) -> list[dict]:
    """The page's Work on a batch, as failure groups: per model, one batch per
    error type + message key (``project_health.message_key``), so the nightly
    hands Serge exactly the batches a person would see under the model's
    group. A batch of one is that row's own Work on it.

    ``report`` is ``cluster_failures``'s output: its records carry the mode and
    exception the prompt routing needs, and a pinned bad commit when upstream
    bisected them. A batch whose every test is pinned to one commit keeps that
    cluster's evidence (``cluster``); the group stays a model batch either way.
    Ordered by the most important model, then the largest batch."""
    members: list[tuple[dict, dict | None]] = [
        (f, c) for c in (report.get("clusters") or {}).values() for f in c["failures"]
    ]
    members += [(f, None) for f in report.get("unpinned") or []]
    members += [(f, None) for f in report.get("flaky") or []]
    buckets: dict[tuple[str, str, str], list[tuple[dict, dict | None]]] = {}
    for f, c in members:
        key = (f.get("model") or "", f.get("signal") or "", f.get("message_key") or "")
        buckets.setdefault(key, []).append((f, c))
    targets = []
    for (model, signal, key), items in buckets.items():
        items.sort(key=lambda item: item[0]["test"])
        for start in range(0, len(items), BATCH_LIMIT):
            chunk = items[start : start + BATCH_LIMIT]
            failures = [f for f, _ in chunk]
            commits = {c["bad_commit"] for _, c in chunk if c}
            cluster = (
                next(c for _, c in chunk if c)
                if len(commits) == 1 and all(c for _, c in chunk)
                else None
            )
            modes = Counter(f.get("failure_mode") or "other" for f in failures)
            excs = Counter(f.get("terminal_exc") or "other" for f in failures)
            sites = {f.get("crash_site") or "" for f in failures}
            n = len(failures)
            error = f"{signal}: {key}" if key else signal or "an error"
            targets.append(
                {
                    "kind": "model_failures",
                    "label": (
                        f"{n} integration test{'s' if n != 1 else ''} for model "
                        f"`{model}` failing with `{error}`"
                    ),
                    "failures": failures,
                    "cluster": cluster,
                    "model": model,
                    "failure_mode": modes.most_common(1)[0][0],
                    "terminal_exc": excs.most_common(1)[0][0],
                    "crash_site": sites.pop() if len(sites) == 1 else "",
                    "batch": {"signal": signal, "message_key": key},
                }
            )
    return sorted(
        targets,
        key=lambda t: (target_importance(t), -len(t["failures"]), t["label"]),
    )
