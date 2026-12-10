"""A read-only client for the Transformers CI dashboard's public JSON endpoints.

Everything here is a plain HTTPS GET against the same URLs the dashboard pages
fetch, with no credentials: the MCP server can only see what an anonymous
visitor sees. Responses that would swamp an agent's context (project health
is ~400 KB for a week) are filtered here, and every cut is reported with the
counts before and after, never silently.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import socket
from collections.abc import Callable
from html.parser import HTMLParser
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

DEFAULT_URL = "https://transformers-ci.huggingface.cool"
DEFAULT_REPOSITORY = "huggingface/transformers"
USER_AGENT = "transformers-ci-mcp"
# A cold /failure/history search takes ~15-30s and is cached server-side once it
# finishes, even when this client has given up: fail fast and say "retry".
# The assertion sits in the message and in ``parsed``; the traceback's tail
# shows the test line. Callers ask for more when that is not enough.
TRACEBACK_TAIL_CHARS = 2000
TIMEOUT_SECONDS = float(os.getenv("TCI_DASHBOARD_TIMEOUT") or 45)
# merge_queue.MAX_NODEIDS on the server.
MAX_QUEUE_NODEIDS = 60
TRACE_ID = re.compile(r"[0-9a-fA-F]{1,32}")


INCOMPLETE = (
    "the dashboard's Tempo search failed or hit its limit for part of the window, "
    "so runs are missing: counts, periods and 'no failing run' cannot be trusted. "
    "Retry in a minute (the dashboard rebuilds it)"
)


class DashboardError(Exception):
    """The dashboard answered with an error, or could not be reached."""


Fetch = Callable[[str], tuple[int, str, bytes]]


def _timed_out(timeout: float) -> DashboardError:
    return DashboardError(
        f"the dashboard did not answer within {timeout:.0f}s. A cold test history "
        "search can take that long and is cached once it finishes: retry in a "
        "minute, or raise TCI_DASHBOARD_TIMEOUT"
    )


def _urlopen_fetch(
    url: str, timeout: float = TIMEOUT_SECONDS
) -> tuple[int, str, bytes]:
    request = Request(
        url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"}
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read()
            if response.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
            return response.status, response.headers.get("Content-Type", ""), body
    except HTTPError as error:
        return error.code, error.headers.get("Content-Type", ""), error.read()
    except (TimeoutError, socket.timeout) as error:
        raise _timed_out(timeout) from error
    except (URLError, OSError) as error:
        if isinstance(getattr(error, "reason", None), (TimeoutError, socket.timeout)):
            raise _timed_out(timeout) from error
        raise DashboardError(f"could not reach the dashboard: {error}") from error


def normalize_trace_id(value: str) -> str:
    """Tempo search drops leading zeros; the dashboard wants all 32 digits."""
    value = value.strip()
    if not TRACE_ID.fullmatch(value):
        raise ValueError(f"not a trace id: {value!r}")
    return value.lower().rjust(32, "0")


def validate_pr(pr: int | str) -> str:
    text = str(pr).strip().lstrip("#")
    if not re.fullmatch(r"[1-9][0-9]*", text):
        raise ValueError(f"not a pull request number: {pr!r}")
    return text


def validate_nodeid(nodeid: str) -> str:
    nodeid = nodeid.strip()
    if not nodeid or len(nodeid) > 2048 or any(ord(c) < 32 for c in nodeid):
        raise ValueError(
            "test_nodeid must be a pytest node id, e.g. tests/x.py::T::test"
        )
    return nodeid


class _Text(HTMLParser):
    """Visible text of an HTML page, for servers older than ?format=json."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in {"script", "style"}:
            self._skip += 1
        elif tag in {"br", "div", "p", "pre", "h1", "h2", "h3", "li", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self._skip:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def html_text(html: str) -> str:
    parser = _Text()
    parser.feed(html)
    return re.sub(r"\n{3,}", "\n\n", "".join(parser.parts)).strip()


def truncate(text: str, max_chars: int) -> dict[str, Any]:
    if len(text) <= max_chars:
        return {"text": text, "truncated": False, "total_chars": len(text)}
    return {
        "text": text[:max_chars],
        "truncated": True,
        "total_chars": len(text),
        "note": f"cut at {max_chars} of {len(text)} characters; raise max_chars to read more",
    }


_ELIDED = re.compile(r"\[\d+ chars\]")
_UNITTEST_NE = re.compile(r"^(?:AssertionError: )?(?P<a>.+?) != (?P<b>.+?)$", re.DOTALL)
_PYTEST_EQ = re.compile(
    r"^(?:AssertionError: )?assert (?P<a>.+?) == (?P<b>.+?)$", re.DOTALL
)
_DIFFERS = re.compile(
    r"^(?:AssertionError: )?(?:Lists|Tuples|Dicts|Sequences|Sets) differ: (?P<a>.+?) != (?P<b>.+?)$",
    re.DOTALL,
)


def parse_assertion(message: str) -> dict[str, Any] | None:
    """actual/expected from the common assertion shapes, else None.

    unittest's assertEqual prints ``first != second`` with the *actual* value
    first in transformers' tests (``assertEqual(output, EXPECTED)``), so the
    split is labelled by position and that convention is stated, not assumed
    silently. The raw message always stays alongside.
    """
    text = message.strip()
    if not text:
        return None
    if "Tensor-likes are not close" in text or "Tensor-likes are not equal" in text:
        summary = {}
        for key, pattern in (
            ("mismatched_elements", r"Mismatched elements: ([^\n]+)"),
            ("greatest_absolute_difference", r"Greatest absolute difference: ([^\n]+)"),
            ("greatest_relative_difference", r"Greatest relative difference: ([^\n]+)"),
        ):
            found = re.search(pattern, text)
            if found:
                summary[key] = found.group(1).strip()
        return {"kind": "tensor_mismatch", **summary}
    text, custom_message = _split_custom_message(text)
    first = text.split("\n\n", 1)[0]
    for kind, pattern in (
        ("sequence", _DIFFERS),
        ("pytest", _PYTEST_EQ),
        ("assert_equal", _UNITTEST_NE),
    ):
        found = pattern.match(first)
        if found:
            parsed = {
                "kind": kind,
                "actual": found.group("a").strip(),
                "expected": found.group("b").strip(),
                "note": "positional: left side is the first argument (by transformers "
                "convention the actual output), right side the expected value",
            }
            if _ELIDED.search(parsed["actual"] + parsed["expected"]):
                # unittest shortens long values to "[14 chars]"; its diff below
                # carries them whole: "- " lines are the first argument, "+ "
                # lines the second, "  " lines shared, "? " lines markers.
                full = _from_diff(text)
                if full:
                    parsed["actual"], parsed["expected"] = full
                    parsed["from_diff"] = True
                    parsed["note"] += (
                        "; rebuilt in full from unittest's diff (string values "
                        "appear without their quotes)"
                    )
                else:
                    parsed["elided"] = True
                    parsed["note"] += (
                        "; unittest elided part of the values ([N chars]): read "
                        "the full lines from exception_message"
                    )
            if custom_message is not None:
                parsed["custom_message"] = custom_message
            return parsed
    return None


_DIFF_PREFIXES = ("- ", "+ ", "  ", "? ")
_SINGLE_LINE_MSG = re.compile(r"(.* != .*?['\"\]\)}>]) : (.*)", re.DOTALL)


def _split_custom_message(text: str) -> tuple[str, str | None]:
    """Take off the msg of ``assertEqual(a, b, msg)``.

    unittest appends ``" : " + msg`` to its standard message: after the closing
    quote on one line (``'a' != 'b' : msg``), or after the diff's last line,
    on that line when the values do not end with a newline (``- Pe : msg``).
    Left in, it reads as part of the actual/expected value.
    """
    lines = text.split("\n")
    diff = [i for i, line in enumerate(lines) if i and line.startswith(_DIFF_PREFIXES)]
    if diff:
        last = diff[-1]
        body = lines[last][2:]
        if " : " in body and not lines[last].startswith("? "):
            content, _, start = body.partition(" : ")
            message = "\n".join([start, *lines[last + 1 :]])
            return "\n".join([*lines[:last], lines[last][:2] + content]), message
        if last + 1 < len(lines) and lines[last + 1].startswith(" : "):
            message = "\n".join([lines[last + 1][3:], *lines[last + 2 :]])
            return "\n".join(lines[: last + 1]), message
        return text, None
    found = _SINGLE_LINE_MSG.match(text)
    if found:
        return found.group(1), found.group(2)
    return text, None


def _from_diff(text: str) -> tuple[str, str] | None:
    lines = text.split("\n")[1:]
    if not any(line.startswith(("- ", "+ ")) for line in lines):
        return None
    actual = [line[2:] for line in lines if line.startswith(("- ", "  "))]
    expected = [line[2:] for line in lines if line.startswith(("+ ", "  "))]
    return "\n".join(actual), "\n".join(expected)


def expectations_key(device: dict[str, Any] | None) -> dict[str, Any] | None:
    """Add transformers' Expectations key, (device_type, (major, minor))."""
    if not device:
        return device
    version = device.get("major_minor")
    if device.get("type") in ("cuda", "rocm") and version:
        major, minor = version
        device["expectations_key"] = [device["type"], [major, minor]]
        device["expectations_key_python"] = f'("{device["type"]}", ({major}, {minor}))'
    return device


def output_periods(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Distinct failure outputs across runs, newest first: what changed when.

    Keyed on the parsed actual value when the message has one, else the whole
    message, so the same wrong output on every run reads as one period (steady
    drift) and alternating outputs as several (flaky or drifting).
    """
    periods: dict[str, dict[str, Any]] = {}
    for run in runs:
        message = run.get("exception_message")
        if not message:
            continue
        parsed = run.get("parsed") or {}
        key = parsed.get("actual") or message
        period = periods.get(key)
        if period is None:
            period = periods[key] = {
                "actual": key,
                "expected": parsed.get("expected"),
                "runs": 0,
                "first_seen": run["started_at"],
                "last_seen": run["started_at"],
                "devices": [],
                "example_trace_id": run.get("trace_id"),
            }
        period["runs"] += 1
        period["first_seen"] = min(period["first_seen"], run["started_at"])
        period["last_seen"] = max(period["last_seen"], run["started_at"])
        device = (run.get("device") or {}).get("expectations_key_python")
        if device and device not in period["devices"]:
            period["devices"].append(device)
    return sorted(periods.values(), key=lambda p: p["last_seen"], reverse=True)


class DashboardClient:
    def __init__(
        self,
        base_url: str | None = None,
        fetch: Fetch | None = None,
        timeout: float | None = None,
    ):
        self.base_url = (
            base_url or os.getenv("TCI_DASHBOARD_URL") or DEFAULT_URL
        ).rstrip("/")
        self.timeout = timeout or TIMEOUT_SECONDS
        self._fetch = fetch or (lambda url: _urlopen_fetch(url, self.timeout))

    # -- transport ---------------------------------------------------------

    def url(
        self, path: str, params: dict[str, Any] | list[tuple[str, Any]] | None = None
    ) -> str:
        query = urlencode(params, doseq=True) if params else ""
        return f"{self.base_url}{path}" + (f"?{query}" if query else "")

    def get_raw(self, path: str, params: Any = None) -> tuple[str, bytes]:
        status, content_type, body = self._fetch(self.url(path, params))
        if status >= 400:
            detail = body[:500].decode("utf-8", "replace").strip()
            try:
                parsed = json.loads(detail)
                detail = parsed.get("error") or parsed.get("status") or detail
            except (ValueError, AttributeError):
                pass
            raise DashboardError(f"{path} answered {status}: {detail}")
        return content_type, body

    def get_json(self, path: str, params: Any = None) -> Any:
        content_type, body = self.get_raw(path, params)
        try:
            return json.loads(body)
        except ValueError as error:
            raise DashboardError(
                f"{path} did not return JSON ({content_type or 'no content type'})"
            ) from error

    # -- pull requests -----------------------------------------------------

    def pr_ci_status(self, pr: int | str) -> dict[str, Any]:
        pr = validate_pr(pr)
        summary = self.get_json("/summary/pr", {"pr": pr})
        view = self.get_json("/pr-ci-view/data", {"pr": pr})
        lanes = view.get("lanes") or []
        return {
            "pr": pr,
            "dashboard_url": self.url("/pr-ci-view", {"pr": pr}),
            "latest_trace_run": summary.get("latest_run"),
            "lanes": lanes,
            "failing_tests": sum(len(lane.get("failures") or []) for lane in lanes),
        }

    def pr_rerun_status(self, pr: int | str) -> dict[str, Any]:
        return self.get_json("/rerun-failed/data", {"pr": validate_pr(pr)})

    def pr_merge_queue_history(self, pr: int | str, test_nodeids: list[str]) -> Any:
        nodeids = sorted({validate_nodeid(n) for n in test_nodeids})
        if not nodeids:
            raise ValueError("give at least one test_nodeid")
        if len(nodeids) > MAX_QUEUE_NODEIDS:
            raise ValueError(f"at most {MAX_QUEUE_NODEIDS} test ids per call")
        params = [("pr", validate_pr(pr))] + [("t", n) for n in nodeids]
        return self.get_json("/pr-ci-view/queue-history", params)

    def pr_labels(self, pr: int | str, repository: str = DEFAULT_REPOSITORY) -> Any:
        return self.get_json(
            "/pr-search/labels", {"pr": validate_pr(pr), "repository": repository}
        )

    def pr_diff(
        self,
        pr: int | str,
        repository: str = DEFAULT_REPOSITORY,
        max_chars: int = 60000,
    ) -> dict[str, Any]:
        _, body = self.get_raw(
            "/patch-view/data", {"pr": validate_pr(pr), "repository": repository}
        )
        diff = body.decode("utf-8", "replace")
        files = re.findall(r"^diff --git a/(\S+) b/", diff, flags=re.MULTILINE)
        return {
            "pr": str(pr),
            "repository": repository,
            "files": files,
            **truncate(diff, max_chars),
        }

    def pr_review_comments(
        self, pr: int | str, repository: str = DEFAULT_REPOSITORY
    ) -> Any:
        return self.get_json(
            "/patch-view/comments", {"pr": validate_pr(pr), "repository": repository}
        )

    # -- one failing test ---------------------------------------------------

    def _test_params(self, trace_id: str, test_nodeid: str) -> dict[str, str]:
        return {
            "trace_id": normalize_trace_id(trace_id),
            "test_nodeid": validate_nodeid(test_nodeid),
        }

    def test_failure(
        self,
        test_nodeid: str,
        trace_id: str | None = None,
        run_id: str | None = None,
        max_chars: int = TRACEBACK_TAIL_CHARS,
    ) -> dict[str, Any]:
        resolved = "trace_id"
        if not trace_id:
            trace_id, resolved = self._trace_for_run(test_nodeid, run_id)
        params = self._test_params(trace_id, test_nodeid)
        content_type, body = self.get_raw("/failure", {**params, "format": "json"})
        result: dict[str, Any] = {**params, "resolved_from": resolved}
        if "json" in content_type:
            data = json.loads(body)
            details = data.get("details") or []
            result["found"] = data.get("found", bool(details))
            result["status"] = "failed" if details else "no_failure_in_trace"
            for detail in details:
                parsed = parse_assertion(detail.get("exception_message") or "")
                if parsed:
                    detail["parsed"] = parsed
                trace = detail.get("exception_stacktrace") or ""
                if len(trace) > max_chars:
                    # The assertion is at the end of a traceback: keep the tail.
                    detail["exception_stacktrace"] = trace[-max_chars:]
                    detail["stacktrace_note"] = (
                        f"kept the last {max_chars} of {len(trace)} characters; "
                        "ask for more (max_chars / --traceback) if the tail is not enough"
                    )
                # Said once at the top already.
                if detail.get("test_nodeid") == result["test_nodeid"]:
                    del detail["test_nodeid"]
            result["details"] = details
            for key in ("environment", "device"):
                if key in data:
                    result[key] = data[key]
            result["device"] = expectations_key(result.get("device"))
        else:
            # A server from before ?format=json: fall back to the page's text.
            result["traceback_text"] = truncate(
                html_text(body.decode("utf-8", "replace")), max_chars
            )
        try:
            result["context"] = self.get_json("/failure/context", params)
        except DashboardError as error:
            result["context_error"] = str(error)
        try:
            result["markers"] = self.get_json("/failure/markers", params).get(
                "markers", []
            )
        except DashboardError as error:
            result["markers_error"] = str(error)
        context = result.get("context")
        if isinstance(context, dict):
            # Links the context block already carries.
            for detail in result.get("details") or []:
                for key, same in (("run_url", "run_url"), ("job_log_url", "job_url")):
                    if detail.get(key) and detail.get(key) == context.get(same):
                        del detail[key]
        result["dashboard_url"] = self.url("/test", params)
        return result

    def _trace_for_run(self, test_nodeid: str, run_id: str | None) -> tuple[str, str]:
        """(trace_id, how it was found). No run_id: the latest failing run."""
        if not run_id:
            history = self.test_history(test_nodeid, days=7)
            runs = history.get("runs") or []
            failed = [r for r in runs if r.get("outcome") != "passed"]
            if not failed and history.get("incomplete"):
                raise DashboardError(INCOMPLETE)
            if not failed:
                raise DashboardError(
                    f"no failing run of {test_nodeid} in the last 7 days "
                    f"({len(runs)} runs seen); pass a run_id or trace_id"
                )
            return failed[0]["trace_id"], "latest failing run in the last 7 days"
        # Most questions are about a recent run: a short search is much cheaper.
        # No wider: a multi-week search is heavy on Tempo's memory (14 days took
        # it from 4.6 to 13.8 GiB), and an older run is better found by trace id.
        incomplete = False
        for days in (3, 14):
            history = self.test_history(test_nodeid, days=days, run_id=run_id)
            incomplete = incomplete or bool(history.get("incomplete"))
            runs = history.get("runs")
            if runs:
                failed = [r for r in runs if r.get("outcome") != "passed"]
                return (failed or runs)[0]["trace_id"], f"run {run_id}"
        if incomplete:
            raise DashboardError(INCOMPLETE)
        raise DashboardError(
            f"no trace of {test_nodeid} in run {run_id} in the last 14 days; "
            "for an older run pass its trace_id (tci history --days N lists them)"
        )

    def test_history(
        self,
        test_nodeid: str,
        days: int = 7,
        scope: str = "all",
        run_id: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        params = {
            "test_nodeid": validate_nodeid(test_nodeid),
            "days": days,
            "scope": scope,
        }
        if run_id:
            params["run_id"] = run_id
        try:
            data = self.get_json("/failure/history", params)
        except DashboardError as error:
            if "did not return JSON" in str(error) or "answered 404" in str(error):
                raise DashboardError(
                    "this dashboard has no /failure/history yet: it ships with the "
                    "exporter change that added the MCP server (needs a deploy)"
                ) from error
            raise
        runs = data.get("runs") or []
        for run in runs:
            expectations_key(run.get("device"))
            parsed = parse_assertion(run.get("exception_message") or "")
            if parsed:
                run["parsed"] = parsed
        data["output_periods"] = output_periods(runs)
        if data.get("incomplete"):
            # Never let a failed search read as "no runs" / "never failed".
            data["warning"] = INCOMPLETE
        data["total_runs"] = len(runs)
        data["runs"] = runs[: max(1, limit)]
        data["returned_runs"] = len(data["runs"])
        return data

    def run_failures(
        self,
        run_id: str,
        job: str | None = None,
        include_passed: bool = False,
        limit: int = 500,
    ) -> dict[str, Any]:
        if not re.fullmatch(r"[0-9]+(:[0-9]+)?", run_id.strip()):
            raise ValueError("run_id must look like 47598193027 or 47598193027:1")
        params: dict[str, Any] = {
            "run_id": run_id.strip(),
            "format": "json",
            "limit": limit,
        }
        if job:
            params["job"] = job
        if include_passed:
            params["status"] = "all"
        try:
            return self.get_json("/run", params)
        except DashboardError as error:
            if "did not return JSON" in str(error):
                raise DashboardError(
                    "this dashboard's /run has no format=json yet (needs a deploy); "
                    "use project_health or pr_ci_status instead"
                ) from error
            raise

    def test_related_threads(self, trace_id: str, test_nodeid: str) -> Any:
        params = self._test_params(trace_id, test_nodeid)
        return self.get_json("/related-issues", {**params, "format": "json"})

    def test_fix_candidates(self, trace_id: str, test_nodeid: str) -> dict[str, Any]:
        params = self._test_params(trace_id, test_nodeid)
        probable = self.get_json(
            "/serge-actions/probable-fix", {**params, "format": "json"}
        )
        serge = self.get_json("/serge-actions/fix-prs", params)
        return {
            "probable_fix": probable.get("pr"),
            "serge_fix_prs": serge.get("prs") or [],
        }

    # -- project-wide views --------------------------------------------------

    def project_health(
        self,
        days: int = 14,
        category: str | None = None,
        model: str | None = None,
        job: str | None = None,
        search: str | None = None,
        signal: str | None = None,
        sticky_only: bool = False,
        include_cleared: bool = False,
        unclaimed_only: bool = False,
        limit: int = 50,
    ) -> dict[str, Any]:
        data = self.get_json("/project-health/rows", {"days": days})
        claims = data.get("claims") or {}
        rows = data.get("rows") or []
        needle = (search or "").lower()

        def keep(row: dict[str, Any]) -> bool:
            if category and row.get("category") != category:
                return False
            if model and row.get("model") != model:
                return False
            if job and row.get("job") != job:
                return False
            if sticky_only and not row.get("sticky"):
                return False
            if unclaimed_only and row.get("nodeid") in claims:
                return False
            if needle and needle not in (
                f"{row.get('nodeid', '')} {row.get('signal', '')}".lower()
            ):
                return False
            if signal and row.get("signal") != signal:
                return False
            return True

        candidates = [row for row in rows if keep(row)]
        matched = [r for r in candidates if include_cleared or not r.get("cleared")]
        matched.sort(
            key=lambda r: (-int(r.get("bad_days") or 0), -int(r.get("fails") or 0))
        )
        out = []
        for row in matched[: max(1, limit)]:
            row = {k: v for k, v in row.items() if k != "days"}
            claim = claims.get(row.get("nodeid"))
            if claim:
                row["claim"] = claim
            out.append(row)
        categories: dict[str, int] = {}
        for row in matched:
            name = str(row.get("category"))
            categories[name] = categories.get(name, 0) + 1
        return {
            "days": data.get("days"),
            "generated_at": data.get("generated_at"),
            "total_rows": len(rows),
            "matched_rows": len(matched),
            # Say so when a filter only matched tests that have since passed,
            # or an empty answer reads as "never failed".
            "hidden_cleared_rows": len(candidates) - len(matched),
            "returned_rows": len(out),
            "truncated": len(out) < len(matched),
            "matched_by_category": categories,
            "dashboard_url": self.url("/project-health"),
            "rows": out,
        }

    def project_health_trend(self, days: int = 14) -> Any:
        return self.get_json("/project-health/trend", {"days": days})

    def project_health_events(self, days: int = 14) -> Any:
        return self.get_json("/project-health/events", {"days": days})

    def branch_runs(
        self, days: int = 7, limit: int = 10, main_only: bool = False
    ) -> Any:
        params: dict[str, Any] = {"days": days, "limit": limit}
        if main_only:
            params["main"] = "1"
        return self.get_json("/branch-runs/rows", params)

    def mic_failures(
        self,
        days: int = 7,
        scope: str = "main",
        group: str = "model",
        sticky_only: bool = True,
        limit: int = 100,
    ) -> dict[str, Any]:
        data = self.get_json(
            "/mic/data",
            {
                "days": days,
                "scope": scope,
                "group": group,
                "sticky_only": "true" if sticky_only else "false",
            },
        )
        rows = data.get("rows") or []
        data["returned_rows"] = min(len(rows), max(1, limit))
        data["total_returned_by_server"] = len(rows)
        data["rows"] = rows[: max(1, limit)]
        data["dashboard_url"] = self.url("/mic")
        return data
