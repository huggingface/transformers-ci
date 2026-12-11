"""Serge's own entries on Fix failures: the tests the nightly triage picked.

``POST /project-health/agent-work`` is machine-only. The nightly integration-
failure triage cannot hold a dashboard credential, so it calls serge with its
GitHub Actions OIDC token; serge verifies that token and relays here with the
dashboard's service token (``PYTEST_TRACE_EXPORTER_SERGE_DASHBOARD_TOKEN``, the
one ``/mic-jobs/progress`` takes).

Body: ``{"action": "start" | "stop", "tests": [node id, ...], "url": ...,
"number": ...}``. ``start`` records serge as working on each test
(``claims.working``, ``via='serge'``), with the PR when there is one; a test
someone else is already on is skipped, never taken over. ``stop`` frees the
tests serge holds. The worker is always ``serge``: the caller cannot name one.
"""

from __future__ import annotations

import hmac
import json
import re
from urllib.parse import urlsplit

from transformersci.otel import claims, rerun_actions

PATH = "/project-health/agent-work"
LOGIN = "serge"
VIA = "serge"
MAX_TESTS = 200
MAX_BODY = 64 * 1024
_NODEID = re.compile(r"tests/[\w./-]+\.py(::[\w\[\]().,:=+/ -]+)?")
_URL = re.compile(
    r"https://github\.com/huggingface/transformers/pull/[1-9][0-9]*"
    r"|https://serge\.huggingface\.tech/[\w./?=&-]*"
)


def parse(body: object) -> dict:
    """The validated request, or ValueError naming what is wrong."""
    if not isinstance(body, dict) or not set(body) <= {
        "action",
        "tests",
        "url",
        "number",
    }:
        raise ValueError("invalid_body")
    action = body.get("action")
    if action not in ("start", "stop"):
        raise ValueError("invalid_action")
    tests = body.get("tests")
    if (
        not isinstance(tests, list)
        or not 0 < len(tests) <= MAX_TESTS
        or not all(
            isinstance(t, str) and len(t) <= 500 and _NODEID.fullmatch(t) for t in tests
        )
        or any(".." in t.split("::", 1)[0].split("/") for t in tests)
    ):
        raise ValueError("invalid_tests")
    url = body.get("url") or ""
    if url and (not isinstance(url, str) or not _URL.fullmatch(url)):
        raise ValueError("invalid_url")
    number = body.get("number")
    if number is not None and (type(number) is not int or not 0 < number < 10**9):
        raise ValueError("invalid_number")
    return {
        "action": action,
        "tests": list(dict.fromkeys(tests)),
        "url": url,
        "number": number,
    }


def apply(request: dict, store: claims.Store | None = None) -> dict:
    store = store or claims.store()
    done, skipped = [], []
    for nodeid in request["tests"]:
        if request["action"] == "stop":
            (done if store.stop(nodeid, LOGIN) else skipped).append(nodeid)
            continue
        worker = store.working(nodeid)
        if worker and worker["login"] != LOGIN:
            skipped.append(nodeid)
            continue
        store.start(nodeid, LOGIN, VIA, number=request["number"], url=request["url"])
        done.append(nodeid)
    return {"status": "ok", "done": done, "skipped": skipped}


def handle(handler, method: str) -> bool:
    if urlsplit(handler.path).path != PATH:
        return False
    handler._request_route = PATH
    if method != "POST":
        handler._reply_json(405, {"error": "method_not_allowed"})
        return True
    configured = rerun_actions.serge_token()
    supplied = handler.headers.get("Authorization", "")
    if not configured or not hmac.compare_digest(supplied, "Bearer " + configured):
        handler._reply_json(401, {"error": "invalid_service_token"})
        return True
    try:
        length = int(handler.headers.get("Content-Length", "0"))
        if not 0 < length <= MAX_BODY:
            raise ValueError("invalid_body")
        request = parse(json.loads(handler.rfile.read(length)))
    except (ValueError, TypeError) as error:
        message = str(error) if str(error).startswith("invalid_") else "invalid_json"
        handler._reply_json(400, {"error": message})
        return True
    handler._reply_json(200, apply(request))
    return True
