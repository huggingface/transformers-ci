from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer
from urllib.request import urlopen

import pytest

from transformersci.otel import failure_causes, trace_exporter
from transformersci.otel.failure_causes import CauseStore, classify


def row(
    nodeid: str, trace_id: str = "t1", *, sticky: bool = True, last_seen: float = 1.0
) -> dict:
    return {
        "category": "failure",
        "nodeid": nodeid,
        "trace_id": trace_id,
        "sticky": sticky,
        "last_seen": last_seen,
    }


@pytest.mark.parametrize(
    ("message", "cause"),
    [
        # Real messages from main (2027-01-02).
        (
            "Could not extract specialized integer from data-dependent expression u1 (unhinted: u1).",
            "Export blocked by a data-dependent size",
        ),
        (
            "Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cuda:1!",
            "Tensors on different devices",
        ),
        (
            "'Glm4vMoeModel' object has no attribute 'hf_device_map'",
            "Model was never split (no hf_device_map)",
        ),
        (
            "Tensor on device cpu is not on the expected device meta!",
            "Meta tensor during offload",
        ),
        (
            "Tensor-likes are not close!\n\nMismatched elements: 2 / 36",
            "Output differs from expected value",
        ),
        ("No available kernel. Aborting execution.", "Other"),
        ("", "Other"),
    ],
)
def test_classify(message: str, cause: str) -> None:
    assert classify(message) == cause


def test_one_trace_read_serves_all_its_tests_and_only_sticky_ones() -> None:
    store, reads = CauseStore(), []

    def read(trace_id: str) -> dict[str, str]:
        reads.append(trace_id)
        return {"a": "Lists differ: [1] != [2]", "b": "out of memory"}

    store.want([row("a"), row("b"), row("c", "t2", sticky=False)])
    assert store.read_next(read) and not store.read_next(read)
    assert reads == ["t1"]
    assert store.snapshot() == {
        "a": "Output differs from expected value",
        "b": "Checkpoint too big for the runner",
    }


def test_a_test_is_read_again_only_for_a_newer_run_and_keeps_its_cause() -> None:
    store = CauseStore()
    store.want([row("a")])
    store.read_next(lambda _: {"a": "out of memory"})
    store.want([row("a")])
    assert not store.read_next(lambda _: pytest.fail("already read"))
    store.want([row("a", "t2")])
    assert store.snapshot()["a"] == "Checkpoint too big for the runner"
    store.read_next(lambda _: {"a": "boom"})
    assert store.snapshot()["a"] == "Other"


def test_a_test_failing_in_two_jobs_is_read_once_from_its_latest_run() -> None:
    store, reads = CauseStore(), []
    rows = [row("a", "new", last_seen=2.0), row("a", "old", last_seen=1.0)]
    for _ in range(2):
        store.want(rows)
        while store.read_next(lambda t: reads.append(t) or {"a": "boom"}):
            pass
    assert reads == ["new"]


def test_an_unreadable_trace_waits_and_does_not_block_the_others() -> None:
    store, clock = CauseStore(), [0.0]

    def read(trace_id: str) -> dict[str, str] | None:
        if trace_id == "bad":
            raise OSError("Tempo down")
        return {"b": "boom"}

    store.want([row("a", "bad"), row("b", "good")])
    assert store.read_next(read, lambda: clock[0])
    assert store.read_next(read, lambda: clock[0])
    assert store.snapshot() == {"b": "Other"}
    assert not store.read_next(read, lambda: clock[0])
    clock[0] = failure_causes.RETRY_SECONDS + 1
    assert store.read_next(lambda _: {"a": "boom"}, lambda: clock[0])
    assert store.snapshot() == {"b": "Other", "a": "Other"}


def test_messages_come_only_from_transformers_traces(monkeypatch) -> None:
    detail = {"test_nodeid": "a", "exception_message": "boom"}
    monkeypatch.setattr(trace_exporter, "get_trace", lambda _: {"spans": []})
    monkeypatch.setattr(trace_exporter, "extract_failure_details", lambda _: [detail])
    monkeypatch.setattr(trace_exporter, "trace_repository", lambda _: "other/repo")
    assert trace_exporter._failure_messages("1" * 32) is None
    monkeypatch.setattr(
        trace_exporter,
        "trace_repository",
        lambda _: trace_exporter.related_issues.REPOSITORY,
    )
    assert trace_exporter._failure_messages("1" * 32) == {"a": "boom"}


def test_rows_endpoint_adds_causes_to_cached_rows(monkeypatch) -> None:
    store = CauseStore()
    monkeypatch.setattr(failure_causes, "_store", store)
    monkeypatch.setattr(trace_exporter, "_ensure_cause_reader", lambda: None)
    monkeypatch.setattr(trace_exporter, "_project_health_cache", {})
    monkeypatch.setattr(
        trace_exporter.project_health,
        "build_rows",
        lambda *a, **k: {"rows": [row("tests/a.py::a")]},
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), trace_exporter.MetricsHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/project-health/rows?days=7"
        assert json.loads(urlopen(url).read())["causes"] == {}
        store.read_next(lambda _: {"tests/a.py::a": "out of memory"})
        assert json.loads(urlopen(url).read())["causes"] == {
            "tests/a.py::a": "Checkpoint too big for the runner"
        }
    finally:
        server.shutdown()
