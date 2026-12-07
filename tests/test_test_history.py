import pytest

from transformersci.otel import test_history as th

NODE = "tests/models/mistral3/test_modeling_mistral3.py::Mistral3IntegrationTest::test_generate"


def attr(key, value):
    return {"key": key, "value": {"stringValue": value}}


def span(status, start, duration, message="", gpu="NVIDIA A10G", run="47598193027:1"):
    attributes = [
        attr("status", status),
        attr("pytest.nodeid", NODE),
        attr("cicd.pipeline.run.id", run),
        attr("vcs.ref.head.name", "main"),
        attr("transformers.test.job", "run_models_gpu"),
        attr("transformers.test.hardware", "single-gpu"),
        attr("transformers.test.runner.gpu_model", gpu),
    ]
    if message:
        attributes += [
            attr("exception.type", "AssertionError"),
            attr("exception.message", message),
        ]
    return {
        "spanID": f"{start}",
        "startTimeUnixNano": str(int(start * 1e9)),
        "durationNanos": str(int(duration * 1e9)),
        "attributes": attributes,
    }


def payload(*spans):
    return {
        "traces": [
            {"traceID": f"abc{index}", "spanSets": [{"spans": [s]}]}
            for index, s in enumerate(spans)
        ]
    }


def test_device_key_matches_expectations_shape():
    assert th.device_key("NVIDIA A10G") == {
        "type": "cuda",
        "major_minor": [8, 6],
        "gpu": "NVIDIA A10G",
    }
    assert th.device_key("gfx942 (MI300 series)")["major_minor"] == [9, 4]
    assert th.device_key("gfx950 (MI355 series)")["major_minor"] == [9, 5]
    assert th.device_key("", "cpu") is None
    assert th.device_key("Mystery GPU")["type"] == "unknown"


def test_query_scopes_and_run_filter():
    q = th.query(NODE, service_name="svc", repository="o/r", run_id="123", scope="main")
    assert f'span.pytest.nodeid = "{NODE}"' in q
    assert 'resource.cicd.pipeline.run.id =~ "123(:[0-9]+)?"' in q
    assert 'resource.vcs.ref.head.name = "main"' in q
    assert "resource.transformers.test.runner.gpu_model" in q
    with pytest.raises(ValueError):
        th.run_id_pattern('1" || true')


def test_fetch_orders_runs_and_counts_distinct_messages():
    day = 86400
    now = 10 * day
    by_window = {
        now - day: payload(span("error", now - 100, 30, "'a' != 'b'")),
        now - 2 * day: payload(
            span("error", now - day - 100, 30, "'c' != 'b'"),
            span("ok", now - day - 50, 0.001),
        ),
    }

    def search(traceql, start, end):
        return by_window.get(start, {"traces": []})

    body = th.fetch(NODE, search, service_name="s", repository="r", days=3, now=now)
    assert [r["outcome"] for r in body["runs"]] == ["failed", "passed", "failed"]
    assert body["counts"] == {"failed": 2, "passed": 1}
    assert body["distinct_messages"] == 2
    assert body["runs"][1]["may_be_skipped"] is True
    # A possible skip is not evidence the test last passed.
    assert body["last_passed_at"] is None
    assert body["last_failed_at"] == now - 100
    assert body["runs"][0]["device"]["major_minor"] == [8, 6]
    assert body["runs"][0]["trace_id"] == "abc0".rjust(32, "0")
    assert body["incomplete"] is False


def test_fetch_flags_skips_relative_to_real_runs():
    # PR CI's CPU job skips an @slow GPU test in ~0.1 s; the GPU runs take 90 s.
    day = 86400
    now = 10 * day
    window = payload(
        span("error", now - 400, 90, "'a' != 'b'"),
        span("ok", now - 300, 0.105),
        span("ok", now - 200, 0.002),
        span("error", now - 100, 120, "'a' != 'b'"),
    )

    def search(traceql, start, end):
        return window if start == now - day else {"traces": []}

    body = th.fetch(NODE, search, service_name="s", repository="r", days=1, now=now)
    assert body["counts"] == {"failed": 2, "passed": 2}
    assert body["may_be_skipped"] == 2
    assert body["last_passed_at"] is None


def test_fetch_keeps_fast_test_passes():
    # A test that always runs in 0.2 s has no slow runs to compare against.
    day = 86400
    now = 10 * day
    window = payload(span("ok", now - 200, 0.2), span("error", now - 100, 0.3, "x"))

    def search(traceql, start, end):
        return window if start == now - day else {"traces": []}

    body = th.fetch(NODE, search, service_name="s", repository="r", days=1, now=now)
    assert body["may_be_skipped"] == 0
    assert body["last_passed_at"] == now - 200


def test_fetch_marks_failed_search_incomplete():
    def search(traceql, start, end):
        raise OSError("tempo down")

    body = th.fetch(NODE, search, service_name="s", repository="r", days=2, now=1e6)
    assert body["incomplete"] is True and body["runs"] == []


def test_failed_window_is_retried_once():
    day = 86400
    now = 10 * day
    calls = []

    def search(traceql, start, end):
        calls.append(start)
        if start == now - day and calls.count(start) == 1:
            raise TimeoutError("cold")
        return payload(span("error", start + 10, 30, "'a' != 'b'"))

    body = th.fetch(NODE, search, service_name="s", repository="r", days=2, now=now)
    assert body["incomplete"] is False and body["failed_windows"] == 0
    assert len(body["runs"]) == 2
    assert calls.count(now - day) == 2  # retried, and only that window
    assert calls.count(now - 2 * day) == 1


def test_window_failing_twice_is_reported():
    def search(traceql, start, end):
        raise TimeoutError("down")

    body = th.fetch(NODE, search, service_name="s", repository="r", days=3, now=1e6)
    assert body["incomplete"] is True
    assert (body["failed_windows"], body["full_windows"]) == (3, 0)


def test_struggling_tempo_stops_the_build():
    # Tempo failing everything: give up after a few searches, retry nothing.
    calls = []

    def search(traceql, start, end):
        calls.append(start)
        raise TimeoutError("overloaded")

    body = th.fetch(NODE, search, service_name="s", repository="r", days=90, now=1e7)
    assert body["incomplete"] is True and body["gave_up"] is True
    assert body["failed_windows"] == 90
    # The workers already in flight may finish, nothing new starts after that.
    assert len(calls) < th.MAX_FAILED_WINDOWS + th.SEARCH_WORKERS


def test_build_stops_at_its_deadline():
    ticks = iter(range(0, 10_000, 100))  # every clock read is 100 s later
    calls = []

    def search(traceql, start, end):
        calls.append(start)
        return {"traces": []}

    body = th.fetch(
        NODE,
        search,
        service_name="s",
        repository="r",
        days=30,
        now=1e7,
        clock=lambda: next(ticks),
    )
    assert body["gave_up"] is True and body["incomplete"] is True
    assert len(calls) < 30


def test_healthy_build_does_not_give_up():
    body = th.fetch(
        NODE,
        lambda q, s, e: {"traces": []},
        service_name="s",
        repository="r",
        days=14,
        now=1e7,
    )
    assert body["gave_up"] is False and body["incomplete"] is False
