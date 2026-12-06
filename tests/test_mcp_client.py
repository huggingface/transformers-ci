import json

import pytest

from transformersci.mcp import client as c

NODE = "tests/models/bert/test_modeling_bert.py::BertTest::test_x"
TRACE = "0f" * 16


class Fake:
    def __init__(self, routes):
        self.routes, self.urls = routes, []

    def __call__(self, url):
        self.urls.append(url)
        path = url.split("https://d.test", 1)[1].split("?", 1)[0]
        status, body = self.routes.get(path, (404, {"error": "nope"}))
        if isinstance(body, str):
            return status, "text/html", body.encode()
        return status, "application/json", json.dumps(body).encode()


def make(routes):
    fake = Fake(routes)
    return c.DashboardClient("https://d.test", fetch=fake), fake


def test_parse_assertion_shapes():
    parsed = c.parse_assertion(
        "AssertionError: 'Silent waters calm' != 'Silent waters stretch'"
    )
    assert parsed["actual"] == "'Silent waters calm'"
    assert parsed["expected"] == "'Silent waters stretch'"
    assert (
        c.parse_assertion("Lists differ: [1, 2] != [1, 3]\n\nFirst differing")["kind"]
        == "sequence"
    )
    assert c.parse_assertion("assert 3 == 4")["expected"] == "4"
    tensor = c.parse_assertion(
        "Tensor-likes are not close!\n\nMismatched elements: 3 / 10 (30.0%)\n"
        "Greatest absolute difference: 0.5 at index (0,)"
    )
    assert tensor["mismatched_elements"] == "3 / 10 (30.0%)"
    assert c.parse_assertion("RuntimeError: CUDA out of memory") is None


def test_failure_by_run_id_resolves_trace_and_parses():
    client, fake = make(
        {
            "/failure/history": (
                200,
                {
                    "runs": [
                        {"outcome": "passed", "trace_id": "1" * 32},
                        {"outcome": "failed", "trace_id": TRACE},
                    ]
                },
            ),
            "/failure": (
                200,
                {
                    "found": True,
                    "details": [
                        {
                            "exception_message": "'a' != 'b'",
                            "exception_stacktrace": "x" * 50,
                        }
                    ],
                    "environment": {"gpu_model": "NVIDIA A10G"},
                    "device": {"type": "cuda", "major_minor": [8, 6]},
                },
            ),
            "/failure/context": (200, {"run_id": "1:1"}),
            "/failure/markers": (200, {"markers": ["slow"]}),
        }
    )
    result = client.test_failure(NODE, run_id="47598193027", max_chars=10)
    assert result["trace_id"] == TRACE
    assert result["status"] == "failed"
    assert result["device"]["major_minor"] == [8, 6]
    [detail] = result["details"]
    assert detail["parsed"]["actual"] == "'a'"
    assert len(detail["exception_stacktrace"]) == 10 and "stacktrace_note" in detail
    assert result["markers"] == ["slow"]
    assert "run_id=47598193027" in fake.urls[0]


def test_failure_needs_a_key_and_validates():
    client, _ = make({})
    with pytest.raises(ValueError):
        client.test_failure(NODE)
    with pytest.raises(ValueError):
        client.test_failure(NODE, trace_id="not-hex")


def test_old_server_without_history_says_deploy():
    client, _ = make({"/failure/history": (200, "<html>grafana</html>")})
    with pytest.raises(c.DashboardError, match="needs a deploy"):
        client.test_history(NODE)


def test_failure_falls_back_to_html_text():
    client, _ = make(
        {
            "/failure": (
                200,
                "<html><style>x{}</style><h2>Traceback</h2><pre>boom</pre></html>",
            ),
            "/failure/context": (200, {}),
            "/failure/markers": (200, {"markers": []}),
        }
    )
    result = client.test_failure(NODE, trace_id="f" * 31)
    assert result["trace_id"] == "0" + "f" * 31
    assert result["traceback_text"]["text"] == "Traceback\nboom"


def test_project_health_filters_reports_counts_and_hidden_cleared():
    rows = [
        {
            "nodeid": "a",
            "model": "sam",
            "category": "failure",
            "cleared": True,
            "bad_days": 3,
            "days": [1],
        },
        {
            "nodeid": "b",
            "model": "sam",
            "category": "failure",
            "cleared": False,
            "bad_days": 1,
            "fails": 2,
        },
        {
            "nodeid": "c",
            "model": "sam",
            "category": "failure",
            "cleared": False,
            "bad_days": 5,
            "fails": 1,
        },
        {
            "nodeid": "d",
            "model": "bert",
            "category": "slow",
            "cleared": False,
            "bad_days": 9,
        },
    ]
    client, _ = make(
        {"/project-health/rows": (200, {"rows": rows, "claims": {"c": {"login": "x"}}})}
    )
    out = client.project_health(model="sam", limit=1)
    assert (out["total_rows"], out["matched_rows"], out["returned_rows"]) == (4, 2, 1)
    assert out["hidden_cleared_rows"] == 1
    assert out["rows"][0]["nodeid"] == "c" and out["rows"][0]["claim"] == {"login": "x"}
    assert "days" not in out["rows"][0]
    assert client.project_health(model="sam", unclaimed_only=True)["matched_rows"] == 1


def test_errors_surface_server_message():
    client, _ = make({"/rerun-failed/data": (400, {"error": "Invalid pull request"})})
    with pytest.raises(c.DashboardError, match="400: Invalid pull request"):
        client.pr_rerun_status(5)
    with pytest.raises(ValueError):
        client.pr_rerun_status("abc")


def test_diff_truncation_is_marked():
    diff = "diff --git a/x.py b/x.py\n" + "+" * 5000
    fake = lambda url: (200, "text/plain", diff.encode())  # noqa: E731
    out = c.DashboardClient("https://d.test", fetch=fake).pr_diff(1, max_chars=1000)
    assert (
        out["files"] == ["x.py"]
        and out["truncated"]
        and out["total_chars"] == len(diff)
    )


def test_server_registers_read_only_tools():
    pytest.importorskip("mcp")
    from transformersci.mcp.server import build_server

    server = build_server(make({})[0])
    tools = {t.name: t for t in server._tool_manager.list_tools()}
    assert {
        "test_failure",
        "test_history",
        "run_failures",
        "pr_ci_status",
        "project_health",
    } <= set(tools)
    assert all(t.annotations.read_only_hint for t in tools.values())
