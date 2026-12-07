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


def test_parse_rebuilds_elided_values_from_the_diff():
    message = (
        "'The [14 chars] two tabby cats lying[5 chars]' != "
        "'The [14 chars] two cats lying[5 chars]'\n"
        "- The image features two tabby cats lying here\n"
        "?                       ------\n"
        "+ The image features two cats lying here\n"
    )
    parsed = c.parse_assertion(message)
    assert parsed["actual"] == "The image features two tabby cats lying here"
    assert parsed["expected"] == "The image features two cats lying here"
    assert parsed["from_diff"] is True
    # No diff to rebuild from: say the values are cut.
    parsed = c.parse_assertion(
        "Lists differ: ['Sim[41 chars]light'] != ['Sim[41 chars]2.5 5']\n\nFirst differing"
    )
    assert parsed["elided"] is True
    assert "elided" not in c.parse_assertion("'a' != 'b'")


def test_expectations_key_is_the_transformers_tuple():
    device = c.expectations_key(
        {"type": "cuda", "major_minor": [8, 6], "gpu": "NVIDIA A10G"}
    )
    assert device["expectations_key"] == ["cuda", [8, 6]]
    assert device["expectations_key_python"] == '("cuda", (8, 6))'
    assert "expectations_key" not in c.expectations_key(
        {"type": "unknown", "major_minor": None}
    )
    assert c.expectations_key(None) is None


def history_payload(runs):
    return (200, {"runs": runs})


def run(outcome, started, trace, message=""):
    row = {
        "outcome": outcome,
        "started_at": started,
        "trace_id": trace,
        "device": {"type": "cuda", "major_minor": [8, 6]},
    }
    if message:
        row["exception_message"] = message
    return row


def test_history_groups_output_periods_and_adds_device_keys():
    client, _ = make(
        {
            "/failure/history": history_payload(
                [
                    run("failed", 30, "3" * 32, "'calm' != 'stretch'"),
                    run("failed", 20, "2" * 32, "'calm' != 'stretch'"),
                    run("passed", 15, "1" * 32),
                    run("failed", 10, "0" * 32, "'waves' != 'stretch'"),
                ]
            )
        }
    )
    out = client.test_history(NODE)
    periods = out["output_periods"]
    assert [
        (p["actual"], p["runs"], p["first_seen"], p["last_seen"]) for p in periods
    ] == [
        ("'calm'", 2, 20, 30),
        ("'waves'", 1, 10, 10),
    ]
    assert periods[0]["devices"] == ['("cuda", (8, 6))']
    assert out["runs"][0]["parsed"]["expected"] == "'stretch'"
    assert out["runs"][0]["device"]["expectations_key"] == ["cuda", [8, 6]]


def test_failure_without_run_uses_latest_failing_run():
    client, fake = make(
        {
            "/failure/history": history_payload(
                [run("passed", 30, "9" * 32), run("failed", 20, TRACE, "x")]
            ),
            "/failure": (200, {"found": True, "details": [{"exception_message": "x"}]}),
            "/failure/context": (200, {}),
            "/failure/markers": (200, {"markers": []}),
        }
    )
    result = client.test_failure(NODE)
    assert result["trace_id"] == TRACE
    assert result["resolved_from"].startswith("latest failing run")
    assert "days=7" in fake.urls[0] and "run_id" not in fake.urls[0]


def test_failure_without_run_and_no_failure_says_so():
    client, _ = make(
        {"/failure/history": history_payload([run("passed", 1, "9" * 32)])}
    )
    with pytest.raises(c.DashboardError, match=r"no failing run .* \(1 runs seen\)"):
        client.test_failure(NODE)


def test_run_lookup_widens_three_then_fourteen_days():
    client, fake = make({"/failure/history": history_payload([])})
    with pytest.raises(c.DashboardError, match="last 14 days; .*trace_id"):
        client.test_failure(NODE, run_id="123")
    assert [u.split("days=")[1].split("&")[0] for u in fake.urls] == ["3", "14"]


def test_timeout_is_a_readable_error(monkeypatch):
    import socket

    def slow(request, timeout):
        assert timeout == 7
        raise socket.timeout("timed out")

    monkeypatch.setattr(c, "urlopen", slow)
    with pytest.raises(c.DashboardError, match="within 7s.*retry"):
        c.DashboardClient("https://d.test", timeout=7).pr_labels(1)


def test_cli_maps_commands_to_the_client(capsys):
    from transformersci.mcp import cli

    client, fake = make(
        {
            "/summary/pr": (200, {"latest_run": None}),
            "/pr-ci-view/data": (200, {"lanes": []}),
        }
    )
    args = cli._parser().parse_args(["pr", "5"])
    assert cli.run(args, client)["failing_tests"] == 0
    args = cli._parser().parse_args(["health", "--model", "sam", "--sticky"])
    assert args.model == "sam" and args.sticky


def test_cli_errors_go_to_stderr(capsys, monkeypatch):
    from transformersci.mcp import cli

    assert cli.main(["--url", "https://d.test", "pr", "abc"]) == 1
    assert "not a pull request number" in capsys.readouterr().err


def test_missing_extra_names_the_extra(monkeypatch, capsys):
    from transformersci import _scripts

    def missing(name):
        raise ModuleNotFoundError(
            "No module named 'huggingface_hub'", name="huggingface_hub"
        )

    monkeypatch.setattr(_scripts.importlib, "import_module", missing)
    monkeypatch.setattr(_scripts.sys, "argv", ["/bin/integration-failure-triage"])
    with pytest.raises(SystemExit) as exit_info:
        _scripts.integration_failure_triage()
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "integration-failure-triage needs the [agentic] extra" in err
    assert "transformers-ci[agentic]" in err


def test_incomplete_history_is_never_read_as_no_failures():
    client, _ = make({"/failure/history": (200, {"runs": [], "incomplete": True})})
    assert "cannot be trusted" in client.test_history(NODE)["warning"]
    with pytest.raises(c.DashboardError, match="cannot be trusted"):
        client.test_failure(NODE)
    with pytest.raises(c.DashboardError, match="cannot be trusted"):
        client.test_failure(NODE, run_id="123")
    complete, _ = make({"/failure/history": (200, {"runs": [], "incomplete": False})})
    assert "warning" not in complete.test_history(NODE)


def test_custom_assert_message_is_split_off():
    # assertEqual(output, EXPECTED, f"Decoded output: {output}"), values with no
    # trailing newline: unittest glues " : msg" onto the diff's last line.
    message = (
        "'Sure[30 chars]waters calm,\\nPe' != 'Sure[30 chars]waters stretch,\\nPe'\n"
        "  Sure, here is a haiku:\n"
        "- Silent waters calm,\n"
        "+ Silent waters stretch,\n"
        "- Pe : Decoded output: Sure, here is a haiku:"
    )
    parsed = c.parse_assertion(message)
    assert parsed["actual"] == "Sure, here is a haiku:\nSilent waters calm,\nPe"
    assert parsed["expected"] == "Sure, here is a haiku:\nSilent waters stretch,"
    assert parsed["custom_message"] == "Decoded output: Sure, here is a haiku:"
    single = c.parse_assertion("'calm' != 'stretch' : Decoded output: calm")
    assert (single["actual"], single["expected"]) == ("'calm'", "'stretch'")
    assert single["custom_message"] == "Decoded output: calm"
    assert "custom_message" not in c.parse_assertion("'a' != 'b'")


def test_cli_failure_is_lean_by_default(monkeypatch, capsys):
    from transformersci.mcp import cli

    seen = {}

    def fake(self, nodeid, trace, run, max_chars):
        seen["max_chars"] = max_chars
        return {"test_nodeid": nodeid, "parsed": {"actual": "a"}, "device": {}}

    monkeypatch.setattr(cli.DashboardClient, "test_failure", fake)
    assert cli.main(["failure", "tests/a.py::t", "--trace", "0" * 32]) == 0
    out = capsys.readouterr().out
    assert seen["max_chars"] == 2000
    assert "\n" not in out.strip()  # piped: one line
    assert (
        cli.main(["failure", "tests/a.py::t", "--traceback", "--fields", "parsed"]) == 0
    )
    assert seen["max_chars"] == 200000
    assert json.loads(capsys.readouterr().out) == {"parsed": {"actual": "a"}}
    assert cli.main(["failure", "tests/a.py::t", "--fields", "nope"]) == 1
    assert "top-level keys: test_nodeid, parsed, device" in capsys.readouterr().err


def test_select_fields_follows_dots_through_lists():
    from transformersci.mcp.cli import select_fields

    result = {"details": [{"parsed": {"actual": "a"}}, {"x": 1}], "device": {"k": 1}}
    assert select_fields(result, "details.parsed, device.k") == {
        "details.parsed": [{"actual": "a"}],
        "device.k": 1,
    }
