from transformersci.agentic import dashboard_source as ds
from transformersci.agentic import integration_failure_triage as itf

DAY = 86400
NODE = "tests/models/{m}/test_modeling_{m}.py::{c}IntegrationTest::test_{n}"


def row(
    model,
    n,
    *,
    fails=3,
    bad_days=5,
    sticky=True,
    job="run_models_gpu",
    cls=None,
    category="failure",
):
    nodeid = NODE.format(m=model, c=cls or model.title(), n=n)
    if cls == "":
        nodeid = f"tests/models/{model}/test_modeling_{model}.py::{model.title()}ModelTest::test_{n}"
    return {
        "category": category,
        "nodeid": nodeid,
        "job": job,
        "runner": "GPU",
        "model": model,
        "test": nodeid.split("::", 1)[1],
        "signal": "AssertionError",
        "trace_id": f"t-{model}-{n}",
        "run_id": "1:1",
        "fails": fails,
        "bad_days": bad_days,
        "days": [0, 1, 0, 2, 1, 1, 1],
        "last_seen": 106 * DAY + 50,
        "sticky": sticky,
    }


def page(rows, claims=None):
    return {
        "rows": rows,
        "first_day": 100 * DAY,
        "claims": claims or {},
        "importance": {
            "top": 25,
            "models": {"bert": {"rank": 1}, "llama": {"rank": 2}},
        },
    }


def test_eligible_rows_mirror_the_page_defaults_in_importance_order():
    rows = [
        row("gemma", "a", fails=99),
        row("llama", "b", fails=1),
        row("bert", "c", fails=2),
        row("bert", "d", fails=9),
        row("bert", "slow", category="slow"),
        row("bert", "notsticky", sticky=False),
        row("bert", "cpu", job="tests_torch"),
        row("bert", "unit", cls=""),
        row("bert", "fewdays", bad_days=2),
        row("bert", "human"),
        row("bert", "serge"),
        row("bert", "closed"),
    ]
    claims = {
        rows[9]["nodeid"]: {"state": "working", "login": "alice", "via": "agent"},
        rows[10]["nodeid"]: {"state": "working", "login": "serge", "via": "serge"},
        rows[11]["nodeid"]: {"state": "claimed", "issue_state": "closed"},
    }
    got = [
        r["nodeid"].rsplit("_", 1)[-1]
        for r in ds.eligible_rows(page(rows, claims), min_days=5)
    ]
    assert got == ["d", "closed", "serge", "c", "b", "a"]


def test_to_failure_matches_the_dataset_record_shape():
    p = page([row("bert", "x")])
    f = ds.to_failure(p, p["rows"][0], "Traceback...", "multi")
    assert (
        f["test"] == p["rows"][0]["nodeid"]
        and f["gpu"] == "multi"
        and f["model"] == "bert"
    )
    assert (
        f["days_seen"] == 5
        and f["first_seen"] == "1970-04-12"
        and f["latest_seen"] == "1970-04-17"
    )
    assert f["latest_trace"] == f["trace"] == "Traceback..." and f["importance"] == 1


def test_load_failures_reads_the_traceback_and_hardware():
    p = page([row("bert", "x"), row("llama", "y")])

    def fetch(url):
        if "/project-health/rows?days=7" in url:
            return p
        assert "format=json" in url
        if "llama" in url:
            raise OSError("tempo")
        return {
            "details": [
                {
                    "test_nodeid": p["rows"][0]["nodeid"],
                    "exception_stacktrace": "boom",
                    "exception_type": "AssertionError",
                    "exception_message": "Tensor-likes are not close!\n\nMismatched elements: 1",
                }
            ],
            "environment": {"hardware": "multi-gpu"},
        }

    failures, got = ds.load_failures("https://d", window=7, min_days=5, fetch=fetch)
    assert got is p
    assert [(f["model"], f["trace"], f["gpu"]) for f in failures] == [
        (
            "bert",
            "boom\nE   AssertionError: Tensor-likes are not close!\nE\nE   Mismatched elements: 1",
            "multi",
        ),
        ("llama", "AssertionError", "single"),
    ]


def failure(
    model,
    n,
    signal="AssertionError",
    key="Tensor-likes are not close!",
    importance=1,
    mode="output_mismatch",
):
    return {
        "model": model,
        "test": f"tests/models/{model}/t.py::C::{n}",
        "gpu": "single",
        "signal": signal,
        "message_key": key,
        "importance": importance,
        "failure_mode": mode,
        "terminal_exc": signal,
        "crash_site": "",
    }


def test_batch_targets_follow_the_pages_work_on_a_batch():
    pinned = {
        "bad_commit": "abc",
        "failures": [
            failure("llama", "a", importance=2),
            failure("llama", "b", importance=2),
        ],
    }
    report = {
        "clusters": {"abc": pinned},
        "unpinned": [
            failure("llama", "c", importance=2),  # same bucket, not pinned: no cluster
            failure("llama", "d", "OSError", "Can't load …/…", 2, "load_error"),
            failure("bert", "e"),
        ],
        "flaky": [failure("gemma", "f", importance=float("inf"))],
    }
    targets = ds.batch_targets(report)
    assert [(t["model"], len(t["failures"])) for t in targets] == [
        ("bert", 1),
        ("llama", 3),
        ("llama", 1),
        ("gemma", 1),
    ]
    mismatch = targets[1]
    assert (
        mismatch["label"]
        == "3 integration tests for model `llama` failing with `AssertionError: Tensor-likes are not close!`"
    )
    assert mismatch["kind"] == "model_failures" and mismatch["cluster"] is None
    assert itf.dispatch_category(mismatch) == "output_mismatch"
    assert itf.dispatch_category(targets[2]) == "load_error"


def test_a_batch_pinned_to_one_commit_keeps_its_evidence_and_big_batches_split():
    pinned = {
        "bad_commit": "abc",
        "failures": [failure("llama", "a"), failure("llama", "b")],
    }
    targets = ds.batch_targets({"clusters": {"abc": pinned}})
    assert targets[0]["cluster"] is pinned
    many = {"unpinned": [failure("bert", f"t{i:03d}") for i in range(130)]}
    assert [len(t["failures"]) for t in ds.batch_targets(many)] == [60, 60, 10]


def test_sync_keeps_entries_with_an_open_pr_and_drops_old_ones_without():
    a, b, c, d = (NODE.format(m="bert", c="Bert", n=n) for n in "abcd")
    claims = {
        a: {"state": "working", "login": "serge", "via": "serge", "since": 0},
        b: {
            "state": "working",
            "login": "serge",
            "via": "serge",
            "since": 0,
            "number": 5,
        },
        c: {"state": "working", "login": "serge", "via": "serge", "since": 0},
        d: {"state": "working", "login": "serge", "via": "serge", "since": 10 * DAY},
        "tests/x.py::y": {
            "state": "working",
            "login": "alice",
            "via": "agent",
            "since": 0,
        },
    }
    pr = {"number": 5, "html_url": "https://github.com/huggingface/transformers/pull/5"}
    drop, update = ds.sync_plan(page([], claims), [(pr, {a, b})], now=10 * DAY + 3600)
    assert drop == [c] and update == {5: (pr["html_url"], [a])}


def test_mark_chunks_and_never_raises():
    calls = []

    def post(url, token, body):
        calls.append(body)
        if len(calls) == 2:
            raise OSError("down")
        return {"done": body["tests"]}

    tests = [f"tests/t.py::t{i}" for i in range(150)]
    done = ds.mark(
        "https://serge",
        "tok",
        "start",
        tests,
        url="https://github.com/huggingface/transformers/pull/1",
        number=1,
        post=post,
    )
    assert len(calls) == 2 and done == tests[:100]
    assert calls[0] == {
        "action": "start",
        "tests": tests[:100],
        "url": "https://github.com/huggingface/transformers/pull/1",
        "number": 1,
    }


def test_mark_dispatched_links_the_open_pr_else_the_task(monkeypatch):
    marks = []
    monkeypatch.setattr(itf, "mint_serge_oidc_token", lambda: None)
    monkeypatch.setattr(itf, "poll_serge_task", lambda *a, **k: {"status": "running"})
    monkeypatch.setattr(ds, "mark", lambda *a, **k: marks.append((a, k)) or a[3])
    t1 = {
        "kind": "model_failures",
        "label": "one",
        "failures": [{"test": "tests/a.py::x", "gpu": "single"}],
    }
    t2 = {
        "kind": "model_failures",
        "label": "two",
        "failures": [{"test": "tests/b.py::y", "gpu": "multi"}],
    }
    t3 = {
        "kind": "model_failures",
        "label": "three",
        "failures": [{"test": "tests/c.py::z", "gpu": "single"}],
    }
    fp1, fp2 = itf.target_fingerprint(t1), itf.target_fingerprint(t2)
    itf.mark_dispatched(
        [t1, t2, t3],
        {fp1: "j1", fp2: "j2"},
        {fp1: 42},
        "huggingface/transformers",
        "https://serge.huggingface.tech",
        "tok",
    )
    assert [(a[3], k["url"], k["number"]) for a, k in marks] == [
        (["tests/a.py::x"], "https://github.com/huggingface/transformers/pull/42", 42),
        (
            ["tests/b.py::y"],
            "https://serge.huggingface.tech/tasks/huggingface/transformers/j2",
            None,
        ),
    ]


def test_mark_remints_an_expired_bearer_once():
    """The 2026-12-11 nightly: dispatch took 3h44m, so the bearer minted at the
    start was long expired when the marks were posted, and all ten got 401."""
    from urllib.error import HTTPError

    seen = []

    def post(serge_url, token, body):
        seen.append(token)
        if token == "old":
            raise HTTPError("u", 401, "Unauthorized", {}, None)
        return {"done": body["tests"]}

    tests = [f"tests/models/m/test_modeling_m.py::T::t{i}" for i in range(150)]
    done = ds.mark("http://s", "old", "start", tests, post=post, mint=lambda: "new")
    assert done == tests
    assert seen == ["old", "new", "new"]  # second chunk reuses the fresh bearer


def test_mark_does_not_retry_a_401_the_fresh_bearer_cannot_fix():
    from urllib.error import HTTPError

    calls = []

    def post(serge_url, token, body):
        calls.append(token)
        raise HTTPError("u", 401, "Unauthorized", {}, None)

    tests = ["tests/models/m/test_modeling_m.py::T::t"]
    assert (
        ds.mark("http://s", "old", "start", tests, post=post, mint=lambda: "new") == []
    )
    assert calls == ["old", "new"]
    calls.clear()
    assert (
        ds.mark("http://s", "tok", "start", tests, post=post, mint=lambda: None) == []
    )
    assert calls == ["tok"]


def test_mark_dispatched_leaves_tests_free_when_the_task_ended_without_a_pr(
    monkeypatch, capsys
):
    status = {
        "j-nofix": {"status": "no_fix"},
        "j-error": {"status": "error"},
        "j-running": {"status": "running"},
        "j-unknown": {},
        "j-published": {"status": "published"},
        "j-haspr": {"status": "no_fix"},
    }
    marks, polls = [], []
    monkeypatch.setattr(ds, "mark", lambda *a, **k: marks.append((a, k)) or a[3])
    monkeypatch.setattr(itf, "mint_serge_oidc_token", lambda: "fresh")

    def poll(serge_url, token, repo, job_id):
        polls.append((token, job_id))
        return status[job_id]

    monkeypatch.setattr(itf, "poll_serge_task", poll)
    targets = [
        {
            "kind": "model_failures",
            "label": job,
            "failures": [{"test": f"tests/{job}.py::x", "gpu": "single"}],
        }
        for job in status
    ]
    fps = [itf.target_fingerprint(t) for t in targets]
    itf.mark_dispatched(
        targets,
        dict(zip(fps, status)),
        {fps[-1]: 7},
        "huggingface/transformers",
        "https://serge.huggingface.tech",
        "old",
    )
    assert [a[3][0] for a, _ in marks] == [
        "tests/j-running.py::x",
        "tests/j-unknown.py::x",
        "tests/j-published.py::x",
        "tests/j-haspr.py::x",
    ]
    assert {a[1] for a, _ in marks} == {"fresh"}
    # A group with an open PR is marked without asking Serge.
    assert polls == [("fresh", job) for job in list(status)[:-1]]
    assert "marked 4 test(s) as Serge's; left 2 free" in capsys.readouterr().out
