"""Choosing one reviewer for a new Serge PR from the model's history."""

from __future__ import annotations

import datetime as dt
from collections import Counter

import pytest

from transformersci.agentic import integration_failure_triage as itf
from transformersci.agentic import pick_reviewer as pr

NOW = dt.datetime(2026, 12, 23, tzinfo=dt.timezone.utc)
TEST = "tests/models/blt/test_modeling_blt.py"
MODELING = "src/transformers/models/blt/modeling_blt.py"


def _target(path: str = TEST) -> dict:
    return {"label": "blt", "failures": [{"test": f"{path}::T::test_x", "gpu": "a10"}]}


def _thread(number, author, *, approved=(), reviewed=(), files=(TEST,), days=1) -> dict:
    return {
        "number": number,
        "author": author,
        "date": (NOW - dt.timedelta(days=days)).isoformat(),
        "review_decision": "approved" if approved else None,
        "review_decision_by": list(approved),
        "files_changed": list(files),
        "files_total": len(files),
        "outline": [
            {"source_type": "review", "author": who, "trust": pr.AUTHORITATIVE}
            for who in reviewed
        ],
    }


class FakeRelore:
    """Answers `search --file`, `search --author` and `thread` from a list of threads."""

    def __init__(self, threads, *, inactive=()):
        self.threads = {t["number"]: t for t in threads}
        self.inactive = set(inactive)
        self.calls: list[list[str]] = []

    def __call__(self, args, *, timeout):
        self.calls.append(args)
        if args[0] == "thread":
            return {"thread": self.threads[int(args[1])]}
        if "--author" in args:
            who = args[args.index("--author") + 1]
            return {"hits": [] if who in self.inactive else [{"number": 1}]}
        path = args[args.index("--file") + 1]
        return {
            "hits": [
                {"type": "pr", "number": n, "date": t["date"]}
                for n, t in self.threads.items()
                if path in t["files_changed"]
            ]
        }


@pytest.fixture
def relore(monkeypatch):
    def install(threads, **kwargs):
        fake = FakeRelore(threads, **kwargs)
        monkeypatch.setattr(pr, "_relore", fake)
        return fake

    monkeypatch.setattr(pr.time, "sleep", lambda seconds: None)
    return install


def _pick(load=None):
    return pr.pick(_target(), repo="o/r", load=Counter(load or {}), now=NOW)


def test_the_approver_comes_before_the_author(relore):
    relore([_thread(1, "writer", approved=["approver"], reviewed=["approver"])])
    assert _pick() == ("approver", ["approved #1"])


def test_recent_and_focused_work_counts_more(relore):
    relore(
        [
            _thread(1, "bot[bot]", approved=["old"], days=500),
            _thread(2, "bot[bot]", approved=["sweeper"], files=[TEST, *"abcdefgh"]),
            _thread(3, "bot[bot]", approved=["recent"]),
        ]
    )
    assert _pick()[0] == "recent"


def test_people_already_waiting_on_serge_prs_are_asked_less(relore):
    relore(
        [
            _thread(1, "bot[bot]", approved=["busy"], days=1),
            _thread(2, "bot[bot]", approved=["free"], days=5),
        ]
    )
    assert _pick()[0] == "busy"
    assert _pick({"busy": 3})[0] == "free"


def test_inactive_people_and_bots_are_skipped(relore):
    relore(
        [_thread(1, "active", approved=["gone"]), _thread(2, "x[bot]")],
        inactive=["gone"],
    )
    assert _pick()[0] == "active"


def test_a_thin_history_widens_to_files_that_change_with_it(relore):
    helper = "src/transformers/generation/utils.py"
    fake = relore(
        [
            _thread(1, "bot[bot]", files=[TEST, helper]),
            _thread(2, "bot[bot]", approved=["helper-reviewer"], files=[helper]),
        ]
    )
    assert _pick()[0] == "helper-reviewer"
    assert any(helper in call for call in fake.calls)


def test_a_full_history_is_not_widened(relore):
    helper = "src/transformers/generation/utils.py"
    fake = relore(
        [
            _thread(n, "x[bot]", approved=["a"], files=[TEST, helper])
            for n in range(1, pr.ENOUGH_THREADS + 1)
        ]
    )
    assert _pick()[0] == "a"
    assert not any(helper in call for call in fake.calls)


def test_a_failing_test_reads_the_model_source_history_too(relore):
    relore([_thread(1, "x[bot]", approved=["modeler"], files=[MODELING])])
    assert _pick()[0] == "modeler"


def test_related_files_ignore_hubs_and_sweeps():
    auto = "src/transformers/models/auto/auto_mappings.py"
    sweep = [TEST, *(f"src/f{i}.py" for i in range(pr.MAX_TOGETHER))]
    threads = [
        _thread(1, "a", files=[TEST, auto, "docs/blt.md"]),
        _thread(2, "a", files=sweep),
        _thread(3, "a", files=["src/unrelated.py", "src/other.py"]),
        _thread(4, "a", files=[TEST, "src/near.py"]),
    ]
    assert pr.related_files(threads, [TEST]) == ["src/near.py"]


def test_a_group_outside_models_uses_its_test_file():
    words, files = pr.group_files(_target("tests/generation/test_utils.py"))
    assert (words, files) == ("utils", ["tests/generation/test_utils.py"])


def test_only_open_serge_prs_count_as_load():
    waiting = [{"login": "a"}]
    pulls = [
        {"state": "open", "requested_reviewers": waiting},
        {"state": "closed", "requested_reviewers": waiting},
        {"state": "open", "requested_reviewers": None},
    ]
    assert pr.review_load(pulls) == Counter({"a": 1})


def test_one_run_spreads_its_picks(relore):
    relore(
        [
            _thread(1, "bot[bot]", approved=["first"], days=1),
            _thread(2, "bot[bot]", approved=["second"], days=10),
        ]
    )
    targets = [_target(), _target()]
    pr.assign(targets, repo="o/r", serge_pulls=[])
    assert [t["reviewer"] for t in targets] == ["first", "second"]


def test_an_outage_stops_after_one_set_of_retries(monkeypatch):
    calls = []
    monkeypatch.setattr(pr.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(pr, "_relore", lambda args, *, timeout: calls.append(args))
    targets = [_target(), _target()]
    pr.assign(targets, repo="o/r", serge_pulls=[])
    assert not any("reviewer" in t for t in targets)
    assert len(calls) == len(pr.RETRY_SECONDS) + 1


def _payload(target):
    return itf.build_task_payload(
        "o/r", "main", "ctx", "title", fingerprint="f" * 64, target=target
    )


def test_the_pick_reaches_serge_and_keeps_auto_merge_and_identity():
    target = _target() | {"kind": "model_failures"}
    before = (
        itf.target_fingerprint(target),
        itf.auto_merge_requested(target, existing_pr=None),
    )
    target["reviewer"] = "someone"
    assert _payload(target)["reviewers"] == ["someone"]
    assert before == (
        itf.target_fingerprint(target),
        itf.auto_merge_requested(target, existing_pr=None),
    )


def test_a_blamed_author_wins_over_the_pick(monkeypatch):
    monkeypatch.setattr(itf, "regression_reviewers", lambda target: ["blamed"])
    assert _payload(_target() | {"reviewer": "someone"})["reviewers"] == ["blamed"]
