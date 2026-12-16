"""auto_merge_sweep + the triage's auto-merge opt-in."""

from __future__ import annotations

import datetime
import os
import unittest
from unittest.mock import patch

from transformersci.agentic import auto_merge_sweep as am
from transformersci.agentic import integration_failure_triage as itf
from transformersci.agentic import serge_dispatch as sd

UTC = datetime.timezone.utc
T0 = datetime.datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
HEAD = "a" * 40
OWN = frozenset({"serge-merge[bot]"})
TEST = "tests/models/alpha/test_modeling_alpha.py::AlphaIntegrationTest::test_logits"


# ── failing_since ───────────────────────────────────────────────────────────


def _days(n: int) -> list[str]:
    """``n`` dates, newest first."""
    start = datetime.date(2026, 12, 15)
    return [(start - datetime.timedelta(days=i)).isoformat() for i in range(n)]


def _probe(statuses: dict[str, str | None], calls: list[str] | None = None):
    def probe(date: str) -> str | None:
        if calls is not None:
            calls.append(date)
        return statuses.get(date)

    return probe


class FailingSinceTest(unittest.TestCase):
    def test_finds_the_flip(self):
        dates = _days(100)
        statuses = {d: am.FAILED if i <= 40 else am.PASSED for i, d in enumerate(dates)}
        calls: list[str] = []
        res = am.failing_since(dates, _probe(statuses, calls))
        self.assertEqual(
            res,
            {
                "since": dates[40],
                "last_green": dates[41],
                "first_run": False,
                "exact": True,
            },
        )
        self.assertLess(len(calls), 20)  # gallop + bisect, not a day-by-day walk

    def test_absent_days_never_end_the_walk(self):
        # The reported bug: a walk that stopped at the first absent day said
        # "2026-04" for a test failing since Jan/Feb.
        dates = _days(90)
        statuses = {}
        for i, d in enumerate(dates):
            if i in (3, 4, 5, 20, 21, 22, 23):
                statuses[d] = None  # job crashed / test absent
            elif i <= 60:
                statuses[d] = am.FAILED
            else:
                statuses[d] = am.PASSED
        res = am.failing_since(dates, _probe(statuses))
        self.assertEqual(res["since"], dates[60])
        self.assertEqual(res["last_green"], dates[61])

    def test_absent_days_at_the_boundary(self):
        dates = _days(30)
        statuses = {d: am.FAILED for d in dates[:10]}
        statuses.update({d: None for d in dates[10:15]})
        statuses.update({d: am.PASSED for d in dates[15:]})
        res = am.failing_since(dates, _probe(statuses))
        self.assertEqual((res["since"], res["last_green"]), (dates[9], dates[15]))
        self.assertTrue(res["exact"])

    def test_absent_job_is_a_boundary_not_a_pass(self):
        # lw_detr: failing since its first nightly (2026-01-13); the days
        # before have no job at all. They must end the walk, not exhaust it.
        dates = _days(400)
        statuses = {d: am.FAILED if i <= 30 else am.ABSENT for i, d in enumerate(dates)}
        calls: list[str] = []
        res = am.failing_since(dates, _probe(statuses, calls))
        self.assertEqual(res["since"], dates[30])
        self.assertTrue(res["first_run"])
        self.assertIsNone(res["last_green"])
        self.assertLess(len(calls), 20)
        line = am.describe_since(TEST, res, False)
        self.assertIn("the first nightly that ran it", line)

    def test_failing_back_to_the_floor(self):
        dates = _days(50)
        res = am.failing_since(dates, _probe({d: am.FAILED for d in dates}))
        self.assertEqual(
            res,
            {
                "since": dates[-1],
                "last_green": None,
                "first_run": False,
                "exact": False,
            },
        )

    def test_not_failing_now(self):
        dates = _days(10)
        res = am.failing_since(dates, _probe({d: am.PASSED for d in dates}))
        self.assertIsNone(res)

    def test_probe_budget_gives_an_upper_bound(self):
        dates = _days(1000)
        calls: list[str] = []
        res = am.failing_since(
            dates, _probe({d: am.FAILED for d in dates}, calls), max_probes=5
        )
        self.assertIsNone(res["last_green"])
        self.assertLessEqual(len(calls), 5)

    def test_describe(self):
        line = am.describe_since(
            TEST,
            {"since": "2026-02-10", "last_green": "2026-02-09", "exact": True},
            True,
        )
        self.assertIn("failing since **2026-02-10**", line)
        self.assertIn("last passed on [2026-02-09]", line)
        floor = am.describe_since(
            TEST, {"since": "2024-10-03", "last_green": None, "exact": False}, False
        )
        self.assertIn("at least", floor)


class DatasetProbeTest(unittest.TestCase):
    def test_reads_failures_and_job_health(self):
        days = {
            "d1": {
                "model_results": {
                    "models_alpha": {
                        "error": False,
                        "success": 5,
                        "failures": {"single": [{"line": TEST}]},
                    }
                }
            },
            "d2": {
                "model_results": {
                    "models_alpha": {"error": False, "success": 5, "failures": {}}
                }
            },
            "d3": {
                "model_results": {
                    "models_alpha": {"error": True, "success": 0, "failures": {}}
                }
            },
            "d4": {"model_results": None},
            "d5": {
                "model_results": {
                    "models_beta": {"error": False, "success": 5, "failures": {}}
                }
            },
        }
        with patch.object(itf, "fetch_day", lambda date, cache_dir=None: days[date]):
            probe = am.dataset_probe(TEST)
            self.assertEqual(
                [probe(d) for d in ("d1", "d2", "d3", "d4", "d5")],
                [am.FAILED, am.PASSED, None, None, am.ABSENT],
            )


# ── decide ──────────────────────────────────────────────────────────────────


def _snap(**kw) -> am.PRSnapshot:
    base = {
        "number": 7,
        "title": "[serge] Fix alpha [eligible for auto-merge]",
        "author": am.SERGE_LOGIN,
        "head_sha": HEAD,
        "node_id": "PR_7",
        "body": f"fix\n<!-- serge-automerge: v1 eligible-at={T0.isoformat()} -->\n<!-- serge-tests: `{TEST}` -->",
        "draft": False,
        "labels": [am.LABEL],
        "files": ["tests/models/alpha/test_modeling_alpha.py"],
        "comments": [
            {"login": am.SERGE_LOGIN, "type": "Bot", "body": "candidate"},
            {
                "login": "serge-merge[bot]",
                "type": "Bot",
                "body": f"<!-- itf-automerge: pin head={HEAD} -->",
            },
        ],
        "reviews": [],
    }
    base.update(kw)
    return am.PRSnapshot(**base)


def _decide(snap, days=8.0):
    return am.decide(snap, T0 + datetime.timedelta(days=days), own_logins=OWN)


class DecideTest(unittest.TestCase):
    def test_ready_after_the_window(self):
        self.assertEqual(_decide(_snap()).action, "ready")

    def test_waits_inside_the_window(self):
        self.assertEqual(_decide(_snap(), days=3).action, "wait")

    def test_notice_on_the_last_day_once(self):
        self.assertEqual(_decide(_snap(), days=6.5).action, "notice")
        noticed = _snap()
        noticed.comments.append(
            {"login": "serge-merge[bot]", "type": "Bot", "body": am.notice_comment(T0)}
        )
        self.assertEqual(_decide(noticed, days=6.5).action, "wait")

    def test_first_sweep_pins(self):
        snap = _snap(
            comments=[{"login": am.SERGE_LOGIN, "type": "Bot", "body": "candidate"}]
        )
        self.assertEqual(_decide(snap, days=0.1).action, "pin")

    def test_not_serge_or_unlabelled_is_skipped(self):
        self.assertEqual(_decide(_snap(author="someone")).action, "skip")
        self.assertEqual(_decide(_snap(labels=[])).action, "skip")

    def test_human_comment_disqualifies(self):
        snap = _snap()
        snap.comments.append({"login": "ydshieh", "type": "User", "body": "hmm"})
        d = _decide(snap)
        self.assertEqual(d.action, "disqualify")
        self.assertIn("@ydshieh", d.reason)

    def test_bot_comments_are_not_objections(self):
        snap = _snap()
        snap.comments += [
            {"login": "github-actions[bot]", "type": "Bot", "body": "ci"},
            {"login": "HuggingFaceDocBuilderDev", "type": "User", "body": "docs"},
        ]
        self.assertEqual(_decide(snap).action, "ready")

    def test_approval_is_fine_changes_requested_is_not(self):
        self.assertEqual(
            _decide(
                _snap(
                    reviews=[{"login": "ydshieh", "type": "User", "state": "APPROVED"}]
                )
            ).action,
            "ready",
        )
        d = _decide(
            _snap(
                reviews=[
                    {"login": "ydshieh", "type": "User", "state": "CHANGES_REQUESTED"}
                ]
            )
        )
        self.assertEqual(d.action, "disqualify")

    def test_push_after_pin_disqualifies(self):
        d = _decide(_snap(head_sha="b" * 40))
        self.assertEqual(d.action, "disqualify")
        self.assertIn("moved", d.reason)

    def test_blocking_label_draft_and_files(self):
        self.assertEqual(_decide(_snap(labels=[am.LABEL, "WIP"])).action, "disqualify")
        self.assertEqual(_decide(_snap(draft=True)).action, "disqualify")
        self.assertEqual(
            _decide(_snap(files=["src/transformers/x.py"])).action, "disqualify"
        )

    def test_missing_serge_marker_disqualifies(self):
        self.assertEqual(_decide(_snap(body="no marker")).action, "disqualify")

    def test_someone_elses_pin_is_ignored(self):
        snap = _snap(
            comments=[
                {
                    "login": "mallory",
                    "type": "Bot",
                    "body": f"<!-- itf-automerge: pin head={HEAD} -->",
                }
            ]
        )
        self.assertEqual(_decide(snap, days=1).action, "pin")


GREEN = [{"name": "pr-ci", "status": "completed", "conclusion": "success"}]


class MergeBlockersTest(unittest.TestCase):
    def test_clear(self):
        self.assertEqual(
            am.merge_blockers(
                checks=GREEN, mergeable=True, shape_reasons=[], still_failing=True
            ),
            [],
        )

    def test_every_missing_input_blocks(self):
        out = am.merge_blockers(
            checks=[], mergeable=None, shape_reasons=None, still_failing=None
        )
        self.assertEqual(len(out), 4)

    def test_red_check_conflict_shape_and_passing_test(self):
        red = [{"name": "pr-ci", "status": "completed", "conclusion": "failure"}]
        out = am.merge_blockers(
            checks=red, mergeable=False, shape_reasons=["drift"], still_failing=False
        )
        self.assertEqual(len(out), 4)


# ── run ─────────────────────────────────────────────────────────────────────


class FakeGH:
    def __init__(self, snaps, *, mergeable=True, checks=None):
        self.snaps = {s.number: s for s in snaps}
        self.mergeable = mergeable
        self.checks = checks if checks is not None else GREEN
        self.comments: list[tuple[int, str]] = []
        self.unlabelled: list[int] = []
        self.enqueued: list[int] = []

    def labelled_pulls(self):
        return [{"number": n} for n in self.snaps]

    def snapshot(self, number):
        s = self.snaps[number]
        return s, {
            "mergeable": self.mergeable,
            "head": {"sha": s.head_sha},
            "base": {"sha": "base"},
        }

    def check_runs(self, sha):
        return self.checks

    def comment(self, number, body):
        self.comments.append((number, body))

    def unlabel(self, number, title):
        self.unlabelled.append(number)

    def enqueue(self, node_id, head_sha):
        self.enqueued.append(int(node_id.split("_")[1]))
        return True


LATEST_FAILING = {
    "models_alpha": {
        "error": False,
        "success": 5,
        "failures": {"single": [{"line": TEST}]},
    }
}


def _run(gh, mode, shape=(), max_merges=2):
    with patch.object(am, "shape_reasons", lambda g, pr, files: list(shape)):
        return am.run(
            gh,
            mode=mode,
            own_logins=OWN,
            now=T0 + datetime.timedelta(days=8),
            max_merges=max_merges,
            history=lambda tests: [f"`{t}`: failing since x" for t in tests],
            latest_results=lambda: LATEST_FAILING,
        )


class RunTest(unittest.TestCase):
    def test_dry_run_never_merges(self):
        gh = FakeGH([_snap()])
        done = _run(gh, "dry-run")
        self.assertEqual(gh.enqueued, [])
        self.assertEqual(done, {"would_merge": [7]})

    def test_mode_1_merges_with_a_comment(self):
        gh = FakeGH([_snap()])
        _run(gh, "1")
        self.assertEqual(gh.enqueued, [7])
        self.assertIn("merge queue", gh.comments[-1][1])

    def test_merge_cap(self):
        gh = FakeGH([_snap(number=n, node_id=f"PR_{n}") for n in (1, 2, 3)])
        _run(gh, "1", max_merges=2)
        self.assertEqual(len(gh.enqueued), 2)

    def test_shape_failure_disqualifies(self):
        gh = FakeGH([_snap()])
        _run(gh, "1", shape=["values move 3%"])
        self.assertEqual(gh.enqueued, [])
        self.assertEqual(gh.unlabelled, [7])

    def test_red_checks_wait_without_disqualifying(self):
        gh = FakeGH([_snap()], checks=[{"name": "pr-ci", "status": "in_progress"}])
        _run(gh, "1")
        self.assertEqual((gh.enqueued, gh.unlabelled), ([], []))

    def test_pin_comment_says_dry_run(self):
        snap = _snap(comments=[{"login": am.SERGE_LOGIN, "type": "Bot", "body": "c"}])
        gh = FakeGH([snap])
        _run(gh, "dry-run")
        body = gh.comments[0][1]
        self.assertIn(f"pin head={HEAD}", body)
        self.assertIn("Dry run", body)
        self.assertIn("failing since x", body)

    def test_disqualify_unlabels_and_comments(self):
        snap = _snap()
        snap.comments.append({"login": "ydshieh", "type": "User", "body": "no"})
        gh = FakeGH([snap])
        _run(gh, "1")
        self.assertEqual(gh.unlabelled, [7])
        self.assertIn("cancelled", gh.comments[0][1])


class ShapeRecheckTest(unittest.TestCase):
    """The merge side runs serge's own check on the merge-time diff."""

    OLD = (
        "def test_logits():\n    expected = Expectations(\n        {\n"
        "            (None, None): torch.tensor([0.9990, 0.1950]),\n"
        "        }\n    ).get_expectation()\n"
    )

    def _reasons(self, new):
        class G:
            def merge_base(self, base, head):
                return "mb"

            def file_at(inner, path, ref):
                return self.OLD if ref == "mb" else new

        return am.shape_reasons(
            G(), {"head": {"sha": HEAD}, "base": {"sha": "b"}}, ["tests/x/test_x.py"]
        )

    def test_runner_key_update_passes(self):
        new = self.OLD.replace(
            "            (None, None): torch.tensor([0.9990, 0.1950]),\n",
            "            (None, None): torch.tensor([0.9990, 0.1950]),\n"
            '            ("cuda", 8): torch.tensor([0.9988, 0.1952]),\n',
        )
        self.assertEqual(self._reasons(new), [])

    def test_generic_overwrite_fails(self):
        self.assertTrue(self._reasons(self.OLD.replace("0.9990", "0.9000")))


# ── triage opt-in ───────────────────────────────────────────────────────────


def _target(**kw):
    t = {"kind": "model_failures", "failure_mode": "output_mismatch", "failures": []}
    t.update(kw)
    return t


class AutoMergeRequestedTest(unittest.TestCase):
    def _req(self, target, existing_pr=None, mode="dry-run"):
        with patch.dict(os.environ, {"ITF_AUTO_MERGE": mode}):
            return itf.auto_merge_requested(target, existing_pr=existing_pr)

    def test_output_mismatch_new_pr(self):
        self.assertTrue(self._req(_target()))
        self.assertTrue(self._req(_target(), mode="1"))

    def test_off_by_default_and_on_typos(self):
        self.assertFalse(self._req(_target(), mode=""))
        self.assertFalse(self._req(_target(), mode="yes please"))

    def test_follow_up_other_category_and_regressions(self):
        self.assertFalse(self._req(_target(), existing_pr=12))
        self.assertFalse(self._req(_target(failure_mode="OOM")))
        self.assertFalse(self._req(_target(bracket={"good_day": "x"})))
        self.assertFalse(
            self._req(
                _target(kind="cluster", cluster={"bad_commit": "abc", "author": "dev"})
            )
        )

    def test_payload_field(self):
        with patch.dict(
            os.environ, {"ITF_AUTO_MERGE": "dry-run", "ITF_GRAFANA_URL": ""}
        ):
            yes = itf.build_task_payload(
                "o/r", "main", "ctx", "t", fingerprint="f" * 40, target=_target()
            )
            no = itf.build_task_payload(
                "o/r",
                "main",
                "ctx",
                "t",
                fingerprint="f" * 40,
                existing_pr=3,
                target=_target(),
            )
        self.assertIs(yes.get("auto_merge"), True)
        self.assertNotIn("auto_merge", no)

    def test_shared_builder_omits_false(self):
        p = sd.build_task_payload("o/r", "main", "i", "c", None, branch_prefix="x")
        self.assertNotIn("auto_merge", p)


if __name__ == "__main__":
    unittest.main()
