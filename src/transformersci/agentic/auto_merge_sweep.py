"""Daily sweep over serge PRs labelled ``auto-merge-candidate``.

Plan: ``docs/plans/serge-auto-merge-2026-12-16.md`` in transformers-ci-playbooks.
serge labels a PR when the triage asked for it and the patch is a runner-key
value update within drift (serge ``reviewbot/auto_merge.py``). This sweep owns
everything after that: the 7-day objection window, the reasons to hand a PR
back to normal review, and the merge itself.

Per labelled PR, in order:

1. **pin**: the first sweep records the head SHA in a comment, with when each
   target test started failing (:func:`failing_since`). serge cannot write the
   SHA itself: its PR body exists before its commit does.
2. **disqualify**: remove the label and title tag, and say why, when a human
   commented or reviewed (approvals excepted), someone pushed past the pin, a
   blocking label appeared, the PR went draft, or it touches files outside
   ``tests/``. The PR is not closed; it goes back to normal review.
3. **notice**: one comment a day before the window ends.
4. **merge**: after the window, re-check what a merge depends on (checks green,
   no conflict, serge's shape check on the merge-time diff, the test still
   failing on the latest nightly) and enqueue the PR in the merge queue.

The serge label is necessary, not sufficient. The merge identity has a ruleset
bypass on review, which GitHub cannot scope to labelled PRs, so every condition
above is re-checked here before every merge.

Modes (``$ITF_AUTO_MERGE``): ``off`` does nothing, ``dry-run`` pins,
disqualifies and comments but never merges, ``1`` merges. ``--no-write`` prints
the plan and writes nothing, in any mode.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field

from .github_api import _API, _get_json, gh_headers, is_bot_login

LABEL = "auto-merge-candidate"
TITLE_TAG = "[eligible for auto-merge]"
SERGE_LOGIN = "sergereview[bot]"
WINDOW = datetime.timedelta(days=7)
NOTICE_BEFORE = datetime.timedelta(days=1)
DEFAULT_MAX_MERGES = 2
BLOCKING_LABELS = frozenset({"do not merge", "do-not-merge", "wip", "work in progress"})

_SERGE_MARKER_RE = re.compile(r"<!-- serge-automerge: (v\d+) eligible-at=(\S+) -->")
_PIN_RE = re.compile(r"<!-- itf-automerge: pin head=([0-9a-f]{40}) -->")
_NOTICE_MARK = "<!-- itf-automerge: notice -->"
_PR_TESTS_MARKER_RE = re.compile(r"<!-- serge-tests: (.*?) -->")
_PR_TEST_RE = re.compile(r"`(tests/[^`\s]+?\.py::[^`\s]+)`")

CI_DATASET_TREE = (
    "https://huggingface.co/datasets/hf-internal-testing/transformers_daily_ci"
    "/tree/main/{date}/ci_results_run_models_gpu"
)


# ─────────────────────────────────────────────────────────────────────────────
# Failing since — from the daily CI dataset, one probe per day looked at.
# ─────────────────────────────────────────────────────────────────────────────

FAILED = "failed"
PASSED = "passed"
# The test's job is not in the day's results at all: the model was not in CI
# yet. A boundary like a pass, but not a pass: eomt_dinov3 has no job before
# 2026-01, and treating those days as "no information" walked them one by one
# until the probe budget ran out.
ABSENT = "absent"
DEFAULT_MAX_PROBES = 24


def failing_since(
    dates: list[str],
    probe: Callable[[str], str | None],
    *,
    max_probes: int = DEFAULT_MAX_PROBES,
) -> dict | None:
    """When a test started failing, from ``dates`` (newest first).

    ``probe(date)`` answers ``failed``, ``passed``, ``absent`` (the job is not
    in that day's results: the model was not in CI yet), or ``None`` when that
    day says nothing (the job crashed). A ``None`` day never ends the walk. That is the bug this replaces: a walk that stopped
    at the first day the test was *absent* reported ``2026-04`` for tests that
    had failed since January and February.

    Gallops back (1, 2, 4, … days) until a ``passed`` or ``absent`` day, then
    bisects between it and the oldest ``failed`` day seen. Returns ``None``
    when the newest informative day is not a failure, else ``{"since",
    "last_green", "first_run", "exact"}``:

    * ``exact``: a boundary and a failure were found with no informative day
      between them;
    * ``first_run``: the boundary is ``absent``, so the test has failed since
      the first nightly that ran it;
    * ``last_green`` is ``None`` when no pass was found back to the dataset
      floor or within ``max_probes``; ``since`` is then an upper bound
      ("failing since at least").

    A bisection finds *a* flip, not every one: a flaky stretch between probed
    days can hide an earlier green day. The comment says "last passed", which
    holds; it never claims "failed every day since"."""
    cache: dict[int, str | None] = {}

    def at(i: int) -> str | None:
        if i not in cache:
            cache[i] = probe(dates[i])
        return cache[i]

    def first_informative(start: int, stop: int, step: int) -> tuple[int, str] | None:
        i = start
        while (i < stop) if step > 0 else (i > stop):
            if i not in cache and len(cache) >= max_probes:
                return None
            r = at(i)
            if r is not None:
                return i, r
            i += step
        return None

    n = len(dates)
    hit = first_informative(0, n, 1)
    if hit is None or hit[1] != FAILED:
        return None
    red, green, step = hit[0], None, 1
    while red < n - 1:
        hit = first_informative(min(red + step, n - 1), n, 1)
        if hit is None:
            break
        if hit[1] == FAILED:
            red, step = hit[0], step * 2
        else:  # PASSED or ABSENT
            green = hit[0]
            break
    if green is None:
        return {
            "since": dates[red],
            "last_green": None,
            "first_run": False,
            "exact": False,
        }
    lo, hi, exact = red, green, True
    while hi - lo > 1:
        mid = (lo + hi) // 2
        hit = first_informative(mid, hi, 1) or first_informative(mid - 1, lo, -1)
        if hit is None:
            exact = len(cache) < max_probes
            break
        if hit[1] == FAILED:
            lo = hit[0]
        else:
            hi = hit[0]
    first_run = at(hi) == ABSENT
    return {
        "since": dates[lo],
        "last_green": None if first_run else dates[hi],
        "first_run": first_run,
        "exact": exact,
    }


def dataset_probe(
    test: str, cache_dir: str | None = None
) -> Callable[[str], str | None]:
    """A :func:`failing_since` probe over ``model_results.json`` (~1.5 MB/day).

    ``failed`` when the test is in the day's failure list; ``passed`` when its
    job ran and the test is not listed; ``absent`` when the job is not in the
    results at all; ``None`` when the file is missing or the job crashed. "Not listed" includes skipped, so the caller confirms the final
    green day with :func:`confirm_passed` before calling it a pass."""
    from .integration_failure_triage import (
        _failing_and_healthy,
        fetch_day,
        results_key_for_test,
    )

    job = results_key_for_test(test)

    def probe(date: str) -> str | None:
        results = (fetch_day(date, cache_dir=cache_dir) or {}).get("model_results")
        if not results:
            return None
        failing, healthy = _failing_and_healthy(results)
        if test in failing:
            return FAILED
        if job in healthy:
            return PASSED
        return None if job in results else ABSENT

    return probe


def confirm_passed(
    test: str, date: str, shas: dict[str, dict[str, str]], cache_dir: str | None = None
) -> bool:
    """Whether the collated report (~25 MB) shows ``test`` as ``passed`` on
    ``date``, on either machine. ``skipped`` and ``absent`` are not passes."""
    from .integration_failure_triage import collated_test_status

    for gpu, sha in (shas.get(date) or {}).items():
        if collated_test_status(date, gpu, sha, test, cache_dir=cache_dir) == PASSED:
            return True
    return False


def describe_since(test: str, result: dict | None, confirmed: bool) -> str:
    if result is None:
        return f"`{test}`: not failing on the latest nightly"
    if result.get("first_run"):
        return f"`{test}`: failing since **{result['since']}**, the first nightly that ran it"
    if result["last_green"] is None:
        return f"`{test}`: failing since at least **{result['since']}** (no pass found earlier)"
    green = result["last_green"]
    link = CI_DATASET_TREE.format(date=green)
    passed = "last passed" if confirmed else "last not reported failing"
    return (
        f"`{test}`: failing since **{result['since']}**, {passed} on [{green}]({link})"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Decision — pure, over a snapshot of one PR.
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class PRSnapshot:
    number: int
    title: str
    author: str
    head_sha: str
    node_id: str
    body: str
    draft: bool
    labels: list[str]
    files: list[str]
    # [{"login", "type", "body", "created_at"}], issue comments in order
    comments: list[dict] = field(default_factory=list)
    # [{"login", "type", "state"}]
    reviews: list[dict] = field(default_factory=list)


@dataclass
class Decision:
    action: str  # skip | pin | disqualify | wait | notice | ready
    reason: str = ""
    pinned: str | None = None
    eligible_at: datetime.datetime | None = None


def _is_machine(login: str, kind: str, own: frozenset[str]) -> bool:
    return kind == "Bot" or is_bot_login(login) or login in own


def tests_of(body: str) -> list[str]:
    m = _PR_TESTS_MARKER_RE.search(body or "")
    found = _PR_TEST_RE.findall(m.group(1) if m else (body or ""))
    return sorted(set(found))


def decide(
    pr: PRSnapshot, now: datetime.datetime, *, own_logins: frozenset[str]
) -> Decision:
    """What to do with one PR this sweep. ``ready`` means only that the
    window passed with nothing against it; the caller still runs the
    merge-time checks (:func:`merge_blockers`)."""
    if pr.author != SERGE_LOGIN or LABEL not in pr.labels:
        return Decision("skip", "not a labelled serge PR")
    m = _SERGE_MARKER_RE.search(pr.body or "")
    if not m:
        return Decision("disqualify", "the PR body has no serge auto-merge marker")
    try:
        eligible_at = datetime.datetime.fromisoformat(m.group(2))
    except ValueError:
        return Decision("disqualify", "the serge auto-merge marker does not parse")

    pinned = None
    for c in pr.comments:
        if c["login"] in own_logins:
            pm = _PIN_RE.search(c.get("body") or "")
            if pm:
                pinned = pm.group(1)
                break

    for c in pr.comments:
        if not _is_machine(c["login"], c.get("type", ""), own_logins):
            return Decision(
                "disqualify", f"@{c['login']} commented", pinned, eligible_at
            )
    for r in pr.reviews:
        if _is_machine(r["login"], r.get("type", ""), own_logins):
            continue
        if r.get("state") not in ("APPROVED", "DISMISSED"):
            return Decision(
                "disqualify",
                f"@{r['login']} reviewed ({r.get('state')})",
                pinned,
                eligible_at,
            )
    blocking = sorted(lb for lb in pr.labels if lb.lower() in BLOCKING_LABELS)
    if blocking:
        return Decision("disqualify", f"labelled {blocking[0]!r}", pinned, eligible_at)
    if pr.draft:
        return Decision("disqualify", "the PR is a draft", pinned, eligible_at)
    outside = [p for p in pr.files if not p.startswith("tests/")]
    if outside or not pr.files:
        return Decision(
            "disqualify",
            f"the PR changes files outside tests/ ({outside[:1]})",
            pinned,
            eligible_at,
        )
    if pinned is None:
        return Decision("pin", "", None, eligible_at)
    if pr.head_sha != pinned:
        return Decision(
            "disqualify",
            f"the branch moved from {pinned[:8]} to {pr.head_sha[:8]}",
            pinned,
            eligible_at,
        )
    due = eligible_at + WINDOW
    if now < due:
        noticed = any(_NOTICE_MARK in (c.get("body") or "") for c in pr.comments)
        if now >= due - NOTICE_BEFORE and not noticed:
            return Decision("notice", "", pinned, eligible_at)
        return Decision(
            "wait", f"window ends {due:%Y-%m-%d %H:%M} UTC", pinned, eligible_at
        )
    return Decision("ready", "", pinned, eligible_at)


def merge_blockers(
    *,
    checks: list[dict],
    mergeable: bool | None,
    shape_reasons: list[str] | None,
    still_failing: bool | None,
) -> list[str]:
    """Why a ``ready`` PR must not merge now. Each input is ``None`` when it
    could not be read, which blocks: nothing merges on missing evidence.

    ``still_failing`` False is not a disqualification: the triage's stale
    retirement closes a PR whose test passes again."""
    out: list[str] = []
    if not checks:
        out.append("no check runs reported on the head commit")
    else:
        bad = [
            c.get("name", "?")
            for c in checks
            if c.get("status") != "completed"
            or c.get("conclusion") not in ("success", "neutral", "skipped")
        ]
        if bad:
            out.append(f"checks not green: {', '.join(sorted(bad)[:3])}")
    if mergeable is None:
        out.append("GitHub has not computed mergeability")
    elif not mergeable:
        out.append("the PR has conflicts")
    if shape_reasons is None:
        out.append("could not re-run serge's shape check")
    elif shape_reasons:
        out.append(
            "serge's shape check fails on the merge-time diff: " + shape_reasons[0]
        )
    if still_failing is None:
        out.append("could not read the latest nightly")
    elif not still_failing:
        out.append("the target tests pass on the latest nightly")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Comments
# ─────────────────────────────────────────────────────────────────────────────


def pin_comment(
    head_sha: str, due: datetime.datetime, since_lines: list[str], mode: str
) -> str:
    lines = [
        f"Auto-merge: pinned at `{head_sha[:12]}`. The target tests:",
        "",
        *[f"- {ln}" for ln in since_lines],
        "",
    ]
    if mode == "1":
        lines.append(
            f"This PR will be merged on or after **{due:%Y-%m-%d}** unless someone "
            f"comments, requests changes, pushes, or removes the `{LABEL}` label."
        )
    else:
        lines.append(
            "**Dry run:** auto-merge is not switched on yet, so this PR will "
            "**not** be merged automatically, whatever the date above says. "
            "Review it as usual."
        )
    lines += ["", f"<!-- itf-automerge: pin head={head_sha} -->"]
    return "\n".join(lines)


def notice_comment(due: datetime.datetime) -> str:
    return (
        f"Auto-merge: this PR will be merged on or after **{due:%Y-%m-%d %H:%M} UTC**. "
        f"Comment, request changes, or remove the `{LABEL}` label to stop it.\n\n"
        + _NOTICE_MARK
    )


def disqualify_comment(reason: str) -> str:
    return (
        f"Auto-merge cancelled: {reason}. This PR is back in normal review; "
        f"the `{LABEL}` label was removed."
    )


def merge_comment(head_sha: str) -> str:
    return (
        f"Auto-merge: the 7-day window passed with no objection, checks are green, "
        f"and the merge-time diff still passes serge's shape check. Adding "
        f"`{head_sha[:12]}` to the merge queue."
    )


def untagged_title(title: str) -> str:
    return title.replace(f" {TITLE_TAG}", "").replace(TITLE_TAG, "").strip()


# ─────────────────────────────────────────────────────────────────────────────
# GitHub I/O
# ─────────────────────────────────────────────────────────────────────────────


class GitHub:
    def __init__(self, repo: str, token: str | None, *, write: bool):
        self.repo = repo
        self.token = token
        self.write = write
        self.headers = gh_headers(token)

    def _get_all(self, path: str, what: str) -> list[dict] | None:
        out: list[dict] = []
        page = 1
        while True:
            sep = "&" if "?" in path else "?"
            data = _get_json(
                f"{_API}{path}{sep}per_page=100&page={page}", self.headers, what
            )
            if data is None:
                return None
            items = data.get("check_runs") if isinstance(data, dict) else data
            if not items:
                return out
            out.extend(items)
            if len(items) < 100:
                return out
            page += 1

    def _send(self, method: str, path: str, body: dict | None) -> dict | None:
        if not self.write:
            print(
                f"      (no-write) {method} {path} {json.dumps(body)[:200]}", flush=True
            )
            return {}
        url = path if path.startswith("http") else f"{_API}{path}"
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            url, data=data, headers=self.headers, method=method
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read().decode("utf-8") or "{}"
                return json.loads(raw)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            print(f"      warning: {method} {path}: {e.code} {detail}", flush=True)
        except urllib.error.URLError as e:
            print(f"      warning: {method} {path}: {e.reason}", flush=True)
        return None

    def labelled_pulls(self) -> list[dict]:
        q = urllib.parse.quote(f"repo:{self.repo} is:pr is:open label:{LABEL}")
        data = _get_json(
            f"{_API}/search/issues?q={q}&per_page=100", self.headers, "labelled PRs"
        )
        return (data or {}).get("items") or []

    def snapshot(self, number: int) -> tuple[PRSnapshot, dict] | None:
        base = f"/repos/{self.repo}"
        pr = _get_json(f"{_API}{base}/pulls/{number}", self.headers, f"PR #{number}")
        files = self._get_all(f"{base}/pulls/{number}/files", "PR files")
        comments = self._get_all(f"{base}/issues/{number}/comments", "PR comments")
        reviews = self._get_all(f"{base}/pulls/{number}/reviews", "PR reviews")
        if pr is None or files is None or comments is None or reviews is None:
            return None
        snap = PRSnapshot(
            number=number,
            title=pr.get("title") or "",
            author=(pr.get("user") or {}).get("login") or "",
            head_sha=(pr.get("head") or {}).get("sha") or "",
            node_id=pr.get("node_id") or "",
            body=pr.get("body") or "",
            draft=bool(pr.get("draft")),
            labels=[lb.get("name", "") for lb in pr.get("labels") or []],
            files=[f.get("filename", "") for f in files],
            comments=[
                {
                    "login": (c.get("user") or {}).get("login") or "",
                    "type": (c.get("user") or {}).get("type") or "",
                    "body": c.get("body") or "",
                }
                for c in comments
            ],
            reviews=[
                {
                    "login": (r.get("user") or {}).get("login") or "",
                    "type": (r.get("user") or {}).get("type") or "",
                    "state": r.get("state") or "",
                }
                for r in reviews
            ],
        )
        return snap, pr

    def check_runs(self, sha: str) -> list[dict] | None:
        return self._get_all(
            f"/repos/{self.repo}/commits/{sha}/check-runs", "check runs"
        )

    def merge_base(self, base: str, head: str) -> str | None:
        data = _get_json(
            f"{_API}/repos/{self.repo}/compare/{base}...{head}", self.headers, "compare"
        )
        return ((data or {}).get("merge_base_commit") or {}).get("sha")

    def file_at(self, path: str, ref: str) -> str | None:
        from .github_api import get_file_text

        return get_file_text(self.repo, path, self.token, ref=ref)

    def comment(self, number: int, body: str) -> None:
        self._send(
            "POST", f"/repos/{self.repo}/issues/{number}/comments", {"body": body}
        )

    def unlabel(self, number: int, title: str) -> None:
        self._send(
            "DELETE",
            f"/repos/{self.repo}/issues/{number}/labels/{urllib.parse.quote(LABEL)}",
            None,
        )
        if TITLE_TAG in title:
            self._send(
                "PATCH",
                f"/repos/{self.repo}/pulls/{number}",
                {"title": untagged_title(title)},
            )

    def enqueue(self, node_id: str, head_sha: str) -> bool:
        query = (
            "mutation($id: ID!, $oid: GitObjectID) { enqueuePullRequest(input: "
            "{pullRequestId: $id, expectedHeadOid: $oid}) { mergeQueueEntry { id } } }"
        )
        resp = self._send(
            "POST",
            f"{_API}/graphql",
            {"query": query, "variables": {"id": node_id, "oid": head_sha}},
        )
        if resp is None:
            return False
        if resp.get("errors"):
            print(f"      warning: enqueue failed: {resp['errors']}", flush=True)
            return False
        return True


# ─────────────────────────────────────────────────────────────────────────────
# Sweep
# ─────────────────────────────────────────────────────────────────────────────


def shape_reasons(gh: GitHub, pr: dict, files: list[str]) -> list[str] | None:
    """serge's own eligibility check on the merge-time diff, or ``None`` when it
    cannot run. ``fixed`` is assumed for the verdict: serge labels nothing else,
    and a push since (which would need a new verdict) already disqualified."""
    try:
        from reviewbot import auto_merge as serge_auto_merge
    except ImportError:
        return None
    head = (pr.get("head") or {}).get("sha")
    base = gh.merge_base((pr.get("base") or {}).get("sha") or "main", head or "")
    if not head or not base:
        return None
    pairs = {p: (gh.file_at(p, base), gh.file_at(p, head)) for p in files}
    result = serge_auto_merge.evaluate(
        opted_in=True, files=pairs, verify_verdict="fixed"
    )
    return list(result.reasons)


def tests_still_failing(tests: list[str], latest: dict | None) -> bool | None:
    """True when any target test is in the latest nightly's failure list."""
    from .integration_failure_triage import _failing_and_healthy

    if not tests or not latest:
        return None
    failing, _ = _failing_and_healthy(latest)
    return any(t in failing for t in tests)


def run(
    gh: GitHub,
    *,
    mode: str,
    own_logins: frozenset[str],
    now: datetime.datetime,
    max_merges: int = DEFAULT_MAX_MERGES,
    history: Callable[[list[str]], list[str]] | None = None,
    latest_results: Callable[[], dict | None] | None = None,
) -> dict[str, list[int]]:
    """One sweep. ``history(tests)`` renders the failing-since lines and
    ``latest_results()`` returns the newest nightly's ``model_results``; both
    are injected so tests need no dataset."""
    done: dict[str, list[int]] = {}
    merges = 0
    for item in gh.labelled_pulls():
        number = int(item["number"])
        got = gh.snapshot(number)
        if got is None:
            print(f"  #{number}: could not read; skipped", flush=True)
            continue
        snap, pr = got
        d = decide(snap, now, own_logins=own_logins)
        print(f"  #{number}: {d.action} {d.reason}".rstrip(), flush=True)
        if d.action == "pin":
            tests = tests_of(snap.body)
            lines = history(tests) if history else [f"`{t}`" for t in tests]
            gh.comment(
                number, pin_comment(snap.head_sha, d.eligible_at + WINDOW, lines, mode)
            )
        elif d.action == "disqualify":
            gh.unlabel(number, snap.title)
            gh.comment(number, disqualify_comment(d.reason))
        elif d.action == "notice" and mode == "1":
            gh.comment(number, notice_comment(d.eligible_at + WINDOW))
        elif d.action == "ready":
            if mode != "1":
                print(f"  #{number}: dry run, would merge", flush=True)
                done.setdefault("would_merge", []).append(number)
                continue
            if merges >= max_merges:
                print(
                    f"  #{number}: merge cap {max_merges} reached; next sweep",
                    flush=True,
                )
                continue
            blockers = merge_blockers(
                checks=gh.check_runs(snap.head_sha) or [],
                mergeable=pr.get("mergeable"),
                shape_reasons=shape_reasons(gh, pr, snap.files),
                still_failing=tests_still_failing(
                    tests_of(snap.body), latest_results() if latest_results else None
                ),
            )
            if blockers:
                print(f"  #{number}: not merging: {'; '.join(blockers)}", flush=True)
                if any(b.startswith("serge's shape check") for b in blockers):
                    gh.unlabel(number, snap.title)
                    gh.comment(number, disqualify_comment(blockers[0]))
                    done.setdefault("disqualify", []).append(number)
                continue
            gh.comment(number, merge_comment(snap.head_sha))
            if gh.enqueue(snap.node_id, snap.head_sha):
                merges += 1
            else:
                print(f"  #{number}: enqueue failed", flush=True)
                continue
        done.setdefault(d.action, []).append(number)
    return done


def dataset_days(api) -> tuple[list[str], dict[str, dict[str, str]]]:
    """``(dates newest first that HAVE a model_results.json, {date: {gpu: sha}})``
    from one repo listing. Only those dates can answer a probe: on 2026-12-16,
    the dataset held many date folders with no ``run_models_gpu`` results, and
    walking them one 404 at a time spent the whole probe budget before reaching
    eomt_dinov3's February flip."""
    from .integration_failure_triage import _COLLATED_RE, JOB_DIR, MODEL_RESULTS

    files = api.list_repo_files(
        repo_id="hf-internal-testing/transformers_daily_ci", repo_type="dataset"
    )
    dates: set[str] = set()
    shas: dict[str, dict[str, str]] = {}
    for f in files:
        parts = f.split("/")
        if len(parts) == 3 and parts[1] == JOB_DIR and parts[2] == MODEL_RESULTS:
            dates.add(parts[0])
        m = _COLLATED_RE.match(f)
        if m:
            shas.setdefault(m.group("date"), {})[m.group("gpu")] = m.group("sha")
    return sorted(dates, reverse=True), shas


def _history_renderer(cache_dir: str | None) -> Callable[[list[str]], list[str]]:
    from huggingface_hub import HfApi

    dates, shas = dataset_days(HfApi(token=os.environ.get("HF_TOKEN")))

    def render(tests: list[str]) -> list[str]:
        out = []
        for t in tests[:5]:
            try:
                res = failing_since(dates, dataset_probe(t, cache_dir))
                ok = bool(res and res["last_green"]) and confirm_passed(
                    t, res["last_green"], shas, cache_dir
                )
                out.append(describe_since(t, res, ok))
            except Exception as exc:  # noqa: BLE001 — history is context, not a gate
                out.append(f"`{t}`: history unavailable ({type(exc).__name__})")
        return out

    return render


def _latest_results(cache_dir: str | None) -> Callable[[], dict | None]:
    def latest() -> dict | None:
        from huggingface_hub import HfApi

        from .integration_failure_triage import fetch_day, list_recent_dates

        dates = list_recent_dates(HfApi(token=os.environ.get("HF_TOKEN")), 1)
        return (
            (fetch_day(dates[0], cache_dir) or {}).get("model_results")
            if dates
            else None
        )

    return latest


def main(argv: list[str] | None = None) -> int:
    from .integration_failure_triage import auto_merge_mode

    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument(
        "--repo",
        default=os.environ.get("GITHUB_REPOSITORY", "huggingface/transformers"),
    )
    ap.add_argument(
        "--mode", default=None, help="off | dry-run | 1 (default: $ITF_AUTO_MERGE)"
    )
    ap.add_argument(
        "--max-merges",
        type=int,
        default=int(os.environ.get("ITF_AUTO_MERGE_MAX") or DEFAULT_MAX_MERGES),
    )
    ap.add_argument(
        "--own-login",
        action="append",
        default=[],
        help="login(s) the sweep comments as; its own comments are not objections",
    )
    ap.add_argument(
        "--no-write", action="store_true", help="print the plan, write nothing"
    )
    ap.add_argument("--cache-dir", default=None)
    args = ap.parse_args(argv)

    if args.mode:
        os.environ["ITF_AUTO_MERGE"] = args.mode
    mode = auto_merge_mode()
    if mode == "off":
        print("auto-merge sweep: off ($ITF_AUTO_MERGE unset or 0)", flush=True)
        return 0
    if mode == "1" and os.environ.get("ITF_AUTOMERGE_TOKEN_KIND", "app") != "app":
        print(
            "auto-merge sweep: mode 1 needs the merge app token; running as dry-run",
            flush=True,
        )
        mode = "dry-run"
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    own = frozenset(args.own_login or ["github-actions[bot]"])
    gh = GitHub(args.repo, token, write=not args.no_write)
    print(f"auto-merge sweep on {args.repo}: mode={mode}", flush=True)
    done = run(
        gh,
        mode=mode,
        own_logins=own,
        now=datetime.datetime.now(datetime.timezone.utc),
        max_merges=args.max_merges,
        history=_history_renderer(args.cache_dir),
        latest_results=_latest_results(args.cache_dir),
    )
    print("summary: " + json.dumps(done, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
