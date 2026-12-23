"""Who should review the PR Serge opens for a failure group?

``transformers`` stopped assigning reviewers in November 2026 (#49783), so a
Serge PR now reaches nobody unless CI's bisect blamed a commit. This picks one
person from relore's history of the failing model:

1. the latest pull requests that touched the model's modeling, modular or test
   file, whichever of them the fix will change. When there are few, also those that
   touched the files which usually change with them;
2. each one gives points to who approved it (3), who else reviewed it (2) and
   who wrote it (1), less when it is old and less when it changed many files (a
   library-wide sweep says little about who knows this model);
3. a person already waiting on Serge PRs scores lower, so the work spreads;
4. the best scorer with maintainer standing and recent activity is asked.

Measured on 232 merged one-model PRs (2026-09-24 to 2026-12-22), with history cut
at each PR's creation: the pick was one of the real reviewers for 27% of the
older half and 32% of the newer half, against 20% and 31% for the codeowners
file. No one got more than 29% of the picks. The weights were chosen on the older
half. On the 38 that changed only tests it was 12, against 9 for the codeowners file;
always reading the related files too gave 9, so that is kept for thin histories.

One person is asked, not two: assignment was removed for being noisy. Any failure
here means no pick, never a lost dispatch.

relore is asked one question at a time. Its daemon is a single pod with a one-second
health check, and a few parallel callers are enough to get it restarted (2026-12-23).
"""

from __future__ import annotations

import datetime as dt
import math
import re
import time
from collections import Counter

from .relore_claims import _is_bot, _relore

APPROVED, REVIEWED, WROTE = 3.0, 2.0, 1.0
HALF_LIFE_DAYS = 120
MAX_THREADS = 12
#: Below this many pull requests of its own, a group's history is widened to the files
#: that usually change with it.
ENOUGH_THREADS = 8
MAX_RELATED = 2
MAX_RELATED_THREADS = 6
#: A pull request over this many files says nothing about which ones go together.
MAX_TOGETHER = 10
#: How much each Serge PR already waiting on someone lowers their score.
LOAD_PENALTY = 0.25
#: Someone with nothing written in this long is not asked.
ACTIVE_DAYS = 45
#: How many of the best scorers are checked for recent activity.
MAX_CHECKED = 4
TIMEOUT_SECONDS = 20
#: Waits before asking again: a restarting relore is back within a minute.
RETRY_SECONDS = (5, 30)
AUTHORITATIVE = "authoritative"
#: Touched by every new model, whoever wrote it.
_HUB_FILE = re.compile(r"/auto/|__init__\.py$|conversion_mapping\.py$|^utils/")
_MODEL_TEST = re.compile(r"tests/models/(\w+)/")


class ReloreUnavailable(RuntimeError):
    """relore did not answer, retries included."""


def _ask(args: list[str]) -> dict:
    for wait in (*RETRY_SECONDS, None):
        answer = _relore(args, timeout=TIMEOUT_SECONDS)
        if answer is not None:
            return answer
        if wait is not None:
            time.sleep(wait)
    raise ReloreUnavailable(f"no answer to `relore {args[0]}`")


def group_files(target: dict) -> tuple[str, list[str]]:
    """``(search words, files)`` whose history says who knows this group. A group
    over several models uses the one with most failing tests."""
    tests = [str(f.get("test") or "") for f in target.get("failures") or []]
    models = Counter(m[1] for t in tests if (m := _MODEL_TEST.match(t)))
    if models:
        name = models.most_common(1)[0][0]
        source = f"src/transformers/models/{name}"
        return name, [
            f"{source}/modeling_{name}.py",
            f"{source}/modular_{name}.py",
            f"tests/models/{name}/test_modeling_{name}.py",
        ]
    paths = Counter(t.split("::", 1)[0] for t in tests if t.startswith("tests/"))
    if not paths:
        return "", []
    path = paths.most_common(1)[0][0]
    words = path.rsplit("/", 1)[-1].removesuffix(".py").removeprefix("test_")
    return words.replace("_", " "), [path]


def _when(value: object) -> dt.datetime | None:
    try:
        return dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _pulls_touching(paths: list[str], *, repo: str, words: str = "") -> dict[int, str]:
    """``pull request number -> date of its latest hit``."""
    dates: dict[int, str] = {}
    for path in paths:
        found = _ask(
            ["search", *([words] if words else []), "--repo", repo, "--file", path]
            + ["--sort", "newest", "--limit", "30"]
        )
        for hit in found.get("hits") or []:
            if hit.get("type") == "pr" and isinstance(hit.get("number"), int):
                number = hit["number"]
                dates[number] = max(dates.get(number, ""), str(hit.get("date") or ""))
    return dates


def _read(dates: dict[int, str], limit: int, *, repo: str) -> list[dict]:
    numbers = sorted(dates, key=lambda n: dates[n], reverse=True)[:limit]
    answers = [
        _ask(["thread", str(number), "--repo", repo, "--outline"]) for number in numbers
    ]
    return [answer["thread"] for answer in answers if answer.get("thread")]


def related_files(threads: list[dict], files: list[str]) -> list[str]:
    """The files that changed together with ``files`` in small pull requests."""
    own = set(files)
    together: Counter = Counter()
    for thread in threads:
        changed = set(thread.get("files_changed") or [])
        total = int(thread.get("files_total") or len(changed))
        if not changed & own or total > MAX_TOGETHER:
            continue
        for path in changed - own:
            if path.endswith(".py") and not _HUB_FILE.search(path):
                together[path] += 1 / total
    ranked = sorted(together, key=lambda path: (-together[path], path))
    return ranked[:MAX_RELATED]


def recent_threads(target: dict, *, repo: str) -> list[dict]:
    """The latest pull requests that touched the group's files and, when there are
    few, those that touched the files which usually change with them."""
    words, files = group_files(target)
    dates = _pulls_touching(files, repo=repo, words=words)
    threads = _read(dates, MAX_THREADS, repo=repo)
    if len(threads) >= ENOUGH_THREADS:
        return threads
    related = _pulls_touching(related_files(threads, files), repo=repo)
    new = {number: date for number, date in related.items() if number not in dates}
    return threads + _read(new, MAX_RELATED_THREADS, repo=repo)


def score_people(
    threads: list[dict], *, now: dt.datetime
) -> tuple[Counter, dict[str, list[str]]]:
    """``(login -> score, login -> what they did)``."""
    scores: Counter = Counter()
    evidence: dict[str, list[str]] = {}
    for thread in threads:
        opened = _when(thread.get("date"))
        if opened is None:
            continue
        age = max(0, (now - opened).days)
        size = max(1, int(thread.get("files_total") or 1))
        weight = 0.5 ** (age / HALF_LIFE_DAYS) / (1 + math.log2(size))
        author = str(thread.get("author") or "")
        did: dict[str, tuple[float, str]] = {}
        for item in thread.get("outline") or []:
            if (
                item.get("source_type") in ("review", "review_comment")
                and item.get("trust") == AUTHORITATIVE
            ):
                did[str(item.get("author") or "")] = (REVIEWED, "reviewed")
        if thread.get("review_decision") == "approved":
            for login in thread.get("review_decision_by") or []:
                did[str(login)] = (APPROVED, "approved")
        did[author] = (WROTE, "wrote")
        for login, (points, verb) in did.items():
            if not _is_bot(login):
                scores[login] += points * weight
                evidence.setdefault(login, []).append(f"{verb} #{thread['number']}")
    return scores, evidence


def is_active_maintainer(login: str, *, repo: str, now: dt.datetime) -> bool:
    """Wrote something lately, with the standing GitHub gives a maintainer."""
    since = (now - dt.timedelta(days=ACTIVE_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    found = _ask(
        ["search", "--repo", repo, "--author", login, "--since", since]
        + ["--trust", AUTHORITATIVE, "--limit", "1"]
    )
    return bool(found.get("hits"))


def review_load(serge_pulls: list[dict]) -> Counter:
    """How many open Serge PRs are waiting on each person."""
    return Counter(
        reviewer["login"]
        for pr in serge_pulls
        if pr.get("state") == "open"
        for reviewer in pr.get("requested_reviewers") or []
        if reviewer.get("login")
    )


def pick(
    target: dict, *, repo: str, load: Counter, now: dt.datetime
) -> tuple[str, list[str]] | None:
    """``(login, evidence)`` for one group, or ``None``. Adds the pick to ``load``."""
    scores, evidence = score_people(recent_threads(target, repo=repo), now=now)
    ranked = sorted(
        scores, key=lambda who: (-scores[who] / (1 + LOAD_PENALTY * load[who]), who)
    )
    for login in ranked[:MAX_CHECKED]:
        if is_active_maintainer(login, repo=repo, now=now):
            load[login] += 1
            return login, evidence[login]
    return None


def assign(targets: list[dict], *, repo: str, serge_pulls: list[dict]) -> None:
    """Set ``target["reviewer"]`` where someone fits. Never raises; stops at the
    first group relore does not answer for, so an outage costs one set of retries."""
    load = review_load(serge_pulls)
    now = dt.datetime.now(dt.timezone.utc)
    for target in targets:
        try:
            found = pick(target, repo=repo, load=load, now=now)
        except ReloreUnavailable as exc:
            print(f"      reviewers: stopped, {exc}", flush=True)
            return
        except Exception as exc:  # noqa: BLE001 — a courtesy, never a gate
            print(f"      reviewers: {target.get('label')}: {exc!r}", flush=True)
            continue
        if found:
            target["reviewer"] = found[0]
        who = f"@{found[0]} ({', '.join(found[1][:3])})" if found else "nobody fits"
        print(f"      reviewer for {target.get('label')}: {who}", flush=True)
