# Copyright 2026 The HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Dependency nightly: propose ``setup.py`` bumps, tested, through Serge.

Dependabot does not fit transformers' Python dependencies. It edits the string in
``setup.py`` but not the generated ``dependency_versions_table.py``, and it does
not know that developers resolve with uv's 7-day ``exclude-newer`` grace period.
This job replaces it for those dependencies. Each night it:

1. **Finds candidates.** It reads ``_deps`` and looks only at exact pins (``==``)
   and upper bounds (``<``, ``<=``). Floors are minimums we need, not versions
   to chase. A candidate is the newest final release that the requirement
   excludes and that is at least ``--cooldown-days`` old. The default of 10 is
   uv's 7 plus slack for the internal mirror, so every developer can resolve
   what is proposed.
2. **Skips what is already proposed.** That means any PR, open or closed, with
   this job's title for the same version, or an open PR from anyone whose title
   names the package next to a bump word.
3. **Tries each one on this runner,** which can reach PyPI and Serge's task pod
   cannot. It edits ``setup.py``, regenerates the table and installs the
   candidate. For a library it runs the tests that import the package. For a
   toolchain pin (the ``quality`` extra: ruff, ty, transformers-mlinter and so
   on) it runs the repo's checkers instead, the same set as ``make check-repo``.
   A failure is kept only when the old version passes it.
4. **Asks Serge for the PR,** with ``gpu_verify: false`` because no failing test
   can confirm a bump, and GPU verify would run the old version anyway. A clean
   trial becomes a one-line instruction. A broken library trial carries the
   failures and the release notes. A toolchain pin is always a pin-only change:
   Serge's task image holds the old toolchain and cannot run the new one, so
   when a checker fails the PR says it needs a human to run ``make fix-repo``.
   Serge's gate checks the image against main's pins only before the patch, so
   the pin-only patch passes it. After the merge, ``toolchain.yml`` rebuilds the
   image.
5. **Verifies the PR.** It runs the same trial on the PR head and comments the
   result. Serge never runs this check itself.

GitHub is the ledger, as for the integration-failure triage: there is no state
beyond the PR titles.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import Specifier, SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from .github_api import gh_headers, list_open_pulls
from .serge_dispatch import (
    SergeDispatchError,
    build_task_payload,
    dispatch_to_serge,
    mint_serge_oidc_token,
    poll_serge_task,
)

BRANCH_PREFIX = "serge/deps"
TITLE_PREFIX = "[deps]"
DEFAULT_COOLDOWN_DAYS = 10
DEFAULT_LOCAL_GRACE_DAYS = 7
_UPPER_OPS = ("<", "<=")
_BUMP_WORDS = ("bump", "upgrade", "update", "pin", "unpin", "relax")
# Same set as the integration-failure triage reconciler.
_TERMINAL = {"done", "published", "no_fix", "error", "discarded"}
_API = "https://api.github.com"
# An existing transformers label, added to every PR this job opens.
PR_LABEL = "dependencies"
# ``make check-repo`` in transformers. Read from its Makefile at run time; this
# is the fallback when the Makefile cannot be parsed.
_CHECK_REPO_FALLBACK = "ruff_check,ruff_format,types,modeling_structure"


# ---------------------------------------------------------------------------
# setup.py
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Dep:
    """One ``_deps`` entry. ``raw`` is the literal string in ``setup.py``."""

    raw: str
    name: str
    extras: str
    specifier: SpecifierSet

    @property
    def key(self) -> str:
        return canonicalize_name(self.name)

    @property
    def kind(self) -> str | None:
        """``pinned``, ``capped`` or ``None`` (a floor or nothing: not ours)."""
        ops = {s.operator for s in self.specifier}
        if "==" in ops or "===" in ops:
            return "pinned"
        if ops & set(_UPPER_OPS):
            return "capped"
        return None


def parse_deps(setup_py: str) -> list[Dep]:
    """The ``_deps`` list of a transformers ``setup.py``, read with ``ast``.

    ``python`` is skipped: it is the interpreter floor, not a distribution. An
    entry ``packaging`` cannot parse is skipped too, rather than failing the
    night over one odd string."""
    for node in ast.walk(ast.parse(setup_py)):
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_deps" for t in node.targets)
            and isinstance(node.value, ast.List)
        ):
            out = []
            for elt in node.value.elts:
                if not (isinstance(elt, ast.Constant) and isinstance(elt.value, str)):
                    continue
                try:
                    req = Requirement(elt.value)
                except InvalidRequirement:
                    continue
                if canonicalize_name(req.name) == "python":
                    continue
                extras = f"[{','.join(sorted(req.extras))}]" if req.extras else ""
                out.append(Dep(elt.value, req.name, extras, req.specifier))
            return out
    raise ValueError("no `_deps = [...]` list in setup.py")


def toolchain_names(setup_py: str) -> set[str]:
    """Canonical names in ``extras["quality"] = deps_list(...)``: the toolchain
    ``make fix-repo`` runs, which Serge's task image freezes."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(setup_py)):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        target = node.targets[0]
        if not (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Name)
            and target.value.id == "extras"
            and isinstance(target.slice, ast.Constant)
            and target.slice.value == "quality"
        ):
            continue
        for arg in node.value.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                names.add(canonicalize_name(Requirement(arg.value).name))
    return names


def rewrite_requirement(setup_py: str, old_raw: str, new_raw: str) -> str:
    """Replace the quoted literal ``old_raw`` once. Refuses when it is not
    exactly one occurrence: a guess here would edit the wrong line."""
    old, new = f'"{old_raw}"', f'"{new_raw}"'
    if setup_py.count(old) != 1:
        raise ValueError(f"{old} occurs {setup_py.count(old)} times in setup.py")
    return setup_py.replace(old, new)


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Release:
    version: Version
    uploaded: datetime.datetime


@dataclasses.dataclass
class Candidate:
    dep: Dep
    current: Version | None  # newest release the current requirement allows
    target: Version
    uploaded: datetime.datetime
    new_raw: str
    # A member of the ``quality`` extra: tried with the repo's checkers, not
    # its tests, and always sent as a pin-only change.
    toolchain: bool = False

    @property
    def title(self) -> str:
        return f"{TITLE_PREFIX} Bump {self.dep.name} to {self.target}"


def fetch_releases(name: str, timeout: int = 30) -> list[Release]:
    """Final, non-yanked releases from PyPI's JSON API, with the time of their
    first upload. Empty on any error: the package is simply skipped tonight."""
    url = f"https://pypi.org/pypi/{urllib.parse.quote(name)}/json"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, ValueError) as e:
        print(f"  warning: PyPI lookup for {name} failed: {e}", flush=True)
        return []
    return releases_from_pypi(data)


def releases_from_pypi(data: dict) -> list[Release]:
    out = []
    for raw, files in (data.get("releases") or {}).items():
        try:
            version = Version(raw)
        except InvalidVersion:
            continue
        if version.is_prerelease or version.is_devrelease:
            continue
        times = [
            f.get("upload_time_iso_8601")
            for f in files or []
            if not f.get("yanked") and f.get("upload_time_iso_8601")
        ]
        if not times:
            continue
        first = min(
            datetime.datetime.fromisoformat(t.replace("Z", "+00:00")) for t in times
        )
        out.append(Release(version, first))
    return sorted(out, key=lambda r: r.version)


def propose_requirement(dep: Dep, target: Version) -> str:
    """The new requirement string, keeping the entry's shape.

    - ``==A`` becomes ``==B``.
    - ``<=X`` becomes ``<=B``.
    - ``<X`` moves just past ``B`` at the precision ``X`` was written at:
      ``<0.24.0`` with 0.24.2 becomes ``<0.25.0``, ``<2.0.0`` with 2.6.3
      becomes ``<3.0.0``, and ``<3.1.19`` with 3.1.45 becomes ``<3.1.46``.

    Floors and exclusions (``>=``, ``!=``) are kept as written, in the order
    they were written."""
    m = _REQ_RE.match(dep.raw)
    if not m:
        raise ValueError(f"cannot split requirement {dep.raw!r}")
    head, spec_text = m.group(1), m.group(2)
    parts = []
    for part in (p.strip() for p in spec_text.split(",")):
        spec = Specifier(part)
        op, ver = spec.operator, spec.version
        if op in ("==", "==="):
            parts.append(f"=={target}")
        elif op == "<=":
            parts.append(f"<={target}")
        elif op == "<":
            parts.append(f"<{_next_bound(Version(ver), target, ver)}")
        else:
            parts.append(part)
    return head + ",".join(parts)


# Name plus optional extras, then the specifiers. transformers writes no
# environment markers in `_deps`; parse_deps already refused anything odd.
_REQ_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*(?:\[[^\]]*\])?)\s*(.+?)\s*$")


def _next_bound(cap: Version, target: Version, written: str) -> str:
    width = len(written.split("."))
    rel = list(cap.release) + [0] * (width - len(cap.release))
    nonzero = [i for i, n in enumerate(rel[:width]) if n]
    level = nonzero[-1] if nonzero else width - 1
    tgt = list(target.release) + [0] * width
    bumped = tgt[:level] + [tgt[level] + 1] + [0] * (width - level - 1)
    return ".".join(str(n) for n in bumped)


def pick_candidate(
    dep: Dep, releases: list[Release], now: datetime.datetime, cooldown_days: int
) -> Candidate | None:
    """The newest release old enough to propose that the requirement excludes,
    and that is newer than everything it allows. None when there is nothing."""
    allowed = [r for r in releases if dep.specifier.contains(r.version)]
    current = allowed[-1].version if allowed else None
    cutoff = now - datetime.timedelta(days=cooldown_days)
    eligible = [
        r
        for r in releases
        if r.uploaded <= cutoff
        and not dep.specifier.contains(r.version)
        and (current is None or r.version > current)
        and _above_every_upper_bound(dep, r.version)
    ]
    if not eligible:
        return None
    best = eligible[-1]
    return Candidate(
        dep,
        current,
        best.version,
        best.uploaded,
        propose_requirement(dep, best.version),
    )


def _above_every_upper_bound(dep: Dep, version: Version) -> bool:
    """A release excluded only by a floor or a ``!=`` is not a bump target."""
    for spec in dep.specifier:
        if spec.operator in ("==", "==="):
            return version > Version(spec.version)
        if spec.operator in _UPPER_OPS and Specifier(str(spec)).contains(version):
            return False
    return any(s.operator in _UPPER_OPS for s in dep.specifier)


# ---------------------------------------------------------------------------
# GitHub: what is already proposed
# ---------------------------------------------------------------------------
def already_proposed(
    cand: Candidate, open_pulls: list[dict], repo: str, token: str | None
) -> str | None:
    """Why this candidate must not be proposed again, or None."""
    name = cand.dep.name.lower()
    for pr in open_pulls:
        title = (pr.get("title") or "").lower()
        if re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", title) and any(
            w in title for w in _BUMP_WORDS
        ):
            return f"open PR #{pr.get('number')}: {pr.get('title')}"
    for item in search_pr_titles(repo, cand.title, token):
        if (item.get("title") or "").strip() == cand.title:
            return f"{item.get('state')} PR #{item.get('number')} has this title"
    return None


def search_pr_titles(repo: str, phrase: str, token: str | None) -> list[dict]:
    if not token:
        return []
    q = f'repo:{repo} is:pr in:title "{phrase}"'
    url = f"{_API}/search/issues?" + urllib.parse.urlencode({"q": q, "per_page": 20})
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, headers=gh_headers(token)), timeout=30
        ) as resp:
            return json.loads(resp.read().decode("utf-8")).get("items") or []
    except (urllib.error.URLError, ValueError) as e:
        print(f"  warning: PR title search failed: {e}", flush=True)
        return []


def comment_on_pr(repo: str, number: int, body: str, token: str | None) -> bool:
    if not token:
        return False
    url = f"{_API}/repos/{repo}/issues/{number}/comments"
    req = urllib.request.Request(
        url,
        data=json.dumps({"body": body}).encode("utf-8"),
        method="POST",
        headers={**gh_headers(token), "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30):
            return True
    except urllib.error.URLError as e:
        print(f"  warning: could not comment on #{number}: {e}", flush=True)
        return False


def add_label(repo: str, number: int, label: str, token: str | None) -> bool:
    if not token or not label:
        return False
    url = f"{_API}/repos/{repo}/issues/{number}/labels"
    req = urllib.request.Request(
        url,
        data=json.dumps({"labels": [label]}).encode("utf-8"),
        method="POST",
        headers={**gh_headers(token), "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30):
            return True
    except urllib.error.URLError as e:
        print(f"  warning: could not label #{number}: {e}", flush=True)
        return False


def release_notes(
    name: str, old: Version | None, new: Version, token: str | None, limit=12000
) -> str:
    """GitHub release notes for the versions in ``(old, new]``, when PyPI names
    a GitHub repository. Best effort: an empty string otherwise."""
    try:
        with urllib.request.urlopen(
            f"https://pypi.org/pypi/{urllib.parse.quote(name)}/json", timeout=30
        ) as resp:
            info = json.loads(resp.read().decode("utf-8")).get("info") or {}
    except (urllib.error.URLError, ValueError):
        return ""
    urls = list((info.get("project_urls") or {}).values()) + [info.get("home_page")]
    gh = None
    for u in urls:
        m = re.match(r"https?://github\.com/([\w.-]+/[\w.-]+)", u or "")
        if m:
            gh = m.group(1).removesuffix(".git")
            break
    if not gh:
        return ""
    url = f"{_API}/repos/{gh}/releases?per_page=50"
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, headers=gh_headers(token)), timeout=30
        ) as resp:
            releases = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, ValueError):
        return ""
    chunks = []
    for rel in releases:
        tag = re.sub(r"^[^\d]*", "", rel.get("tag_name") or "")
        try:
            v = Version(tag)
        except InvalidVersion:
            continue
        if v <= new and (old is None or v > old):
            chunks.append(
                f"### {rel.get('tag_name')}\n{(rel.get('body') or '')[:3000]}"
            )
    text = f"Release notes from github.com/{gh}:\n\n" + "\n\n".join(chunks)
    return text[:limit] if chunks else ""


# ---------------------------------------------------------------------------
# Trial
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class Trial:
    outcome: str  # clean | broken | unresolvable | error
    installed: str = ""
    tests_run: list[str] = dataclasses.field(default_factory=list)
    failures: dict[str, str] = dataclasses.field(default_factory=dict)
    preexisting: list[str] = dataclasses.field(default_factory=list)
    detail: str = ""
    # Test cases that ran (not skipped) and that were skipped, with the new
    # version. Most model tests are @slow and skip on CPU, so a clean trial
    # can rest on far fewer tests than its file count suggests.
    passed: int = 0
    skipped: int = 0

    def counts(self) -> str:
        return (
            f"{self.passed} passed, {self.skipped} skipped, {len(self.failures)} failed"
        )


# A trial installs and imports releases nobody has reviewed: their build
# hooks and import-time code run in every subprocess. Those get the job's
# environment minus its credentials, so they cannot write to the repository
# or mint OIDC tokens for Serge. This is not isolation: a child that reads
# /proc/$PPID/environ still finds them.
_CREDENTIAL_ENV = re.compile(r"TOKEN|SECRET|PASSWORD|^ACTIONS_")


def scrubbed_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """``env`` (default ``os.environ``) without credential variables."""
    env = os.environ if env is None else env
    return {k: v for k, v in env.items() if not _CREDENTIAL_ENV.search(k.upper())}


def _run(cmd, cwd=None, timeout=1800, env=None) -> tuple[int, str]:
    print(f"  $ {' '.join(str(c) for c in cmd)}", flush=True)
    try:
        p = subprocess.run(
            cmd,
            cwd=cwd,
            env=scrubbed_env(env),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout}s"
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def import_names(python: str, dist: str) -> list[str]:
    """Top-level modules ``dist`` installs, asked of the trial interpreter."""
    code = (
        "import importlib.metadata as m, json, re, sys\n"
        "n = lambda s: re.sub(r'[-_.]+', '-', s).lower()\n"
        "d = n(sys.argv[1])\n"
        "print(json.dumps(sorted(k for k, v in m.packages_distributions().items()"
        " if d in {n(x) for x in v} and not k.startswith('_'))))"
    )
    rc, out = _run([python, "-c", code, dist], timeout=120)
    try:
        return json.loads(out.strip().splitlines()[-1]) if rc == 0 else []
    except (ValueError, IndexError):
        return []


def tests_importing(tests_dir: Path, modules: list[str], cap: int) -> list[str]:
    """Test files that import any of ``modules`` directly, as repo paths."""
    if not modules:
        return []
    pat = re.compile(
        r"^\s*(?:import|from)\s+(?:%s)(?:[.\s,]|$)" % "|".join(map(re.escape, modules)),
        re.M,
    )
    found = []
    for path in sorted(tests_dir.rglob("test_*.py")):
        try:
            if pat.search(path.read_text(encoding="utf-8", errors="replace")):
                found.append(str(path.relative_to(tests_dir.parent)))
        except OSError:
            continue
    return found[:cap]


def junit_counts(xml_text: str) -> tuple[int, int]:
    """(passed, skipped) test cases in a junit report."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return 0, 0
    passed = skipped = 0
    for case in root.iter("testcase"):
        if case.find("skipped") is not None:
            skipped += 1
        elif case.find("failure") is None and case.find("error") is None:
            passed += 1
    return passed, skipped


def junit_failures(xml_text: str) -> dict[str, str]:
    """node-id → failure text from a ``junit_family=xunit1`` report."""
    out: dict[str, str] = {}
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return out
    for case in root.iter("testcase"):
        bad = case.find("failure")
        if bad is None:
            bad = case.find("error")
        if bad is None:
            continue
        file = case.get("file") or ""
        parts = (case.get("classname") or "").split(".")
        cls = parts[-1] if parts and parts[-1][:1].isupper() else ""
        nodeid = "::".join(p for p in (file, cls, case.get("name") or "") if p)
        out[nodeid] = ((bad.get("message") or "") + "\n" + (bad.text or "")).strip()
    return out


def run_trial(
    transformers_dir: Path,
    ref: str,
    cand: Candidate,
    *,
    python_version: str,
    max_test_files: int,
    edit_setup: bool = True,
) -> Trial:
    """Install ``cand.target`` into a fresh venv for ``ref`` and run the tests
    that import it. ``edit_setup`` is False when ``ref`` already carries the
    bump (a Serge PR head)."""
    work = Path(tempfile.mkdtemp(prefix="deps-trial-"))
    wt = work / "wt"
    try:
        rc, out = _run(
            [
                "git",
                "-C",
                str(transformers_dir),
                "worktree",
                "add",
                "--detach",
                str(wt),
                ref,
            ]
        )
        if rc:
            return Trial(
                "error", detail=f"git worktree add {ref} failed:\n{out[-2000:]}"
            )
        setup = wt / "setup.py"
        if edit_setup:
            setup.write_text(
                rewrite_requirement(setup.read_text(), cand.dep.raw, cand.new_raw)
            )
        venv = work / "venv"
        python = str(venv / "bin" / "python")
        rc, out = _run(["uv", "venv", "--seed", "--python", python_version, str(venv)])
        if rc:
            return Trial("error", detail=f"uv venv failed:\n{out[-2000:]}")
        rc, out = _run([python, "setup.py", "deps_table_update"], cwd=wt, timeout=300)
        if rc:
            return Trial("error", detail=f"deps_table_update failed:\n{out[-2000:]}")
        # No grace period here. The cooldown already guarantees the candidate
        # resolves for developers, and applying the grace period to the whole
        # environment fails every trial whenever main pins a fresh release
        # (see grace_period_preflight). The explicit "now" overrides an
        # exclude-newer from a uv.toml, so a laptop run behaves like CI.
        now = datetime.datetime.now(datetime.timezone.utc)
        pin = f"{cand.dep.name}{cand.dep.extras}=={cand.target}"
        uv = ["uv", "pip", "install", "--python", python, "--torch-backend", "cpu"]
        uv += ["--exclude-newer", now.strftime("%Y-%m-%dT%H:%M:%SZ")]
        # Checkers import transformers models, hence torch for a toolchain pin.
        extras = "torch,quality,testing" if cand.toolchain else "testing"
        rc, out = _run(uv + ["-e", f"{wt}[{extras}]", pin], timeout=2400)
        if rc:
            return Trial("unresolvable", installed=pin, detail=out[-4000:])
        rc, out = _run([python, "-c", "import transformers"], cwd=wt, timeout=300)
        if rc:
            return Trial(
                "broken",
                installed=pin,
                failures={"import transformers": out[-3000:]},
            )
        if cand.toolchain:
            return _checker_trial(python, wt, cand, pin, uv)
        modules = import_names(python, cand.dep.name)
        tests = tests_importing(wt / "tests", modules, max_test_files)
        if not tests:
            return Trial("clean", installed=pin, detail="no test imports it directly")
        failures = _pytest(python, wt, work / "new.xml", tests)
        passed, skipped = junit_counts(
            (work / "new.xml").read_text(encoding="utf-8", errors="replace")
            if (work / "new.xml").exists()
            else ""
        )
        if failures is None:
            return Trial(
                "error", installed=pin, tests_run=tests, detail="pytest crashed"
            )
        preexisting: list[str] = []
        if failures:
            # A failure counts only when the version the requirement allows today
            # passes it: main has red tests of its own.
            # --no-deps: transformers' own metadata may already require the new
            # version (a PR head), and only this one package should move.
            rc = 1
            if cand.current is not None:
                old = f"{cand.dep.name}=={cand.current}"
                rc, _ = _run(uv + ["--no-deps", old], timeout=1200)
            if rc == 0:
                again = _pytest(python, wt, work / "old.xml", sorted(failures)) or {}
                preexisting = sorted(n for n in failures if n in again)
                failures = {n: t for n, t in failures.items() if n not in again}
        return Trial(
            "broken" if failures else "clean",
            installed=pin,
            tests_run=tests,
            failures=failures,
            preexisting=preexisting,
            passed=passed,
            skipped=skipped,
        )
    finally:
        _run(
            [
                "git",
                "-C",
                str(transformers_dir),
                "worktree",
                "remove",
                "--force",
                str(wt),
            ]
        )
        shutil.rmtree(work, ignore_errors=True)


def check_repo_checkers(makefile: str) -> str:
    """The checker list ``make check-repo`` runs, read from the Makefile so it
    cannot drift from what CI runs."""
    defs: dict[str, str] = {}
    lines = makefile.replace("\\\n", " ").splitlines()
    for line in lines:
        m = re.match(r"^([A-Z_]+)\s*:=\s*(.*)$", line)
        if m:
            defs[m.group(1)] = m.group(2)

    def expand(text: str, depth: int = 0) -> str:
        if depth > 5:
            return text
        return re.sub(
            r"\$\(([A-Z_]+)\)",
            lambda m: expand(defs.get(m.group(1), ""), depth + 1),
            text,
        )

    names = [n.strip() for n in expand(defs.get("ALL_CHECKERS", "")).split(",")]
    names = [n for n in names if n]
    return ",".join(names) or _CHECK_REPO_FALLBACK


def failed_checkers(output: str) -> list[str]:
    """Names from checkers.py's ``N failed: a, b`` summary line."""
    m = re.findall(r"^\d+ failed: (.+)$", output, flags=re.M)
    return [n.strip() for n in m[-1].split(",")] if m else []


def _run_checkers(python: str, wt: Path, checkers: str) -> tuple[int, str]:
    env = {
        **os.environ,
        "PATH": f"{Path(python).parent}{os.pathsep}{os.environ.get('PATH', '')}",
        "PYTHONPATH": "src",
        # Keep the checkers from installing what they need: the trial compares
        # two installed versions and nothing else may move.
        "TRANSFORMERS_SKIP_CHECKER_REQUIREMENTS": "1",
    }
    return _run(
        [python, "utils/checkers.py", checkers, "--keep-going"],
        cwd=wt,
        timeout=3600,
        env=env,
    )


def _checker_trial(python: str, wt: Path, cand: Candidate, pin: str, uv) -> Trial:
    """Run ``make check-repo``'s checkers with the new tool. A checker counts
    only when it passes with the version allowed today."""
    makefile = wt / "Makefile"
    checkers = check_repo_checkers(makefile.read_text() if makefile.exists() else "")
    rc, out = _run_checkers(python, wt, checkers)
    ran = checkers.split(",")
    if rc == 0:
        return Trial("clean", installed=pin, tests_run=ran, passed=len(ran))
    failed = failed_checkers(out)
    if not failed:
        return Trial(
            "error", installed=pin, detail=f"checkers.py exited {rc}:\n{out[-3000:]}"
        )
    preexisting: list[str] = []
    if cand.current is not None:
        old = f"{cand.dep.name}{cand.dep.extras}=={cand.current}"
        rc_old, _ = _run(uv + ["--no-deps", old], timeout=1200)
        if rc_old == 0:
            _, out_old = _run_checkers(python, wt, ",".join(failed))
            preexisting = [n for n in failed if n in failed_checkers(out_old)]
    new = [n for n in failed if n not in preexisting]
    return Trial(
        "broken" if new else "clean",
        installed=pin,
        tests_run=ran,
        failures={f"checker {n}": out[-3000:] for n in new},
        preexisting=preexisting,
        passed=len(ran) - len(failed),
    )


def uv_reason(output: str, limit: int = 300) -> str:
    """uv's resolver explanation as one line: the text after its ``╰─▶``
    marker, which is where it names the package that does not resolve."""
    text = output.split("╰─▶", 1)[1] if "╰─▶" in output else output.strip()
    return " ".join(text.split())[:limit]


def grace_period_preflight(
    transformers_dir: Path, ref: str, python_version: str, grace_days: int
) -> str | None:
    """Does ``ref`` itself resolve with developers' uv grace period? Returns
    uv's reason when it does not, else None.

    A pin on a release younger than the grace period breaks every local
    install until it ages, which is the failure this job exists to prevent
    (``transformers-mlinter==0.1.7``, 2026-12). It is reported, not acted on."""
    work = Path(tempfile.mkdtemp(prefix="deps-preflight-"))
    wt = work / "wt"
    try:
        rc, out = _run(
            [
                "git",
                "-C",
                str(transformers_dir),
                "worktree",
                "add",
                "--detach",
                str(wt),
                ref,
            ]
        )
        if rc:
            return None
        venv = work / "venv"
        rc, _ = _run(["uv", "venv", "--python", python_version, str(venv)])
        if rc:
            return None
        cutoff = (
            datetime.datetime.now(datetime.timezone.utc)
            - datetime.timedelta(days=grace_days)
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        rc, out = _run(
            [
                "uv",
                "pip",
                "install",
                "--dry-run",
                "--python",
                str(venv / "bin" / "python"),
            ]
            + ["--exclude-newer", cutoff, "--torch-backend", "cpu", "-e", f"{wt}[dev]"],
            timeout=900,
        )
        return uv_reason(out) if rc else None
    finally:
        _run(
            [
                "git",
                "-C",
                str(transformers_dir),
                "worktree",
                "remove",
                "--force",
                str(wt),
            ]
        )
        shutil.rmtree(work, ignore_errors=True)


def _pytest(python: str, wt: Path, xml: Path, targets: list[str]) -> dict | None:
    cmd = [python, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "4"]
    cmd += ["--timeout", "600", "-o", "junit_family=xunit1", f"--junitxml={xml}"]
    rc, out = _run(cmd + targets, cwd=wt, timeout=5400)
    if not xml.exists():
        print(out[-3000:], flush=True)
        return None
    return junit_failures(xml.read_text(encoding="utf-8", errors="replace"))


# ---------------------------------------------------------------------------
# Serge
# ---------------------------------------------------------------------------
def clean_instruction(cand: Candidate, trial: Trial) -> str:
    if cand.toolchain:
        return toolchain_instruction(cand, trial)
    if trial.tests_run:
        evidence = (
            f"CI already installed {cand.dep.name} {cand.target} and ran the "
            f"{len(trial.tests_run)} test file(s) that import it on CPU "
            f"({trial.counts()}). Nothing failed, so no code change is needed. "
            "Give those counts in the PR body."
        )
    else:
        evidence = (
            f"CI installed {cand.dep.name} {cand.target} and imported transformers "
            "with it. No test imports it directly, so nothing more was run: say so "
            "in the PR body. Make no code change."
        )
    return (
        f"{_setup_edit(cand)}\n\n{evidence}\n\n"
        "In the PR body, give the old and new requirement and say that the "
        "transformers-ci dependency nightly tested the bump. "
        f"{_DAILY_CI_NOTE}"
    )


_DAILY_CI_NOTE = (
    "Also say that the daily CI images install transformers with `-e .[dev]`, "
    "so a merged bump reaches them at their next rebuild."
)


def _setup_edit(cand: Candidate) -> str:
    return (
        f'In `setup.py`, change the `_deps` entry `"{cand.dep.raw}"` to '
        f'`"{cand.new_raw}"`. Change only that string and keep any comment on '
        "its line. Make no other edit to `setup.py` and none to any other file: "
        "the normalizer regenerates `src/transformers/dependency_versions_table.py`"
        " from `setup.py`, so do not edit it by hand."
    )


def toolchain_instruction(cand: Candidate, trial: Trial) -> str:
    """A toolchain pin is always a pin-only change: the task image runs the old
    tool, so nothing it could check would tell whether a fix is right."""
    if trial.failures:
        names = ", ".join(n.removeprefix("checker ") for n in trial.failures)
        evidence = (
            f"CI ran the repo checkers (`make check-repo`) with {cand.dep.name} "
            f"{cand.target}. These fail with it and pass with "
            f"{cand.current or 'the current version'}: {names}. Do not try to fix "
            "them: your environment has the old version, so you cannot check a "
            "fix. Start the PR body with `⚠️ Needs a human:` and say that someone "
            f"must run `make fix-repo` with {cand.dep.name} {cand.target} "
            "installed and push the result to this branch."
        )
    else:
        evidence = (
            f"CI ran the repo checkers (`make check-repo`) with {cand.dep.name} "
            f"{cand.target} and all {len(trial.tests_run)} pass, so no code change "
            "is needed. Say so in the PR body."
        )
    return (
        f"{_setup_edit(cand)}\n\n{evidence}\n\n"
        f"In the PR body, give the old and new requirement. Say that "
        f"{cand.dep.name} is part of the `quality` toolchain, so after the merge "
        "Serge's task image must be rebuilt for the new pin (its toolchain "
        f"workflow does this). {_DAILY_CI_NOTE}"
    )


def broken_instruction(cand: Candidate) -> str:
    return (
        f'Bump the `_deps` entry `"{cand.dep.raw}"` in `setup.py` to '
        f'`"{cand.new_raw}"`, and fix the transformers code that breaks with '
        f"{cand.dep.name} {cand.target}. The context has the tests that fail with "
        f"{cand.target} and pass with {cand.current or 'the current version'}, "
        "and the release notes in between.\n\n"
        "Rules:\n"
        "- Do not edit `src/transformers/dependency_versions_table.py`: the "
        "normalizer regenerates it from `setup.py`.\n"
        f"- Keep working with every version `{cand.new_raw}` allows. When an API "
        "changed, branch on the installed version instead of dropping the old "
        "one.\n"
        "- Fix the code under `src/`, not the tests, unless a test asserts on "
        f"{cand.dep.name}'s own behaviour that the release changed on purpose.\n"
        "- Never skip, xfail or loosen a test.\n"
        f"- If the break is a bug in {cand.dep.name} itself, change nothing and "
        "say so.\n\n"
        "You cannot run the tests with the new version. CI runs them on the PR "
        "head and comments the result.\n\n"
        f"{_DAILY_CI_NOTE}"
    )


def trial_context(cand: Candidate, trial: Trial, notes: str) -> str:
    lines = [
        f"Dependency: {cand.dep.name}",
        f"Current requirement: {cand.dep.raw}",
        f"Proposed requirement: {cand.new_raw}",
        f"Newest version allowed today: {cand.current or 'none'}",
        f"Proposed version: {cand.target} (uploaded {cand.uploaded:%Y-%m-%d})",
        f"Tests run: {len(trial.tests_run)} file(s), {trial.counts()}",
    ]
    if trial.failures:
        lines.append(f"\nTests that fail only with {cand.target}:")
        for nodeid, text in list(trial.failures.items())[:10]:
            # Plain text, not a backticked node-id: Serge's GPU steps key on
            # those, and this task opts out of them.
            lines.append(f"\n### {nodeid}\n{text[-3000:]}")
    if notes:
        lines.append("\n" + notes)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class Row:
    name: str
    raw: str
    proposal: str = ""
    status: str = ""
    link: str = ""


def render_report(
    rows: list[Row], *, dry_run: bool, preflight: str | None = None, grace_days: int = 7
) -> str:
    out = ["# Dependency nightly", ""]
    if dry_run:
        out += ["Dry run: nothing was sent to Serge.", ""]
    if preflight:
        out += [
            f"⚠️ **main does not install with uv's {grace_days}-day grace period.** "
            "Developers with `exclude-newer` cannot resolve it until the release "
            f"ages: {preflight}",
            "",
        ]
    if not rows:
        return "\n".join(out + ["No pinned or capped dependency has a candidate."])
    out += ["| Dependency | Today | Proposed | Status |", "|---|---|---|---|"]
    for r in rows:
        status = f"{r.status} ({r.link})" if r.link else r.status
        out.append(f"| {r.name} | `{r.raw}` | `{r.proposal}` | {status} |")
    return "\n".join(out) + "\n"


def pr_comment(cand: Candidate, trial: Trial, sha: str) -> str:
    if cand.toolchain:
        return _toolchain_comment(cand, trial, sha)
    head = {
        "clean": "✅ passes",
        "broken": "❌ still fails",
        "unresolvable": "⚠️ does not install",
        "error": "⚠️ could not be tried",
    }[trial.outcome]
    lines = [
        f"**Dependency nightly:** `{trial.installed or cand.new_raw}` on {sha[:10]} "
        f"{head}.",
        "",
        f"Ran the {len(trial.tests_run)} test file(s) that import "
        f"{cand.dep.name}, on CPU: {trial.counts()}. A failure counts only when the version allowed "
        "today passes it.",
    ]
    if trial.failures:
        lines += ["", "<details><summary>Failures</summary>", ""]
        for nodeid, text in list(trial.failures.items())[:10]:
            lines += [f"`{nodeid}`", "```", text[-1500:], "```"]
        lines += ["</details>"]
    if trial.preexisting:
        lines += ["", f"Also failing with the old version: {len(trial.preexisting)}."]
    if trial.detail and trial.outcome != "clean":
        lines += ["", "```", trial.detail[-1500:], "```"]
    return "\n".join(lines)


def _toolchain_comment(cand: Candidate, trial: Trial, sha: str) -> str:
    target = trial.installed or cand.new_raw
    if trial.outcome == "clean":
        lines = [
            f"**Dependency nightly:** `{target}` on {sha[:10]} ✅ passes "
            f"the repo checkers ({len(trial.tests_run)} from `make check-repo`)."
        ]
    elif trial.outcome == "broken":
        names = ", ".join(n.removeprefix("checker ") for n in trial.failures)
        lines = [
            f"**Dependency nightly:** `{target}` on {sha[:10]} ⚠️ **needs a "
            f"human.** These checkers fail with it and pass with the version "
            f"allowed today: {names}.",
            "",
            f"Run `make fix-repo` with `{target}` installed and push the result "
            "to this branch.",
            "",
            "<details><summary>Checker output</summary>",
            "",
            "```",
            next(iter(trial.failures.values()))[-3000:],
            "```",
            "</details>",
        ]
    else:
        lines = [
            f"**Dependency nightly:** `{target}` on {sha[:10]} ⚠️ could not be tried.",
            "",
            "```",
            trial.detail[-1500:],
            "```",
        ]
    if trial.preexisting:
        lines += [
            "",
            f"Also failing with the old version: {', '.join(trial.preexisting)}.",
        ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Phases
#
# A trial installs and runs releases nobody has reviewed, so it runs in a job
# with a read-only token and no OIDC. Writing (Serge, labels, comments) runs
# in other jobs that never execute third-party code. Those jobs read what a
# trial job uploaded as untrusted: ``propose`` re-derives every candidate
# itself and takes only the validated trial result from the plan, and
# ``comment`` posts only to the PRs ``propose`` recorded.
#
#   trial     (read-only)  -> plan.json      candidates, trial results, rows
#   propose   (writes)     -> state.json     dispatch to Serge, wait, label
#   pr-trial  (read-only)  -> pr-trials.json the trial again on each PR head
#   comment   (writes)     -> report         comment each PR, final report
#
# ``--phase all`` chains them in one process, through the same JSON.
# ---------------------------------------------------------------------------
_OUTCOMES = ("clean", "broken", "unresolvable", "error")
_CHECKER_KEY = re.compile(r"checker [A-Za-z0-9_]+")
_SHA = re.compile(r"[0-9a-f]{40}")


class UntrustedInputError(ValueError):
    """A plan or PR-trial file a read-only job wrote does not hold its shape."""


def _str(v, limit: int) -> str:
    if not isinstance(v, str):
        raise UntrustedInputError(f"expected a string, got {type(v).__name__}")
    return v[:limit]


def _int(v) -> int:
    if not isinstance(v, int) or isinstance(v, bool) or v < 0:
        raise UntrustedInputError(f"expected a count, got {v!r}")
    return v


def trial_to_json(t: Trial) -> dict:
    return dataclasses.asdict(t)


def trial_from_json(d) -> Trial:
    """A Trial from a file a trial job wrote, with every field checked and
    capped. Only counts and checker names ever reach an instruction."""
    if not isinstance(d, dict) or d.get("outcome") not in _OUTCOMES:
        raise UntrustedInputError("not a trial")
    tests = d.get("tests_run") or []
    failures = d.get("failures") or {}
    pre = d.get("preexisting") or []
    if not (
        isinstance(tests, list)
        and isinstance(failures, dict)
        and isinstance(pre, list)
        and len(tests) <= 1000
        and len(failures) <= 200
        and len(pre) <= 200
    ):
        raise UntrustedInputError("trial lists have the wrong shape")
    return Trial(
        d["outcome"],
        installed=_str(d.get("installed", ""), 300),
        tests_run=[_str(x, 500) for x in tests],
        failures={_str(k, 500): _str(v, 4000) for k, v in failures.items()},
        preexisting=[_str(x, 500) for x in pre],
        detail=_str(d.get("detail", ""), 5000),
        passed=_int(d.get("passed", 0)),
        skipped=_int(d.get("skipped", 0)),
    )


def cand_to_json(c: Candidate) -> dict:
    return {
        "raw": c.dep.raw,
        "current": str(c.current) if c.current is not None else None,
        "target": str(c.target),
        "uploaded": c.uploaded.isoformat(),
        "new_raw": c.new_raw,
        "toolchain": c.toolchain,
    }


def cand_from_json(d: dict) -> Candidate:
    """Only for state a writing job produced: not validated."""
    req = Requirement(d["raw"])
    extras = f"[{','.join(sorted(req.extras))}]" if req.extras else ""
    return Candidate(
        Dep(d["raw"], req.name, extras, req.specifier),
        Version(d["current"]) if d["current"] else None,
        Version(d["target"]),
        datetime.datetime.fromisoformat(d["uploaded"]),
        d["new_raw"],
        d["toolchain"],
    )


def _rows_from_json(items) -> list[Row]:
    if not isinstance(items, list) or len(items) > 500:
        raise UntrustedInputError("rows have the wrong shape")
    rows = []
    for r in items:
        r = r if isinstance(r, dict) else {}
        rows.append(
            Row(
                *(
                    _str(r.get(k, ""), 2000)
                    for k in ("name", "raw", "proposal", "status")
                )
            )
        )
    return rows


def _status_of(cand: Candidate, trial: Trial) -> str:
    status = f"trial {trial.outcome}"
    if cand.toolchain:
        status = f"toolchain trial {trial.outcome}"
        if trial.tests_run:
            status += (
                f" ({trial.passed}/{len(trial.tests_run)} checkers pass"
                + (
                    ", needs a human: "
                    + ", ".join(n.removeprefix("checker ") for n in trial.failures)
                    if trial.failures
                    else ""
                )
                + (
                    f"; already failing: {', '.join(trial.preexisting)}"
                    if trial.preexisting
                    else ""
                )
                + ")"
            )
    elif trial.outcome == "clean" and not trial.tests_run:
        status += " (installs and imports; no test imports it)"
    elif trial.tests_run:
        status += f" ({trial.counts()})"
    if trial.outcome in ("unresolvable", "error") and trial.detail:
        status += f": {uv_reason(trial.detail)}"
    return status


def _sendable(cand: Candidate, trial: Trial) -> str | None:
    """``bump``, ``fix`` or None: what a trial asks Serge for."""
    if trial.outcome in ("unresolvable", "error"):
        return None
    return "bump" if trial.outcome == "clean" or cand.toolchain else "fix"


def _candidates(args, setup_text: str, gh_token: str | None):
    """(candidate, row) for every dependency with one, and the rows of those
    already proposed. Reads PyPI and GitHub; runs no third-party code."""
    deps = [d for d in parse_deps(setup_text) if d.kind]
    if args.only:
        wanted = {canonicalize_name(n) for n in args.only}
        deps = [d for d in deps if d.key in wanted]
    toolchain = toolchain_names(setup_text)
    now = datetime.datetime.now(datetime.timezone.utc)
    open_pulls = list_open_pulls(args.repo, gh_token)
    rows: list[Row] = []
    queue: list[tuple[Candidate, Row]] = []
    for dep in deps:
        cand = pick_candidate(dep, fetch_releases(dep.name), now, args.cooldown_days)
        if cand is None:
            continue
        cand.toolchain = dep.key in toolchain
        row = Row(dep.name, dep.raw, cand.new_raw)
        rows.append(row)
        why = already_proposed(cand, open_pulls, args.repo, gh_token)
        if why:
            row.status = f"skipped, {why}"
            continue
        queue.append((cand, row))
    return rows, queue


def trial_phase(args, gh_token: str | None) -> dict:
    setup_text = (args.transformers_dir / "setup.py").read_text()
    preflight = grace_period_preflight(
        args.transformers_dir,
        f"origin/{args.base_ref}",
        args.python,
        args.local_grace_days,
    )
    rows, queue = _candidates(args, setup_text, gh_token)
    tried: list[dict] = []
    bumps = fixes = trials = 0
    for cand, row in queue:
        if trials >= args.max_trials or (
            bumps >= args.max_bumps and fixes >= args.max_fix_tasks
        ):
            row.status = "not tried tonight (cap reached)"
            continue
        trials += 1
        print(f"\n== {cand.dep.name}: {cand.dep.raw} -> {cand.new_raw}", flush=True)
        trial = run_trial(
            args.transformers_dir,
            f"origin/{args.base_ref}",
            cand,
            python_version=args.python,
            max_test_files=args.max_test_files,
        )
        row.status = _status_of(cand, trial)
        kind = _sendable(cand, trial)
        if kind is None:
            continue
        if (kind == "bump" and bumps >= args.max_bumps) or (
            kind == "fix" and fixes >= args.max_fix_tasks
        ):
            row.status += ", not sent (cap reached)"
            continue
        bumps += kind == "bump"
        fixes += kind == "fix"
        if args.dry_run:
            row.status += ", would send to Serge"
        tried.append(
            {
                "row": rows.index(row),
                "name": cand.dep.name,
                "target": str(cand.target),
                "trial": trial_to_json(trial),
            }
        )
    return {
        "preflight": preflight,
        "rows": [dataclasses.asdict(r) for r in rows],
        "tried": tried,
    }


def propose_phase(args, plan: dict, gh_token: str | None, serge_token: str) -> dict:
    """Send each tried candidate to Serge, wait for its PR and label it.

    ``plan`` came from a job that ran unreviewed code: only its trial results
    are used, after validation. The candidate is derived again here from this
    job's own checkout and PyPI, and must match the one that was tried."""
    if not isinstance(plan, dict):
        raise UntrustedInputError("plan is not an object")
    rows = _rows_from_json(plan.get("rows"))
    setup_text = (args.transformers_dir / "setup.py").read_text()
    _, queue = _candidates(args, setup_text, gh_token)
    fresh = {(c.dep.key, str(c.target)): c for c, _ in queue}
    tried = plan.get("tried") or []
    if not isinstance(tried, list):
        raise UntrustedInputError("tried is not a list")

    sent: list[tuple[Candidate, int, str]] = []
    bumps = fixes = 0
    for item in tried[: args.max_trials]:
        try:
            idx = _int(item["row"])
            row = rows[idx]
            key = (
                canonicalize_name(_str(item["name"], 200)),
                _str(item["target"], 100),
            )
            trial = trial_from_json(item["trial"])
        except (UntrustedInputError, KeyError, IndexError, TypeError) as e:
            print(f"  skipping a malformed plan entry: {e}", flush=True)
            continue
        cand = fresh.get(key)
        if cand is None:
            row.status += ", not sent (candidate changed or already proposed)"
            continue
        if cand.toolchain and not all(
            _CHECKER_KEY.fullmatch(k) for k in trial.failures
        ):
            row.status += ", not sent (invalid trial result)"
            continue
        kind = _sendable(cand, trial)
        if kind is None:
            continue
        if kind == "bump":
            if bumps >= args.max_bumps:
                row.status += ", not sent (cap reached)"
                continue
            bumps += 1
            instruction = clean_instruction(cand, trial)
            context = trial_context(cand, trial, "")
        else:
            if fixes >= args.max_fix_tasks:
                row.status += ", not sent (cap reached)"
                continue
            fixes += 1
            notes = release_notes(cand.dep.name, cand.current, cand.target, gh_token)
            instruction = broken_instruction(cand)
            context = trial_context(cand, trial, notes)
        payload = build_task_payload(
            args.repo,
            args.base_ref,
            instruction,
            context,
            cand.title,
            branch_prefix=f"{BRANCH_PREFIX}/{cand.dep.key}-{cand.target}",
            slack_channel=args.slack_channel or None,
        )
        payload["gpu_verify"] = False
        try:
            resp = dispatch_to_serge(
                args.serge_url, serge_token, payload, timeout=args.serge_timeout
            )
        except SergeDispatchError as e:
            row.status += f", Serge refused: {str(e).splitlines()[0][:160]}"
            continue
        job_id = str(resp.get("id") or "")
        row.status += ", sent to Serge"
        if job_id:
            sent.append((cand, idx, job_id))

    opened = wait_for_serge(args, sent, rows, gh_token, serge_token)
    return {
        "preflight": plan.get("preflight")
        if isinstance(plan.get("preflight"), str)
        else None,
        "rows": [dataclasses.asdict(r) for r in rows],
        "opened": opened,
    }


def wait_for_serge(args, sent, rows, gh_token, serge_token) -> list[dict]:
    """Wait for each task; label every PR it opens. Returns those PRs."""
    deadline = time.monotonic() + args.reconcile_timeout
    pending = list(sent)
    opened: list[dict] = []
    while pending and time.monotonic() < deadline:
        time.sleep(60)
        token = mint_serge_oidc_token() or serge_token
        for item in list(pending):
            cand, idx, job_id = item
            detail = poll_serge_task(args.serge_url, token, args.repo, job_id)
            status = detail.get("status")
            if status not in _TERMINAL:
                continue
            pending.remove(item)
            row = rows[idx]
            result = detail.get("result") or {}
            number = result.get("pr_number")
            if status != "published" or not number:
                row.status += f", Serge: {status}"
                continue
            row.link = f"#{number}"
            row.status += ", PR opened"
            add_label(args.repo, number, PR_LABEL, gh_token)
            opened.append({"row": idx, "pr": int(number), "cand": cand_to_json(cand)})
    for _, idx, _ in pending:
        rows[idx].status += ", still running at reconcile timeout"
    return opened


def pr_trial_phase(args, state: dict) -> dict:
    """The same trial on each PR head Serge opened."""
    results = []
    for item in state.get("opened") or []:
        number, cand = item["pr"], cand_from_json(item["cand"])
        rc, _ = _run(
            [
                "git",
                "-C",
                str(args.transformers_dir),
                "fetch",
                "-q",
                "origin",
                f"+refs/pull/{number}/head:refs/remotes/origin/pr/{number}",
            ],
            timeout=600,
        )
        if rc:
            results.append({"pr": number, "error": "head fetch failed"})
            continue
        ref = f"origin/pr/{number}"
        _, sha = _run(["git", "-C", str(args.transformers_dir), "rev-parse", ref])
        trial = run_trial(
            args.transformers_dir,
            ref,
            cand,
            python_version=args.python,
            max_test_files=args.max_test_files,
            edit_setup=False,
        )
        results.append(
            {"pr": number, "sha": sha.strip(), "trial": trial_to_json(trial)}
        )
    return {"results": results}


def comment_phase(args, state: dict, pr_trials, gh_token: str | None) -> str:
    """Comment each PR with its head trial and render the night's report.

    ``state`` is this workflow's own; ``pr_trials`` came from a job that ran
    unreviewed code, so it only fills in PRs ``state`` names."""
    rows = [Row(**r) for r in state["rows"]]
    by_pr: dict[int, dict] = {}
    if isinstance(pr_trials, dict) and isinstance(pr_trials.get("results"), list):
        for r in pr_trials["results"]:
            if isinstance(r, dict) and isinstance(r.get("pr"), int):
                by_pr.setdefault(r["pr"], r)
    for item in state.get("opened") or []:
        row, number = rows[item["row"]], item["pr"]
        cand = cand_from_json(item["cand"])
        result = by_pr.get(number)
        if result is None:
            row.status += ", no PR trial"
            continue
        if "error" in result:
            row.status += ", head fetch failed"
            continue
        try:
            sha = _str(result.get("sha"), 40)
            if not _SHA.fullmatch(sha):
                raise UntrustedInputError("not a commit sha")
            trial = trial_from_json(result.get("trial"))
        except UntrustedInputError as e:
            row.status += f", invalid PR trial ({e})"
            continue
        row.status += f", PR trial {trial.outcome}"
        comment_on_pr(args.repo, number, pr_comment(cand, trial, sha), gh_token)
    return render_report(
        rows,
        dry_run=False,
        preflight=state.get("preflight"),
        grace_days=args.local_grace_days,
    )


def _plan_report(args, plan: dict) -> str:
    return render_report(
        [Row(**r) for r in plan["rows"]],
        dry_run=args.dry_run,
        preflight=plan["preflight"],
        grace_days=args.local_grace_days,
    )


def _roundtrip(obj: dict) -> dict:
    return json.loads(json.dumps(obj))


def _read_json(path: Path | None):
    if path is None:
        raise SystemExit("this phase needs its input file")
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _write_report(args, report: str) -> None:
    args.report_out.write_text(report)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(report)
    print("\n" + report)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dependency-nightly", description=__doc__)
    ap.add_argument(
        "--phase",
        choices=("all", "trial", "propose", "pr-trial", "comment"),
        default="all",
        help="one job of the workflow; `all` runs every phase in this process",
    )
    ap.add_argument("--plan", type=Path, help="trial writes it, propose reads it")
    ap.add_argument("--state", type=Path, help="propose writes it, the rest read it")
    ap.add_argument(
        "--pr-trials", type=Path, help="pr-trial writes it, comment reads it"
    )
    ap.add_argument("--transformers-dir", type=Path, required=True)
    ap.add_argument("--repo", default="huggingface/transformers")
    ap.add_argument("--base-ref", default="main")
    ap.add_argument("--cooldown-days", type=int, default=DEFAULT_COOLDOWN_DAYS)
    ap.add_argument("--local-grace-days", type=int, default=DEFAULT_LOCAL_GRACE_DAYS)
    ap.add_argument("--max-bumps", type=int, default=5, help="clean trials sent")
    ap.add_argument("--max-fix-tasks", type=int, default=2, help="broken trials sent")
    ap.add_argument("--max-trials", type=int, default=8)
    ap.add_argument("--max-test-files", type=int, default=40)
    ap.add_argument("--python", default="3.11")
    ap.add_argument("--only", action="append", default=[], help="limit to these")
    ap.add_argument("--serge-url", default="https://serge.huggingface.tech")
    ap.add_argument("--serge-timeout", type=int, default=240)
    ap.add_argument("--reconcile-timeout", type=int, default=3600)
    ap.add_argument("--slack-channel", default="")
    ap.add_argument("--report-out", type=Path, default=Path("deps-report.md"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    gh_token = os.environ.get("GITHUB_TOKEN")
    serge_token = os.environ.get("SERGE_OIDC_TOKEN") or ""
    needs_serge = args.phase == "propose" or (args.phase == "all" and not args.dry_run)
    if needs_serge and not serge_token:
        print("SERGE_OIDC_TOKEN is not set (or pass --dry-run)", file=sys.stderr)
        return 2

    if args.phase == "trial":
        plan = trial_phase(args, gh_token)
        if args.plan:
            args.plan.write_text(json.dumps(plan))
        _write_report(args, _plan_report(args, plan))
    elif args.phase == "propose":
        state = propose_phase(args, _read_json(args.plan), gh_token, serge_token)
        (args.state or Path("deps-state.json")).write_text(json.dumps(state))
    elif args.phase == "pr-trial":
        state = _read_json(args.state)
        (args.pr_trials or Path("deps-pr-trials.json")).write_text(
            json.dumps(pr_trial_phase(args, state))
        )
    elif args.phase == "comment":
        state = _read_json(args.state)
        _write_report(
            args, comment_phase(args, state, _read_json(args.pr_trials), gh_token)
        )
    else:
        plan = trial_phase(args, gh_token)
        if args.dry_run:
            _write_report(args, _plan_report(args, plan))
            return 0
        state = propose_phase(args, _roundtrip(plan), gh_token, serge_token)
        pr_trials = _roundtrip(pr_trial_phase(args, state))
        _write_report(args, comment_phase(args, state, pr_trials, gh_token))
    return 0


if __name__ == "__main__":
    sys.exit(main())
