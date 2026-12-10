"""tci: the Transformers CI dashboard from the shell (JSON on stdout).

    tci failure tests/models/x/test_modeling_x.py::XTest::test_y --run 47598193027
    tci history tests/models/x/test_modeling_x.py::XTest::test_y --days 7
    tci run 47598193027 --job run_models_gpu
    tci pr 51736
    tci health --model llama --sticky

The same read-only client as the MCP server (``transformers-ci-mcp``), for
agents and people with a shell: pipe it into jq. Errors go to stderr, exit 1.
Needs no extra beyond the base install.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from transformersci.mcp.client import (
    DEFAULT_REPOSITORY,
    DashboardClient,
    DashboardError,
    TRACEBACK_TAIL_CHARS,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tci",
        description=__doc__.split("\n\n")[0],
        epilog="\n\n".join(__doc__.split("\n\n")[1:]),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Accepted before or after the command: `tci pr 5 --compact` works too.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--url",
        default=argparse.SUPPRESS,
        help="dashboard URL (default: $TCI_DASHBOARD_URL or production)",
    )
    common.add_argument(
        "--timeout",
        type=float,
        default=argparse.SUPPRESS,
        help="seconds per request (default: $TCI_DASHBOARD_TIMEOUT or 45)",
    )
    common.add_argument(
        "--compact",
        action="store_true",
        default=argparse.SUPPRESS,
        help="one-line JSON (the default when stdout is not a terminal)",
    )
    common.add_argument(
        "--pretty",
        action="store_true",
        default=argparse.SUPPRESS,
        help="indented JSON (the default on a terminal)",
    )
    common.add_argument(
        "--fields",
        default=argparse.SUPPRESS,
        help="comma-separated keys to keep, dotted for nested ones, e.g. details.parsed,device",
    )
    for action in common._actions:
        parser._add_action(action)
    sub = parser.add_subparsers(dest="command", required=True)
    add_parser = sub.add_parser
    sub.add_parser = lambda *a, **k: add_parser(*a, parents=[common], **k)  # type: ignore[method-assign]

    p = sub.add_parser(
        "failure",
        help="one test's failure in one run (traceback, actual/expected, device)",
    )
    p.add_argument("nodeid")
    p.add_argument(
        "--run", help="GitHub Actions run id (default: latest failing run, 7 days)"
    )
    p.add_argument("--trace", help="trace id instead of --run")
    p.add_argument(
        "--max-chars",
        type=int,
        default=TRACEBACK_TAIL_CHARS,
        help=f"traceback tail to keep (default {TRACEBACK_TAIL_CHARS})",
    )
    p.add_argument(
        "--traceback",
        action="store_const",
        const=200000,
        dest="max_chars",
        help="the whole traceback",
    )

    p = sub.add_parser("history", help="a test's recent runs and output periods")
    p.add_argument("nodeid")
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--scope", choices=("all", "main", "prs"), default="all")
    p.add_argument("--limit", type=int, default=50)

    p = sub.add_parser("run", help="failing tests of one run")
    p.add_argument("run_id")
    p.add_argument("--job")
    p.add_argument("--all", action="store_true", help="include passing tests")
    p.add_argument("--limit", type=int, default=500)

    p = sub.add_parser("pr", help="a PR's CI lanes, jobs and failing tests")
    p.add_argument("pr")

    p = sub.add_parser("pr-rerun", help="what 'Rerun failed' would rerun")
    p.add_argument("pr")

    p = sub.add_parser(
        "pr-queue", help="do these tests fail for other PRs in the merge queue?"
    )
    p.add_argument("pr")
    p.add_argument("nodeids", nargs="+")

    p = sub.add_parser("pr-diff", help="a PR's diff")
    p.add_argument("pr")
    p.add_argument("--max-chars", type=int, default=60000)
    p.add_argument("--repository", default=DEFAULT_REPOSITORY)

    p = sub.add_parser("pr-comments", help="inline review comments")
    p.add_argument("pr")
    p.add_argument("--repository", default=DEFAULT_REPOSITORY)

    p = sub.add_parser("pr-labels", help="labels, category, new model")
    p.add_argument("pr")

    p = sub.add_parser("health", help="tests failing on main, worst first")
    p.add_argument("--days", type=int, choices=(7, 14, 30), default=14)
    p.add_argument("--category", choices=("failure", "slow"))
    p.add_argument("--model")
    p.add_argument("--job")
    p.add_argument("--search", help="substring match over nodeid + signal")
    p.add_argument("--signal", help="exact match on the error signal, e.g. torch.OutOfMemoryError")
    p.add_argument("--sticky", action="store_true")
    p.add_argument("--include-cleared", action="store_true")
    p.add_argument("--unclaimed", action="store_true")
    p.add_argument("--limit", type=int, default=50)

    for name, help_text in (
        ("trend", "daily failure rate per lane"),
        ("events", "models added, torch/python bumps"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--days", type=int, choices=(7, 14, 30), default=14)

    for name, help_text in (
        ("related", "related issues and PRs"),
        ("fixes", "probable fix PR and serge's fix PRs"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("nodeid")
        p.add_argument("trace")

    p = sub.add_parser("branch-runs", help="recent main/branch runs")
    p.add_argument("--days", type=int, choices=(7, 14, 21), default=7)
    p.add_argument("--limit", type=int, choices=(10, 20, 30), default=10)
    p.add_argument("--main", action="store_true")

    p = sub.add_parser("mic", help="model integration contract failures")
    p.add_argument("--days", type=int, choices=(1, 7, 14, 30), default=7)
    p.add_argument("--scope", choices=("main", "prs", "all"), default="main")
    p.add_argument("--group", choices=("model", "pr"), default="model")
    p.add_argument("--all-failures", action="store_true", help="not only sticky ones")
    p.add_argument("--limit", type=int, default=100)
    return parser


def run(args: argparse.Namespace, client: DashboardClient) -> Any:
    c, a = client, args
    commands = {
        "failure": lambda: c.test_failure(a.nodeid, a.trace, a.run, a.max_chars),
        "history": lambda: c.test_history(a.nodeid, a.days, a.scope, None, a.limit),
        "run": lambda: c.run_failures(a.run_id, a.job, a.all, a.limit),
        "pr": lambda: c.pr_ci_status(a.pr),
        "pr-rerun": lambda: c.pr_rerun_status(a.pr),
        "pr-queue": lambda: c.pr_merge_queue_history(a.pr, a.nodeids),
        "pr-diff": lambda: c.pr_diff(a.pr, a.repository, a.max_chars),
        "pr-comments": lambda: c.pr_review_comments(a.pr, a.repository),
        "pr-labels": lambda: c.pr_labels(a.pr),
        "health": lambda: c.project_health(
            a.days,
            a.category,
            a.model,
            a.job,
            a.search,
            a.signal,
            a.sticky,
            a.include_cleared,
            a.unclaimed,
            a.limit,
        ),
        "trend": lambda: c.project_health_trend(a.days),
        "events": lambda: c.project_health_events(a.days),
        "related": lambda: c.test_related_threads(a.trace, a.nodeid),
        "fixes": lambda: c.test_fix_candidates(a.trace, a.nodeid),
        "branch-runs": lambda: c.branch_runs(a.days, a.limit, a.main),
        "mic": lambda: c.mic_failures(
            a.days, a.scope, a.group, not a.all_failures, a.limit
        ),
    }
    return commands[a.command]()


_MISSING = object()


def _pick(value: Any, path: list[str]) -> Any:
    """``path`` inside ``value``; a list maps over its items (``details.parsed``)."""
    if not path:
        return value
    if isinstance(value, list):
        picked = [_pick(item, path) for item in value]
        picked = [item for item in picked if item is not _MISSING]
        return picked if picked else _MISSING
    if isinstance(value, dict) and path[0] in value:
        return _pick(value[path[0]], path[1:])
    return _MISSING


def select_fields(result: dict, fields: str) -> dict:
    """Keep only ``fields`` (comma-separated, dotted for nested keys)."""
    selected = {}
    for field in (f.strip() for f in fields.split(",")):
        if not field:
            continue
        value = _pick(result, field.split("."))
        if value is _MISSING:
            raise KeyError(f"no field {field}; top-level keys: {', '.join(result)}")
        selected[field] = value
    return selected


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    client = DashboardClient(
        getattr(args, "url", None), timeout=getattr(args, "timeout", None)
    )
    try:
        result = run(args, client)
    except (ValueError, DashboardError) as error:
        print(f"tci {args.command}: {error}", file=sys.stderr)
        return 1
    fields = getattr(args, "fields", None)
    if fields and isinstance(result, dict):
        try:
            result = select_fields(result, fields)
        except KeyError as error:
            print(f"tci {args.command}: {error.args[0]}", file=sys.stderr)
            return 1
    pretty = getattr(args, "pretty", False) or (
        sys.stdout.isatty() and not getattr(args, "compact", False)
    )
    json.dump(result, sys.stdout, indent=2 if pretty else None)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
