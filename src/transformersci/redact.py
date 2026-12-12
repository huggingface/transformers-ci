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
"""Mask credentials in CI output before it leaves the runner.

GitHub masks secrets in job logs, never in uploaded artifacts. ``pytest
--showlocals`` prints the locals of every failing frame, so a test that fails
inside an authenticated Hub call writes ``{'authorization': 'Bearer hf_...'}``
into its report, and the serge verify workflow uploaded that report as a public
artifact every night (2026-11-27 .. 2026-12-12) until the token was revoked.

Two layers, both stdlib only so the module works without any extra:

* the values of secret-looking environment variables (``HF_TOKEN``, ``*_TOKEN``,
  ``*_SECRET``, ...) are masked wherever they appear, whatever their shape;
* known credential shapes (Hub, GitHub, bearer and basic auth headers) are masked
  even when the value is not in the environment.

Usage::

    python3 -m transformersci.redact run -- sh -e script.sh   # filter a command's output
    python3 -m transformersci.redact files reports/*.json      # rewrite files in place
    some-command | python3 -m transformersci.redact             # filter stdin
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Iterable, Mapping

MASK = "***"

# An env var is treated as a secret when its name says so. Values shorter than
# MIN_SECRET_LEN are ignored: masking "1" or "yes" everywhere would wreck the log.
_SECRET_NAME = re.compile(
    r"(TOKEN(?!IZER)|SECRET|PASSWORD|PASSWD|API_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH(?!OR))",
    re.IGNORECASE,
)
MIN_SECRET_LEN = 8

_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Hugging Face user/org tokens (and the legacy org API keys).
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}"), "hf_" + MASK),
    (re.compile(r"\bapi_org_[A-Za-z0-9]{20,}"), "api_org_" + MASK),
    # GitHub tokens: classic, OAuth, app, refresh and fine-grained PATs.
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"), "gh_" + MASK),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{30,}"), "github_pat_" + MASK),
    # Authorization header values, whatever the token looks like. "basic" and
    # "token" schemes only next to the header name: alone they are English.
    (re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1" + MASK),
    (
        re.compile(
            r"(?i)(authorization['\"]?\s*[:=]\s*['\"]?(?:basic|token)\s+)"
            r"[A-Za-z0-9._~+/=-]{8,}"
        ),
        r"\1" + MASK,
    ),
    # Credentials in a URL: https://user:secret@host
    (
        re.compile(r"(?i)(\b[a-z][a-z0-9+.-]*://[^/\s:@]+:)[^/\s@]+@"),
        r"\1" + MASK + "@",
    ),
)


def secret_values(environ: Mapping[str, str] | None = None) -> list[str]:
    """Values of the secret-looking variables in ``environ``, longest first."""
    env = os.environ if environ is None else environ
    values = {
        value
        for name, value in env.items()
        if _SECRET_NAME.search(name) and len(value.strip()) >= MIN_SECRET_LEN
    }
    return sorted((v.strip() for v in values), key=len, reverse=True)


class Redactor:
    def __init__(self, secrets: Iterable[str] = ()) -> None:
        self.secrets = [s for s in secrets if len(s) >= MIN_SECRET_LEN]

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Redactor:
        return cls(secret_values(environ))

    def __call__(self, text: str) -> str:
        for secret in self.secrets:
            if secret in text:
                text = text.replace(secret, MASK)
        for pattern, replacement in _PATTERNS:
            text = pattern.sub(replacement, text)
        return text


def redact(text: str, environ: Mapping[str, str] | None = None) -> str:
    """Mask every credential in ``text`` (env secrets + known token shapes)."""
    return Redactor.from_env(environ)(text)


def _decode(line: bytes) -> str:
    return line.decode("utf-8", errors="surrogateescape")


def _encode(text: str) -> bytes:
    return text.encode("utf-8", errors="surrogateescape")


def filter_stream(src, dst, redactor: Redactor) -> None:
    """Copy ``src`` to ``dst`` line by line, masked, flushing every line."""
    for line in iter(src.readline, b""):
        dst.write(_encode(redactor(_decode(line))))
        dst.flush()


def run(cmd: list[str], redactor: Redactor) -> int:
    """Run ``cmd`` with stdout+stderr masked onto our stdout; return its exit code."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert proc.stdout is not None
    filter_stream(proc.stdout, sys.stdout.buffer, redactor)
    return proc.wait()


def redact_files(paths: Iterable[str], redactor: Redactor) -> int:
    """Rewrite each file in place, masked. Returns how many files changed."""
    changed = 0
    for path in paths:
        if not os.path.isfile(path):
            continue
        with open(path, "rb") as fh:
            before = _decode(fh.read())
        after = redactor(before)
        if after != before:
            with open(path, "wb") as fh:
                fh.write(_encode(after))
            changed += 1
    return changed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python3 -m transformersci.redact",
        description="Mask credentials (secret env values, Hub/GitHub tokens, "
        "auth headers) in command output or files. With no subcommand, filters stdin.",
    )
    sub = ap.add_subparsers(dest="action")
    p_run = sub.add_parser("run", help="run a command, masking its stdout and stderr")
    p_run.add_argument("cmd", nargs=argparse.REMAINDER)
    p_files = sub.add_parser("files", help="mask files in place")
    p_files.add_argument("paths", nargs="*")
    args = ap.parse_args(argv)

    redactor = Redactor.from_env()
    if args.action == "run":
        cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
        if not cmd:
            ap.error("run needs a command")
        return run(cmd, redactor)
    if args.action == "files":
        changed = redact_files(args.paths, redactor)
        print(f"redact: masked credentials in {changed} file(s)", file=sys.stderr)
        return 0
    filter_stream(sys.stdin.buffer, sys.stdout.buffer, redactor)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
