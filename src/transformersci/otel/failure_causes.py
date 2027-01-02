"""Why sticky tests fail: each one's error message sorted into a cause group.

Fix failures' header counts them. A row only carries the error type, so the
message has to come from the test's trace: a background thread reads the sticky
rows' traces one at a time (a trace can be large) and remembers each result. A
run's messages never change, so a test is read again only when it fails in a
newer run, and its previous cause stays visible until then.
"""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable
from typing import Any

OTHER = "Other"

# First match wins, on the whole exception message. The monthly Serge Failures
# report uses the same groups.
CAUSES: tuple[tuple[str, str], ...] = (
    ("Export blocked by a data-dependent size", r"data-dependent expression"),
    (
        "Tensors on different devices",
        r"same device|is on cuda|on cpu or on the same|have the same device type|Triton",
    ),
    ("max() of an empty list", r"max\(\) arg"),
    ("Model was never split (no hf_device_map)", r"hf_device_map"),
    (
        "Meta tensor during offload",
        r"meta tensor|expected device meta|Meta tensors",
    ),
    (
        "Checkpoint too big for the runner",
        r"offloaded to the disk|dispatched on the CPU|out of memory",
    ),
    (
        "Output differs from expected value",
        r"not close|Lists differ|not equal|!= |np\.False|is not true|assert ",
    ),
    ("Wrong dtype", r"dtype|Half"),
)
_PATTERNS = tuple((name, re.compile(pattern)) for name, pattern in CAUSES)

MAX_TESTS = 4096
RETRY_SECONDS = 600.0


def classify(message: str) -> str:
    return next((name for name, pattern in _PATTERNS if pattern.search(message)), OTHER)


class CauseStore:
    """nodeid -> cause, filled one trace at a time by :meth:`read_next`."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._wanted: OrderedDict[str, str] = OrderedDict()  # nodeid -> trace_id
        self._causes: OrderedDict[str, tuple[str, str]] = OrderedDict()
        self._retry_at: dict[str, float] = {}

    def want(self, rows: Iterable[dict[str, Any]]) -> None:
        """Queue the sticky failures whose latest run has not been read."""
        # A test failing in two jobs has two rows: its latest run speaks for it,
        # or each job's trace would evict the other's on every refresh.
        latest: dict[str, tuple[float, str]] = {}
        for row in rows:
            if row["category"] != "failure" or not row["sticky"]:
                continue
            seen = (row["last_seen"], row["trace_id"])
            latest[row["nodeid"]] = max(seen, latest.get(row["nodeid"], seen))
        with self._lock:
            for nodeid, (_, trace_id) in latest.items():
                known = self._causes.get(nodeid)
                if not trace_id or (known and known[0] == trace_id):
                    continue
                self._wanted[nodeid] = trace_id
                self._wanted.move_to_end(nodeid)
            while len(self._wanted) > MAX_TESTS:
                self._wanted.popitem(last=False)

    def snapshot(self) -> dict[str, str]:
        with self._lock:
            return {nodeid: cause for nodeid, (_, cause) in self._causes.items()}

    def read_next(
        self,
        read_messages: Callable[[str], dict[str, str] | None],
        now: Callable[[], float] = time.monotonic,
    ) -> bool:
        """Read one queued trace; False when there is nothing to read now.

        ``read_messages`` maps a trace id to its failing tests' messages, or
        None when the trace could not be read (tried again later).
        """
        with self._lock:
            at = now()
            self._retry_at = {k: t for k, t in self._retry_at.items() if t > at}
            trace_id = next(
                (t for t in self._wanted.values() if t not in self._retry_at), None
            )
        if trace_id is None:
            return False
        try:
            messages = read_messages(trace_id)
        except Exception:
            messages = None
        with self._lock:
            if messages is None:
                self._retry_at[trace_id] = now() + RETRY_SECONDS
                return True
            for nodeid in [n for n, t in self._wanted.items() if t == trace_id]:
                del self._wanted[nodeid]
                self._causes[nodeid] = (trace_id, classify(messages.get(nodeid, "")))
                self._causes.move_to_end(nodeid)
            while len(self._causes) > MAX_TESTS:
                self._causes.popitem(last=False)
        return True


_store = CauseStore()


def store() -> CauseStore:
    return _store
