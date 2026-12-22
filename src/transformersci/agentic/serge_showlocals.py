"""Pytest plugin for serge's GPU verify runs: make the ACTUAL output visible.

Loaded with ``-p transformersci.agentic.serge_showlocals`` next to
``--showlocals`` by ``serge-verify-slow.yml``. What it prints lands in the JUnit
``<failure>`` body, which :mod:`.serge_verify_verdict` distills for serge.
"""

from __future__ import annotations

import functools


def _show(value) -> str:
    try:
        return repr(value)
    except Exception as exc:  # a broken CUDA context cannot be read back
        return f"<unprintable {type(value).__name__}: {type(exc).__name__}>"


def show_compared_values(assert_close):
    """Wrap ``torch.testing.assert_close`` to append the two compared values.

    torch reports only diff STATS. ``--showlocals`` prints whole locals, but the
    test usually compares a slice (``output[0, :2, :30]``) of a tensor the
    verdict tool caps, so the values an expectation update needs were cut off.
    Arguments are named by position: tests pass expected and actual either way.
    """

    @functools.wraps(assert_close)
    def wrapper(*args, **kwargs):
        __tracebackhide__ = True  # keep the test's own line as the last frame
        try:
            return assert_close(*args, **kwargs)
        except AssertionError as exc:
            pair = [*args[:2]]
            pair += [kwargs[k] for k in ("actual", "expected")[len(pair) :]]
            exc.args = (
                f"{exc}\n\nCompared values, in full:\n"
                f"1st argument = {_show(pair[0])}\n"
                f"2nd argument = {_show(pair[1])}",
            )
            raise

    return wrapper


def pytest_configure(config) -> None:
    import torch

    # threshold: print tensors up to 10k elements in full (no `[…]`); sci_mode
    # off + fixed precision so values are copy-pasteable.
    torch.set_printoptions(threshold=10_000, precision=6, sci_mode=False, linewidth=200)
    # Collapse nn.Module reprs to one line: --showlocals otherwise dumps the whole
    # model (~150KB), crowding the tensors out of serge's traceback budget.
    # The verify pod is ephemeral, so patching torch in place is safe.
    torch.nn.Module.__repr__ = lambda self: f"<{type(self).__name__}>"
    torch.testing.assert_close = show_compared_values(torch.testing.assert_close)
