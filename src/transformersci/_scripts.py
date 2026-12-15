"""Console-script entry points that need an optional extra.

The package has no base dependencies; each command's imports come from one
extra. Installing ``transformers-ci[mcp]`` still installs every console script,
so a command whose extra is missing must say which one to install rather than
die on a ModuleNotFoundError traceback.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable

INSTALL = "pip install 'transformers-ci[{extra}] @ git+https://github.com/huggingface/transformers-ci'"


def _needs(target: str, extra: str, requires: str = "") -> Callable[[], object]:
    """``requires``: a module the command imports lazily, checked up front."""
    module_name, _, attribute = target.partition(":")

    def main() -> object:
        try:
            if requires:
                importlib.import_module(requires)
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as error:
            if (error.name or "").split(".")[0] == "transformersci":
                raise  # our own bug, not a missing extra
            command = sys.argv[0].rsplit("/", 1)[-1]
            print(
                f"{command} needs the [{extra}] extra (missing module "
                f"{error.name!r}):\n  {INSTALL.format(extra=extra)}",
                file=sys.stderr,
            )
            raise SystemExit(2) from None
        return getattr(module, attribute)()

    return main


integration_failure_triage = _needs(
    "transformersci.agentic.integration_failure_triage:main", "agentic"
)
dashboard_failure_triage = _needs(
    "transformersci.agentic.dashboard_failure_triage:main", "agentic"
)
itf_auto_merge_sweep = _needs("transformersci.agentic.auto_merge_sweep:main", "agentic")
dependency_nightly = _needs("transformersci.agentic.dependency_nightly:main", "agentic")
serge_verify_verdict = _needs(
    "transformersci.agentic.serge_verify_verdict:main", "agentic"
)
assign_reviewers = _needs("transformersci.reviewers.assign:main", "reviewers")
docs_check = _needs(
    "transformersci.agentic.docs_check:main", "docs-check", requires="reviewbot"
)
mcp_server = _needs("transformersci.mcp.server:main", "mcp")
