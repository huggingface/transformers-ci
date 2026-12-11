"""Model importance: the order Fix failures sorts by, and the order the nightly
integration-failure triage picks its targets in.

Three sources, read live and rebuilt when the copy in hand is older than a day:

- ``IMPORTANT_MODELS`` from transformers' ``utils/important_files.py`` (GitHub API);
- the Hub's 100 most downloaded models;
- the Hub's 100 trending models.

A Hub repo counts for the transformers model whose ``config.model_type`` it
declares (GGUF and other non-transformers repos declare none and are skipped).
Each list gives a model ``(101 - rank) / 100`` per repo, summed over its repos,
so a model with many popular checkpoints (bert) outranks one with a single one;
``IMPORTANT_MODELS`` adds a flat bonus. Only models with a ``tests/models/<name>``
directory are ranked.

The exporter's NetworkPolicy blocks huggingface.co, so the Hub is read through
the egress proxy the WDYT? calls use (``PYTEST_TRACE_EXPORTER_LLM_PROXY``).
A rebuild runs in the background: a request never waits on it, and gets the
previous ranking (empty before the first one) until it lands. The last good
ranking is kept in the run store so a restart does not start empty.
"""

from __future__ import annotations

import ast
import base64
import json
import os
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener

MAX_AGE_SECONDS = 24 * 3600
# After a failed rebuild, wait this long before trying again.
RETRY_SECONDS = 15 * 60
HUB = "https://huggingface.co/api/models"
GITHUB = "https://api.github.com/repos/huggingface/transformers/contents"
LIMIT = 100
# A model in IMPORTANT_MODELS is one maintainers always test: worth about two
# top-of-list Hub checkpoints.
IMPORTANT_BONUS = 2.0
TOP = 25

GithubGet = Callable[[str], object]

_lock = threading.Lock()
_state: dict = {"data": None, "building": False, "failed_at": 0.0}


def important_models(source: str) -> list[str]:
    """``IMPORTANT_MODELS`` read as a literal: the file is never executed."""
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "IMPORTANT_MODELS" for t in node.targets
        ):
            return list(ast.literal_eval(node.value))
    raise ValueError("IMPORTANT_MODELS not found in important_files.py")


def _model_dir(model_type: object, dirs: set[str]) -> str | None:
    if not isinstance(model_type, str) or not model_type:
        return None
    name = model_type.lower().replace("-", "_")
    return name if name in dirs else None


def rank(
    important: list[str],
    downloads: list[dict],
    trending: list[dict],
    dirs: set[str],
) -> dict[str, dict]:
    scores: dict[str, dict] = {}

    def entry(model: str) -> dict:
        return scores.setdefault(
            model, {"score": 0.0, "important": False, "downloads": [], "trending": []}
        )

    for model in important:
        # "auto" is the Auto classes, not a model: it would only take a top slot.
        if model in dirs and model != "auto":
            entry(model)["important"] = True
            entry(model)["score"] += IMPORTANT_BONUS
    for key, repos in (("downloads", downloads), ("trending", trending)):
        for position, repo in enumerate(repos[:LIMIT], start=1):
            config = repo.get("config") if isinstance(repo, dict) else None
            model = _model_dir((config or {}).get("model_type"), dirs)
            if model:
                entry(model)["score"] += (LIMIT + 1 - position) / LIMIT
                entry(model)[key].append(position)
    ordered = sorted(scores.items(), key=lambda item: (-item[1]["score"], item[0]))
    return {
        model: {
            "rank": index,
            "score": round(data["score"], 3),
            "important": data["important"],
            # Best Hub positions, for the tooltip.
            "downloads": min(data["downloads"], default=None),
            "trending": min(data["trending"], default=None),
        }
        for index, (model, data) in enumerate(ordered, start=1)
    }


def hub_models(sort: str, proxy: str = "", timeout: float = 30.0) -> list[dict]:
    query = urlencode(
        [("sort", sort), ("direction", "-1"), ("limit", LIMIT), ("expand[]", "config")]
    )
    handlers = [ProxyHandler({"http": proxy, "https": proxy} if proxy else {})]
    request = Request(
        f"{HUB}?{query}", headers={"User-Agent": "transformersci-trace-exporter"}
    )
    with build_opener(*handlers).open(request, timeout=timeout) as response:
        data = json.loads(response.read())
    if not isinstance(data, list):
        raise ValueError(f"unexpected Hub answer for sort={sort}")
    return data


def build(github_get: GithubGet, proxy: str = "", now: float | None = None) -> dict:
    """A fresh ranking from the three sources. Raises when any source fails."""
    content = github_get(f"{GITHUB}/utils/important_files.py")
    if not isinstance(content, dict) or "content" not in content:
        raise ValueError("unexpected GitHub answer for important_files.py")
    source = base64.b64decode(content["content"]).decode()
    listing = github_get(f"{GITHUB}/tests/models")
    if not isinstance(listing, list):
        raise ValueError("unexpected GitHub answer for tests/models")
    dirs = {item["name"] for item in listing if item.get("type") == "dir"}
    models = rank(
        important_models(source),
        hub_models("downloads", proxy),
        hub_models("trendingScore", proxy),
        dirs,
    )
    return {
        "generated_at": int(time.time() if now is None else now),
        "top": TOP,
        "models": models,
    }


def _cache_path() -> Path | None:
    store = os.getenv("PYTEST_TRACE_EXPORTER_RUN_STORE", "").rstrip("/")
    return Path(store) / "model_importance.json" if store else None


def _load_cache() -> dict | None:
    path = _cache_path()
    if path is None:
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return (
        data
        if isinstance(data, dict) and isinstance(data.get("models"), dict)
        else None
    )


def _save_cache(data: dict) -> None:
    path = _cache_path()
    if path is None:
        return
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, separators=(",", ":")))
        tmp.replace(path)
    except OSError as exc:
        print(
            f"[pytest-trace-exporter] model importance not saved: {exc}",
            file=sys.stderr,
            flush=True,
        )


def _refresh(github_get: GithubGet, proxy: str) -> None:
    try:
        data = build(github_get, proxy)
    except Exception as exc:  # the previous ranking stays
        print(
            f"[pytest-trace-exporter] model importance refresh failed: {exc}",
            file=sys.stderr,
            flush=True,
        )
        with _lock:
            _state["building"] = False
            _state["failed_at"] = time.time()
        return
    _save_cache(data)
    with _lock:
        _state.update(data=data, building=False, failed_at=0.0)


def current(
    github_get: GithubGet,
    proxy: str | None = None,
    now: float | None = None,
    background: bool = True,
) -> dict:
    """The ranking to use now; starts a rebuild when it is older than a day.

    ``{"generated_at", "top", "models": {model: {rank, score, important,
    downloads, trending}}}``; ``models`` is empty until the first build lands."""
    now = time.time() if now is None else now
    proxy = os.getenv("PYTEST_TRACE_EXPORTER_LLM_PROXY", "") if proxy is None else proxy
    with _lock:
        if _state["data"] is None:
            _state["data"] = _load_cache()
        data = _state["data"]
        stale = data is None or now - data.get("generated_at", 0) > MAX_AGE_SECONDS
        start = (
            stale
            and not _state["building"]
            and now - _state["failed_at"] > RETRY_SECONDS
        )
        if start:
            _state["building"] = True
    if start:
        if background:
            threading.Thread(
                target=_refresh,
                args=(github_get, proxy),
                name="model-importance",
                daemon=True,
            ).start()
        else:
            _refresh(github_get, proxy)
            with _lock:
                data = _state["data"]
    return data or {"generated_at": 0, "top": TOP, "models": {}}


def _reset_for_tests() -> None:
    with _lock:
        _state.update(data=None, building=False, failed_at=0.0)
