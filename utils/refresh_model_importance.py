#!/usr/bin/env python3
"""Refresh the model importance ranking Fix failures sorts by.

Reads three sources and writes ``src/transformersci/otel/model_importance.json``:

- ``IMPORTANT_MODELS`` from transformers' ``utils/important_files.py``;
- the Hub's 100 most downloaded models;
- the Hub's 100 trending models.

A Hub repo counts for the transformers model whose ``config.model_type`` it
declares (GGUF and other non-transformers repos have none and are skipped).
Each list gives a model ``(101 - rank) / 100`` per repo, summed over its repos,
so a model with many popular checkpoints (bert) outranks one with a single
one; ``IMPORTANT_MODELS`` adds a flat bonus. Only models with a
``tests/models/<name>`` directory are ranked.

The exporter pod cannot reach huggingface.co, so this runs on a laptop and the
JSON is committed: the trending half goes stale, refresh it every few weeks.

    python utils/refresh_model_importance.py [--transformers ~/Dev/transformers]
"""

from __future__ import annotations

import argparse
import ast
import json
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

OUT = (
    Path(__file__).resolve().parents[1]
    / "src/transformersci/otel/model_importance.json"
)
HUB = "https://huggingface.co/api/models"
RAW = "https://raw.githubusercontent.com/huggingface/transformers/main"
CONTENTS = "https://api.github.com/repos/huggingface/transformers/contents/tests/models"
LIMIT = 100
# A model in IMPORTANT_MODELS is one maintainers always test: worth about two
# top-of-list Hub checkpoints.
IMPORTANT_BONUS = 2.0
TOP = 25
UA = {"User-Agent": "transformers-ci-model-importance"}


def get(url: str) -> bytes:
    with urlopen(Request(url, headers=UA), timeout=60) as response:
        return response.read()


def important_models(source: str) -> list[str]:
    """``IMPORTANT_MODELS`` read as a literal: the file is never executed."""
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "IMPORTANT_MODELS" for t in node.targets
        ):
            return list(ast.literal_eval(node.value))
    raise SystemExit("IMPORTANT_MODELS not found in important_files.py")


def hub_models(sort: str) -> list[dict]:
    query = urlencode(
        [("sort", sort), ("direction", "-1"), ("limit", LIMIT), ("expand[]", "config")]
    )
    return json.loads(get(f"{HUB}?{query}"))


def model_dir(model_type: str | None, dirs: set[str]) -> str | None:
    if not model_type:
        return None
    name = model_type.lower().replace("-", "_")
    return name if name in dirs else None


def rank(
    important: list[str], downloads: list[dict], trending: list[dict], dirs: set[str]
) -> dict:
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
        for position, repo in enumerate(repos, start=1):
            model = model_dir((repo.get("config") or {}).get("model_type"), dirs)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--transformers",
        type=Path,
        help="a local transformers checkout (default: GitHub main)",
    )
    args = parser.parse_args()
    if args.transformers:
        source = (args.transformers / "utils/important_files.py").read_text()
        dirs = {
            p.name for p in (args.transformers / "tests/models").iterdir() if p.is_dir()
        }
    else:
        source = get(f"{RAW}/utils/important_files.py").decode()
        dirs = {
            item["name"] for item in json.loads(get(CONTENTS)) if item["type"] == "dir"
        }
    models = rank(
        important_models(source),
        hub_models("downloads"),
        hub_models("trendingScore"),
        dirs,
    )
    OUT.write_text(
        json.dumps(
            {"generated_at": int(time.time()), "top": TOP, "models": models},
            indent=1,
        )
        + "\n"
    )
    print(
        f"wrote {OUT.relative_to(Path.cwd()) if OUT.is_relative_to(Path.cwd()) else OUT}: {len(models)} models"
    )
    for model, data in list(models.items())[:TOP]:
        print(
            f"{data['rank']:>3} {model:<20} {data['score']:>6}  important={data['important']} dl={data['downloads']} tr={data['trending']}"
        )


if __name__ == "__main__":
    main()
