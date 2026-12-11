import base64
import json

import pytest

from transformersci.otel import model_importance as mi

SOURCE = 'IMPORTANT_MODELS = [\n    "auto",\n    "bert",\n    "llama",\n]\n'
DIRS = ["auto", "bert", "llama", "xlm_roberta", "qwen3"]


def hub(*types):
    return [
        {"id": f"r{i}", "config": {"model_type": t} if t else None}
        for i, t in enumerate(types)
    ]


def github_get(url):
    if url.endswith("important_files.py"):
        return {"content": base64.b64encode(SOURCE.encode()).decode()}
    return [{"name": name, "type": "dir"} for name in DIRS] + [
        {"name": "__init__.py", "type": "file"}
    ]


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTEST_TRACE_EXPORTER_RUN_STORE", str(tmp_path))
    mi._reset_for_tests()
    yield tmp_path
    mi._reset_for_tests()


def fake_hub(monkeypatch, calls):
    def hub_models(sort, proxy="", timeout=30.0):
        calls.append((sort, proxy))
        return (
            hub("bert", None, "xlm-roberta", "bert")
            if sort == "downloads"
            else hub("qwen3", "unknown_type")
        )

    monkeypatch.setattr(mi, "hub_models", hub_models)


def test_rank_sums_repos_and_adds_the_important_bonus():
    models = mi.rank(
        ["auto", "bert", "llama"],
        hub("bert", None, "xlm-roberta", "bert"),
        hub("qwen3"),
        set(DIRS),
    )
    assert list(models) == ["bert", "llama", "qwen3", "xlm_roberta"]
    assert models["bert"]["score"] == pytest.approx(2 + 1.0 + 0.97)
    assert models["bert"] == {
        **models["bert"],
        "rank": 1,
        "important": True,
        "downloads": 1,
        "trending": None,
    }
    assert "auto" not in models


def test_important_models_is_read_not_executed():
    assert mi.important_models("import os\nos.system('x')\n" + SOURCE) == [
        "auto",
        "bert",
        "llama",
    ]


def test_current_builds_when_missing_and_persists(monkeypatch, isolated):
    calls = []
    fake_hub(monkeypatch, calls)
    data = mi.current(github_get, proxy="http://proxy:3128", now=1000, background=False)
    assert data["top"] == 25 and list(data["models"])[0] == "bert"
    assert calls == [
        ("downloads", "http://proxy:3128"),
        ("trendingScore", "http://proxy:3128"),
    ]
    assert (
        json.loads((isolated / "model_importance.json").read_text())["models"]
        == data["models"]
    )


def test_current_reuses_a_fresh_ranking_and_rebuilds_after_a_day(monkeypatch, isolated):
    calls = []
    fake_hub(monkeypatch, calls)
    (isolated / "model_importance.json").write_text(
        json.dumps({"generated_at": 1000, "top": 25, "models": {"llama": {"rank": 1}}})
    )
    assert mi.current(github_get, now=1000 + 3600, background=False)["models"] == {
        "llama": {"rank": 1}
    }
    assert calls == []
    rebuilt = mi.current(
        github_get, now=1000 + mi.MAX_AGE_SECONDS + 1, background=False
    )
    assert list(rebuilt["models"])[0] == "bert" and calls


def test_a_failed_rebuild_keeps_the_old_ranking_and_backs_off(monkeypatch, isolated):
    (isolated / "model_importance.json").write_text(
        json.dumps({"generated_at": 0, "top": 25, "models": {"llama": {"rank": 1}}})
    )

    def broken(sort, proxy="", timeout=30.0):
        raise OSError("blocked")

    monkeypatch.setattr(mi, "hub_models", broken)
    assert mi.current(github_get, now=10 * 86400, background=False)["models"] == {
        "llama": {"rank": 1}
    }
    calls = []
    fake_hub(monkeypatch, calls)
    mi.current(github_get, background=False)  # inside the retry back-off
    assert calls == []
