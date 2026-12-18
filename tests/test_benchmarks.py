from __future__ import annotations

import json
import threading
import time
from http.server import ThreadingHTTPServer
from urllib.request import urlopen

import pytest

from transformersci.benchmarks import page, refresh
from transformersci.otel import trace_exporter


def rows():
    common = {
        "success": True,
        "model_id": "org/model<script>",
        "series_key": "gen",
        "scenario": "sdpa",
        "attn_implementation": "sdpa",
        "compile_mode": None,
        "batch_size": 1,
        "sequence_length": 128,
        "num_tokens_to_generate": 32,
        "commit_id": "a" * 40,
        "gpu_name": "GPU",
        "gpu_index": 0,
        "source": "main",
        "instance_type": "host",
        "sm_clock_mhz": 1500,
    }
    daily = [
        dict(
            common,
            label="daily-generation",
            group_id=f"day-{day}",
            started_at=f"2026-11-{day:02}T03:00:00Z",
            e2e_ms_median=value,
        )
        for day, value in ((20, 100), (21, 110), (22, 120))
    ]
    ab = [
        dict(
            common,
            label="ab",
            group_id="ab",
            ab_id="paired",
            ab_side=side,
            ab_round=i,
            pr_number=123,
            gpu_index=(i + (side == "head")) % 2,
            started_at="2026-11-22T04:00:00Z",
            e2e_ms_median=100 if side == "base" else 110,
        )
        for i in range(4)
        for side in ("base", "head")
    ]
    proc = [
        {
            "label": "daily-processors",
            "source": "main",
            "name": "vision",
            "group_id": "day-22",
            "started_at": "2026-11-22T03:00:00Z",
            "success": True,
            "median_ms": 3,
            "commit_id": "b" * 40,
            "inputs": "images",
            "batch": 1,
            "component": "vision",
            "stage": "encoder",
            "model": "org/vision",
            "threads": 8,
            "gpu_name": "GPU",
            "syncs": 2,
            "sync_sources": '{"copy":2}',
            "output_sha256": "abc123",
        }
    ]
    return daily + ab, proc


def rustlib_rows():
    """Published rustlib rows (two daily groups) for a tokenize and a safetensors scenario."""
    base = {
        "label": "daily-rustlib",
        "source": "main",
        "commit_id": "d" * 40,
        "commit_subject": "main",
        "cpu_model": "Xeon",
        "success": True,
    }
    out = []
    for day in (21, 22):
        for run in (1, 2):
            out.append(
                dict(
                    base,
                    group_id=f"day-{day}",
                    started_at=f"2026-11-{day}T03:00:00Z",
                    run=run,
                    name="tok-llama-b32-s128-batch",
                    bench="tokenize",
                    tokenizer="meta-llama/Llama-2-7b-hf",
                    batch_size=32,
                    seq_len=128,
                    mode="batch",
                    tokens_per_s=5.0e6 + run,
                    tokenizers_version="0.23.3",
                )
            )
            out.append(
                dict(
                    base,
                    group_id=f"day-{day}",
                    started_at=f"2026-11-{day}T03:00:00Z",
                    run=run,
                    name="st-512mb-torch",
                    bench="safetensors",
                    size_mb=512.0,
                    loader="torch",
                    cache="warm",
                    mb_per_s=25000.0 + run,
                    safetensors_version="0.8.0",
                )
            )
    return out


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    build = pytest.importorskip("tperf.dashboard.build")
    monkeypatch.setattr(build, "pr_titles", lambda prs: {123: "A <test> PR"})
    data = {
        "dataset": refresh.DATASET,
        "revision": "c" * 40,
        "updated_at": time.time(),
        "pages": refresh.finite(build.build(*rows())),
    }
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps(data, allow_nan=False))
    monkeypatch.setenv("TCI_BENCHMARK_SNAPSHOT", str(path))
    return path, data


def test_overview_and_comparison_use_upstream_analysis(snapshot):
    status, html = page.render("/benchmarks", {})
    assert status == 200
    assert "/benchmarks/pr-123" in html and "A &lt;test&gt; PR" in html
    assert html.index(">Benchmarks</a>") < html.index(">Profile</a>")
    status, html = page.render("/benchmarks/pr-123", {})
    assert status == 200
    assert "REGRESSION" in html and "10 %" in html and "4 paired rounds" in html
    assert "org/model&lt;script&gt;" in html and "<script>" not in html


def test_daily_python_filters_and_svg(snapshot):
    status, html = page.render("/benchmarks/main", {})
    assert status == 200 and "<svg" in html and "<script" not in html
    assert "120 ms" in html and "+20.00%" in html
    assert "Latest output hashes" in html and "abc123" in html
    _, filtered = page.render(
        "/benchmarks/main", {"model": ["org/vision"], "processor_metric": ["syncs"]}
    )
    assert "2 syncs" in filtered
    assert "120 ms" not in filtered
    _, empty = page.render("/benchmarks/main", {"model": ["unknown"]})
    assert "No daily series match" in empty


def test_rustlib_section_renders(tmp_path, monkeypatch):
    build = pytest.importorskip("tperf.dashboard.build")
    monkeypatch.setattr(build, "pr_titles", lambda prs: {})
    data, processors = rows()
    pages = refresh.finite(build.build(data, processors, {}, rustlib_rows()))
    path = tmp_path / "snapshot.json"
    path.write_text(
        json.dumps(
            {
                "dataset": refresh.DATASET,
                "revision": "c" * 40,
                "updated_at": time.time(),
                "pages": pages,
            },
            allow_nan=False,
        )
    )
    monkeypatch.setenv("TCI_BENCHMARK_SNAPSHOT", str(path))
    status, html = page.render("/benchmarks/main", {})
    assert status == 200
    # the new section, its nav anchor, and each library's own metric/unit rendered
    assert "Rust libraries (tokenizers, safetensors)" in html
    assert 'id="rustlib"' in html
    assert "tok/s" in html and "MB/s" in html
    assert (
        "not available for this series" not in html
    )  # per-series metric resolves, no fallback miss


def test_missing_invalid_and_stale_snapshot(tmp_path, monkeypatch, snapshot):
    path, data = snapshot
    data["updated_at"] = 1
    path.write_text(json.dumps(data))
    assert "more than 48 hours old" in page.render("/benchmarks", {})[1]
    assert page.render("/benchmarks/pr-999", {})[0] == 404
    assert page.render("/benchmarks/../../etc/passwd", {})[0] == 404
    path.write_text("invalid")
    assert page.render("/benchmarks", {})[0] == 503
    monkeypatch.setenv("TCI_BENCHMARK_SNAPSHOT", str(tmp_path / "absent.json"))
    assert page.render("/benchmarks", {})[0] == 503


def test_http_route(snapshot):
    server = ThreadingHTTPServer(("127.0.0.1", 0), trace_exporter.MetricsHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(
            f"http://127.0.0.1:{server.server_port}/benchmarks/main?model=org%2Fvision"
        ) as response:
            assert response.status == 200
            html = response.read().decode()
            assert "org/vision" in html and "120 ms" not in html
            assert response.headers["Content-Type"].startswith("text/html")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_refresher_pins_revision_and_keeps_last_good_snapshot(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    build = pytest.importorskip("tperf.dashboard.build")
    monkeypatch.setattr(build, "pr_titles", lambda prs: {})
    data, processors = rows()
    root = tmp_path / "hub"
    for folder, items in [("data", data), ("processors", processors)]:
        target = root / folder / "2026-11"
        target.mkdir(parents=True)
        # Arrow infers columns from the first row; use a union for the fixture.
        keys = set().union(*(r.keys() for r in items))
        pq.write_table(
            pa.Table.from_pylist([{k: r.get(k) for k in keys} for r in items]),
            target / "rows.parquet",
        )

    class API:
        def repo_info(self, repo, repo_type):
            assert repo == refresh.DATASET and repo_type == "dataset"
            return type("Info", (), {"sha": "immutable-revision"})()

        def list_repo_files(self, repo, repo_type, revision):
            return ["data/2026-11/rows.parquet"]

    monkeypatch.setattr(hub, "HfApi", API)
    calls = []

    def download(repo, **kw):
        calls.append(kw)
        return str(root)

    monkeypatch.setattr(hub, "snapshot_download", download)
    path = tmp_path / "snapshot.json"
    assert refresh.refresh(path)
    assert calls[0]["revision"] == "immutable-revision"
    original = path.read_bytes()
    assert not refresh.refresh(path)
    assert len(calls) == 1
    # A new revision whose download fails must not overwrite the good snapshot.
    old = json.loads(path.read_text())
    old["revision"] = "older"
    path.write_text(json.dumps(old))
    original = path.read_bytes()
    monkeypatch.setattr(
        hub,
        "snapshot_download",
        lambda *a, **k: (_ for _ in ()).throw(OSError("offline")),
    )
    with pytest.raises(OSError):
        refresh.refresh(path)
    assert path.read_bytes() == original


def test_unbounded_intervals_are_valid_json(snapshot):
    _, data = snapshot
    payload = refresh.finite(
        {"ci": [-float("inf"), float("inf")], "value": float("nan")}
    )
    assert json.loads(json.dumps(payload, allow_nan=False)) == {
        "ci": [None, None],
        "value": None,
    }
    comparison = data["pages"]["pr-123.html"]
    comparison["abs"][0]["scenarios"][0]["metrics"][0]["ci"] = [None, None]
    assert "Unbounded (insufficient rounds)" in page.comparisons(comparison)


def test_ab_profiles_are_linked_and_lead_back_to_the_pr(
    snapshot, tmp_path, monkeypatch
):
    _, data = snapshot
    monkeypatch.setenv("TCI_BENCHMARK_SNAPSHOT", str(tmp_path / "snapshot.json"))
    comparison = data["pages"]["pr-123.html"]
    assert "Profiles" not in page.comparisons(comparison)  # an A/B run without PROFILE
    group = "20261125-090000-pr123"
    comparison["abs"][0]["profiles"] = {
        side: f"memory/{group}-{side}/report.html" for side in ("base", "head")
    }
    head = tmp_path / "memory" / f"{group}-head"
    head.mkdir(parents=True)
    (head / "time.json").write_text(
        json.dumps({"title": "t", "css": "", "body": "<div>time</div>"})
    )
    html = page.comparisons(comparison)
    assert f'href="/benchmarks/memory/{group}-base/report.html"' in html
    assert f'href="/benchmarks/memory/{group}-head/time.html"' in html
    assert f"/benchmarks/memory/{group}-base/time.html" not in html  # none rendered
    status, body, _, _ = page.memory_file(f"/benchmarks/memory/{group}-head/time.html")
    assert status == 200 and 'href="/benchmarks/pr-123"' in body.decode()
    assert "← PR #123" in body.decode()


def test_theme_defaults_to_grafana_dark_and_preserves_explicit_light(snapshot):
    _, html = page.render("/benchmarks", {})
    assert 'data-theme="dark"' in html
    assert "prefers-color-scheme" not in html
    _, html = page.render("/benchmarks", {"theme": ["light"]})
    assert 'data-theme="light"' in html
    assert "/benchmarks/main?theme=light" in html
    assert "/benchmarks/pr-123?theme=light" in html
    _, html = page.render("/benchmarks/main", {"theme": ["light"]})
    assert 'name="theme" value="light"' in html
    _, html = page.render("/benchmarks", {"theme": ["<script>"]})
    assert 'data-theme="dark"' in html


def test_folded_stacks_are_skipped_when_a_firefox_profile_is_published(
    tmp_path, monkeypatch
):
    hub = pytest.importorskip("huggingface_hub")
    firefox = pytest.importorskip("tperf.common.firefox_profile")
    pytest.importorskip("tperf.memory.kernel_timeline")
    downloads = []
    (tmp_path / "hub").mkdir()
    monkeypatch.setattr(
        hub,
        "snapshot_download",
        lambda repo, **kw: downloads.append(kw) or str(tmp_path / "hub"),
    )
    memory = {"new": "memory/2026-12/new", "old": "memory/2026-11/old"}
    files = {
        "memory/2026-12/new/python.folded",
        f"memory/2026-12/new/{firefox.FILENAME}",
        "memory/2026-11/old/python.folded",
    }
    refresh.copy_memory_reports("ds", "rev", memory, tmp_path / "out", files)
    wanted = downloads[0]["allow_patterns"]
    # the folded stacks are only fetched for a run that has no Firefox profile
    assert "memory/2026-12/new/python.folded" not in wanted
    assert f"memory/2026-12/new/{firefox.FILENAME}" in wanted
    assert "memory/2026-11/old/python.folded" in wanted


def test_memory_reports_are_copied_linked_and_served_sandboxed(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    build = pytest.importorskip("tperf.dashboard.build")
    if "reports" not in build.build.__code__.co_varnames:
        pytest.skip("pinned transformers-perf predates memory reports")
    monkeypatch.setattr(build, "pr_titles", lambda prs: {})
    monkeypatch.setattr(build, "time_reports", lambda dataset: {"day-22"})
    monkeypatch.setattr(build, "annotate_report_warnings", lambda series, dataset: None)
    data, processors = rows()
    root = tmp_path / "hub"
    for folder, items in [("data", data), ("processors", processors)]:
        target = root / folder / "2026-11"
        target.mkdir(parents=True)
        keys = set().union(*(r.keys() for r in items))
        pq.write_table(
            pa.Table.from_pylist([{k: r.get(k) for k in keys} for r in items]),
            target / "rows.parquet",
        )
    report = root / "memory/2026-11/day-22"
    report.mkdir(parents=True)
    (report / "report.html").write_text("<!doctype html><p>peak 1.9 GB</p>")
    (report / "kernel-timeline.html").write_text("older kernel-only timeline")
    (report / "host-flamegraph.html").write_text("<script>flame()</script>")
    (report / "profile.json").write_text(
        json.dumps(
            {
                "model_id": "org/model<script>",
                "marks": [],
                "device": {
                    "idle": {
                        "idle_share": 0.1,
                        "idle_ms_per_token": 0.1,
                        "busy_ms_per_token": 0.9,
                        "idle_ms": 1.0,
                    }
                },
            }
        )
    )
    (report / "gpu_snapshot.pickle.gz").write_bytes(b"\x1f\x8bgz")
    import gzip

    with gzip.open(report / "device_trace.json.gz", "wt") as trace:
        json.dump(
            {
                "traceEvents": [
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "ts": 100,
                        "dur": 4,
                        "pid": 0,
                        "tid": 7,
                        "name": "gemm",
                    }
                ]
            },
            trace,
        )
    from tperf.memory.kernel_timeline import DATA_FILENAME, write_activity

    with gzip.open(report / "device_trace.json.gz", "rt") as trace:
        activity = json.load(trace)
    activity["traceEvents"][0]["args"] = {
        "Hub caller": "org/test",
        "Hub revision": "abc",
        "Hub evidence": "custom operator",
    }
    activity["kernelProvenance"] = {
        "attributed_launches": 1,
        "launches": 1,
        "loaded": [],
    }
    write_activity(activity, report)
    (report / "device_trace_host.json.gz").write_bytes(
        (report / "device_trace.json.gz").read_bytes()
    )
    (report / "python.folded").write_text("main (/x/app.py:1) 3\n")
    python_summary = {"rate": 100, "samples": 3, "seconds": 0.03, "groups": [
        {"name": "generations", "samples": 3, "seconds": 0.03, "by_area": {"torch": 0.03},
         "self": [{"function": "app.py:1 main<b>", "area": "torch", "samples": 3, "seconds": 0.03}],
         "inclusive": []}]}  # fmt: skip
    (report / "python_summary.json").write_text(json.dumps(python_summary))
    files = [
        "data/2026-11/rows.parquet",
        "memory/2026-11/day-22/report.html",
        "memory/2026-11/day-22/kernel-timeline.html",
        f"memory/2026-11/day-22/{DATA_FILENAME}",
        "memory/2026-11/day-22/host-flamegraph.html",
        "memory/2026-11/day-22/profile.json",
        "memory/2026-11/day-22/gpu_snapshot.pickle.gz",
        "memory/2026-11/day-22/python.folded",
        "memory/2026-11/day-22/device_trace.json.gz",
        "memory/2026-11/day-22/device_trace_host.json.gz",
        "memory/2026-11/day-22/python_summary.json",
        "memory/2026-11/not-a-daily-group/report.html",
    ]

    # A GPU capture of the daily profile's scenario in another configuration (tperf.daily's GPU_CAPTURES)
    capture = "memory/2026-11/day-22-gpu-sdpa-compiled"
    device_dir = root / capture
    device_dir.mkdir()
    profile = json.loads((report / "profile.json").read_text())
    profile["config"] = {
        "attn_implementation": "kernels-community/test",
        "compile_kwargs": {},
    }
    profile["device"]["kernel_provenance"] = activity["kernelProvenance"]
    (device_dir / "profile.json").write_text(json.dumps(profile))
    (device_dir / "report.html").write_text("device profile")
    write_activity(activity, device_dir)
    files.extend(
        f"{capture}/{name}" for name in ("profile.json", "report.html", DATA_FILENAME)
    )

    class API:
        def repo_info(self, repo, repo_type):
            return type("Info", (), {"sha": "rev"})()

        def list_repo_files(self, repo, repo_type, revision):
            assert revision == "rev"
            return files

    downloads = []
    monkeypatch.setattr(hub, "HfApi", API)
    monkeypatch.setattr(
        hub, "snapshot_download", lambda repo, **kw: downloads.append(kw) or str(root)
    )
    path = tmp_path / "benchmarks" / "snapshot.json"
    stale = path.parent / "memory" / "day-1"
    stale.mkdir(parents=True)
    # The previous renderer already processed this exact dataset revision and trace.
    path.write_text(json.dumps({"dataset": refresh.DATASET, "revision": "rev"}))
    cached = path.parent / "memory/day-22/kernel-timeline.html"
    cached.parent.mkdir()
    refresh.cached_artifact(
        cached,
        [report / "device_trace.json.gz"],
        lambda out: out.write_text("previous timeline"),
    )
    assert refresh.refresh(path)
    # Only the linked report is fetched, the stale copy is gone
    assert downloads[1]["allow_patterns"] == [
        f"{directory}/{name}"
        for directory in ("memory/2026-11/day-22", capture)
        for name in refresh.MEMORY_FILES
    ]
    assert (path.parent / "memory/day-22/report.json").is_file()  # rendered here
    assert not stale.exists()
    assert (
        (path.parent / "memory/day-22/report.html").read_text().endswith("1.9 GB</p>")
    )

    monkeypatch.setenv("TCI_BENCHMARK_SNAPSHOT", str(path))
    status, overview = page.render("/benchmarks", {})
    assert (
        status == 200 and "CUDA profiles" not in overview
    )  # captures live in the time report
    status, html = page.render("/benchmarks/main", {})
    assert status == 200
    assert 'href="/benchmarks/memory/day-22/report.html"' in html
    assert ">Memory report</a>" in html and ", 2026-11-22" in html
    assert "<th>Memory</th>" in html
    # The report inside the site's page: header, styles, no script, data escaped
    status, body, kind, headers = page.memory_file(
        "/benchmarks/memory/day-22/report.html"
    )
    html = body.decode().replace("'", '"')
    assert status == 200 and kind.startswith("text/html") and headers == {}
    assert '<div class="mem">' in html and ">Benchmarks</a>" in html
    assert "org/model&lt;script&gt;" in html and "<script" not in html
    assert 'href="memory-viz.html"' in html
    try:  # transformers-perf with the time report: the python pass is its own page
        from tperf.memory.report import render_time_fragment  # noqa: F401
    except ImportError:
        render_time_fragment = None
    if render_time_fragment is not None:
        assert 'href="time.html"' in html and "app.py:1 main" not in html
        status, body, _, headers = page.memory_file(
            "/benchmarks/memory/day-22/time.html"
        )
        time_html = body.decode().replace("'", '"')
        assert status == 200 and headers == {}
        assert page.TIMELINE_RESIZE in body.decode()
        assert time_html.count("<script") == 1
        assert (
            "Sampled host time" in time_html and "app.py:1 main&lt;b&gt;" in time_html
        )
        assert 'href="python.folded"' in time_html and 'href="report.html"' in time_html
        from urllib.parse import quote

        assert 'src="kernel-timeline.html"' in time_html
        # GPU activity is the default tab, the capture a version of it with its own timeline
        assert time_html.index('href="#gpu-activity"') < time_html.index(
            'href="#host-time"'
        )
        assert "kernels-community/test · compiled" in time_html
        assert 'src="../day-22-gpu-sdpa-compiled/kernel-timeline.html"' in time_html
        status, timeline, kind, headers = page.memory_file(
            "/benchmarks/memory/day-22/kernel-timeline.html"
        )
        assert status == 200 and b"GPU 0" in timeline and b"gemm" in timeline
        assert b"Kernel usage" in timeline and b'"caller":"org/test"' in timeline
        assert headers["Content-Security-Policy"].startswith("sandbox")
        stack_url = "https://transformers-ci.huggingface.cool/benchmarks/memory/day-22/host.firefox.json.gz"
        assert "/from-url/" + quote(stack_url, safe="") + "/flame-graph/" in time_html
        status, payload, kind, cors = page.memory_file(
            "/benchmarks/memory/day-22/host.firefox.json.gz"
        )
        assert (
            status == 200
            and kind == "application/gzip"
            and payload.startswith(b"\x1f\x8b")
        )
        assert cors["Access-Control-Allow-Origin"] == "https://profiler.firefox.com"
        for name in ("device_trace.json.gz", "device_trace_host.json.gz"):
            route = f"/benchmarks/memory/day-22/{name}"
            viewer_url = quote(
                "https://transformers-ci.huggingface.cool" + route, safe=""
            )
            assert "/from-url/" + viewer_url + "/marker-table/" in time_html
            status, payload, kind, cors = page.memory_file(route)
            assert status == 200 and kind == "application/gzip"
            assert payload == (report / name).read_bytes()
            assert cors["Access-Control-Allow-Origin"] == "https://profiler.firefox.com"
        status, daily_html = page.render("/benchmarks/main", {})
        assert 'href="/benchmarks/memory/day-22/time.html"' in daily_html
        assert ">Time report</a>" in daily_html
    else:
        assert page.memory_file("/benchmarks/memory/day-22/time.html")[0] == 404
    status, body, _, headers = page.memory_file(
        "/benchmarks/memory/day-22/memory-viz.html"
    )
    assert status == 200 and page.MEMORY_VIZ_JS in body.decode()
    assert headers["Content-Security-Policy"].startswith("sandbox allow-scripts")
    status, body, kind, headers = page.memory_file(
        "/benchmarks/memory/day-22/gpu_snapshot.pickle"
    )
    assert body == b"\x1f\x8bgz" and headers["Content-Encoding"] == "gzip"
    assert headers["Access-Control-Allow-Origin"] == "*"
    status, body, kind, headers = page.memory_file(
        "/benchmarks/memory/day-22/python.folded"
    )
    assert status == 200 and body == b"main (/x/app.py:1) 3\n"
    assert (
        kind.startswith("text/plain") and headers["X-Content-Type-Options"] == "nosniff"
    )
    assert page.memory_file("/benchmarks/memory/day-22/profile.json")[0] == 404
    assert (
        page.memory_file("/benchmarks/memory/day-22/../../snapshot.json.html")[0] == 404
    )
    assert page.memory_file("/benchmarks/memory/../snapshot/report.html")[0] == 404
    assert page.memory_file("/benchmarks/memory/day-21/report.html")[0] == 404

    server = ThreadingHTTPServer(("127.0.0.1", 0), trace_exporter.MetricsHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}/benchmarks/memory/day-22"
        with urlopen(f"{base}/host-flamegraph.html") as response:
            assert response.read() == b"<script>flame()</script>"
            assert response.headers["Content-Security-Policy"].startswith(
                "sandbox allow-scripts"
            )
            assert response.headers["Content-Type"].startswith("text/html")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


SERVE_PROFILE = {
    "model_id": "Qwen/Qwen3-1.7B",
    "commit_id": "bf24d72bac06bfc853f12117e27c45e99627cec6",
    "kind": "serve",
    "serve": {"scenario": "chat", "conversations": 3, "turns": 8},
    "error": None,
    "marks": [],
}
EMPTY_GPU_SUMMARY = {
    "events": 0,
    "truncated": False,
    "time_axis": False,
    "x": [],
    "allocated": [],
    "reserved": [],
    "by_category": {
        "weights & buffers": [],
        "KV cache": [],
        "compile & CUDA graphs": [],
        "activations & temporaries": [],
        "before recording": [],
    },
    "peak_bytes": 0,
    "peak_x": None,
    "peak_by_category": {},
    "peak_sites": [],
    "phases": [],
    "baseline_bytes": 0,
}
PYTHON_SUMMARY = {
    "rate": 100,
    "samples": 0,
    "seconds": 0.0,
    "groups": [],
    "wall_s": 1.0,
    "native": False,
    "serve": True,
}


@pytest.mark.parametrize("recorded", [False, True])
def test_serve_memory_report_follows_its_recordings(tmp_path, recorded):
    """A serve run is a memory report only when it recorded the GPU or the host
    (transformers-perf 07b0eb1); before, every serve page said it had no memory
    pass, even next to a published host flamegraph."""
    report = pytest.importorskip("tperf.memory.report")
    if not hasattr(report, "has_memory"):
        pytest.skip("transformers-perf before 07b0eb1")
    (tmp_path / "profile.json").write_text(json.dumps(SERVE_PROFILE))
    (tmp_path / "python_summary.json").write_text(json.dumps(PYTHON_SUMMARY))
    if recorded:
        (tmp_path / "gpu_summary.json").write_text(json.dumps(EMPTY_GPU_SUMMARY))
        (tmp_path / "gpu_snapshot.pickle.gz").write_bytes(b"")
    refresh.render_memory_report(tmp_path)
    body = json.loads((tmp_path / "report.json").read_text())["body"]
    time_body = json.loads((tmp_path / "time.json").read_text())["body"]
    assert ("no memory pass" in body) is not recorded
    assert ("memory-viz.html" in body) is recorded
    assert ("report.html" in time_body) is recorded
