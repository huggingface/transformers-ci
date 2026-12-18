"""Refresh the benchmark snapshot outside the stdlib-only HTTP server.

Run with the ``benchmarks`` extra installed. A failed refresh leaves the last
complete snapshot intact. The request path never downloads or parses Parquet.

Daily memory reports (``memory/<month>/<group>/`` in the dataset, one per suite
and day) are copied next to the snapshot, in ``memory/<group>/``, for the days
the pinned analysis links (its MEMORY_DAYS); older ones are deleted, so the
directory stays bounded.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import shutil
import time
from pathlib import Path

LOGGER = logging.getLogger(__name__)

DATASET = "hf-internal-testing/transformers-perf"
# Bump with changes to the pinned timeline renderer so existing captures are rebuilt once.
TIMELINE_VERSION = 3
# Copied as published; report.json is rendered here from the summaries (the site's page around it)
MEMORY_FILES = (
    "report.html",
    "host-flamegraph.html",
    "kernel-timeline.html",
    "kernel-activity.json.gz",
    "device_trace.json.gz",
    "device_trace_host.json.gz",
    "host.firefox.json.gz",
    "profile.json",
    "gpu_summary.json",
    "host_summary.json",
    "gpu_snapshot.pickle.gz",
    "python_summary.json",
    "python.folded",
)
MEMORY_REPORT = re.compile(
    r"(memory/[0-9]{4}-[0-9]{2}/([A-Za-z0-9][A-Za-z0-9._-]*))/report\.html"
)


def finite(value):
    """JSON has no infinity; an unbounded confidence interval is null at that end."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(item) for item in value]
    return value


def refresh(path: Path, dataset: str = DATASET) -> bool:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, snapshot_download
    from tperf.dashboard.build import build

    # One immutable revision for both folders, including cache hits on restart.
    revision = HfApi().repo_info(dataset, repo_type="dataset").sha
    try:
        previous = json.loads(path.read_text())
    except (OSError, ValueError):
        previous = {}
    if (
        previous.get("revision") == revision
        and previous.get("dataset") == dataset
        and previous.get("timeline_version") == TIMELINE_VERSION
    ):
        return False
    root = Path(
        snapshot_download(
            dataset,
            repo_type="dataset",
            revision=revision,
            allow_patterns=[
                "data/*/*.parquet",
                "processors/*/*.parquet",
                "rustlib/*/*.parquet",
            ],
        )
    )

    def rows(folder):
        return [
            row
            for file in sorted((root / folder).glob("*/*.parquet"))
            for row in pq.read_table(file).to_pylist()
        ]

    files = HfApi().list_repo_files(dataset, repo_type="dataset", revision=revision)
    reports = {m.group(2): m.group(1) for m in map(MEMORY_REPORT.fullmatch, files) if m}
    pages = build(rows("data"), rows("processors"), reports, rows("rustlib"))
    memory = pages.pop("_memory", {})
    # A daily profile's extra GPU captures (<group>-gpu-<attn>-<mode>, tperf.daily's GPU_CAPTURES): versions of its
    # time report's GPU activity
    memory.update(
        (capture, reports[capture])
        for group in list(memory)
        for capture in gpu_captures(group, reports)
    )
    payload = finite(
        {
            "dataset": dataset,
            "revision": revision,
            "timeline_version": TIMELINE_VERSION,
            "updated_at": time.time(),
            "pages": pages,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    copy_memory_reports(dataset, revision, memory, path.parent / "memory", set(files))
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, allow_nan=False, separators=(",", ":")))
    temp.replace(path)
    return True


def gpu_captures(group, reports):
    """The GPU captures published next to a daily profile, in name order."""
    return sorted(g for g in reports if g.startswith(f"{group}-gpu-"))


def copy_memory_reports(dataset, revision, memory, dest, files):
    """The linked reports into dest/<group>/ (before the snapshot that links them
    is written), then every other group out."""
    from huggingface_hub import snapshot_download

    from tperf.common.firefox_profile import FILENAME
    from tperf.memory.kernel_timeline import DATA_FILENAME, write_timeline

    if memory:
        # python.folded is only read to build a Firefox profile for runs that
        # publish none; next to host.firefox.json.gz it is dead weight (600 MB a
        # day for gemma3-1b-sliding since 2026-12-10, which evicted the pod).
        wanted = [
            f"{d}/{name}"
            for d in memory.values()
            for name in MEMORY_FILES
            if not (name == "python.folded" and f"{d}/{FILENAME}" in files)
        ]
        root = Path(
            snapshot_download(
                dataset,
                repo_type="dataset",
                revision=revision,
                allow_patterns=wanted,
            )
        )
        rendered = {}
        for group, directory in memory.items():
            target = dest / group
            target.mkdir(parents=True, exist_ok=True)
            trace_name = (
                DATA_FILENAME
                if f"{directory}/{DATA_FILENAME}" in files
                else "device_trace.json.gz"
            )
            has_trace = f"{directory}/{trace_name}" in files
            for name in MEMORY_FILES:
                if name == "kernel-timeline.html" and has_trace:
                    continue
                source = root / directory / name
                if source.is_file():
                    destination = target / name
                    if destination.is_file() and source.samefile(destination):
                        continue
                    temp = target / (name + ".tmp")
                    temp.unlink(missing_ok=True)
                    # The Hub cache and reports share a volume in production. Link
                    # the immutable blob itself, not the snapshot's relative symlink.
                    try:
                        os.link(source.resolve(), temp)
                    except OSError:
                        shutil.copyfile(source, temp)
                    temp.replace(destination)
            profile_links = {
                key: capture_url(target, name)
                for key, name in (
                    ("firefox_profile", FILENAME),
                    ("device_trace", "device_trace.json.gz"),
                    ("device_trace_host", "device_trace_host.json.gz"),
                )
                if f"{directory}/{name}" in files
            }
            if (
                "firefox_profile" not in profile_links
                and f"{directory}/python.folded" in files
            ):
                local = legacy_firefox_profile(root / directory, target)
                if local:
                    profile_links["firefox_profile"] = local
            if has_trace:
                trace = root / directory / trace_name
                cached_artifact(
                    target / "kernel-timeline.html",
                    [trace],
                    lambda out: write_timeline(trace, out),
                    version=TIMELINE_VERSION,
                )
                profile_links["kernel_timeline"] = "kernel-timeline.html"
            elif f"{directory}/kernel-timeline.html" in files:
                profile_links["kernel_timeline"] = "kernel-timeline.html"
            rendered[group] = profile_links
        # After every copy: a profile's time report shows its GPU captures (their own timelines, one directory over)
        for group, profile_links in rendered.items():
            versions = []
            for capture in gpu_captures(group, memory):
                profile_file = dest / capture / "profile.json"
                if profile_file.is_file():
                    links = {
                        key: value if "://" in value else f"../{capture}/{value}"
                        for key, value in rendered.get(capture, {}).items()
                    }
                    versions.append((json.loads(profile_file.read_text()), links))
            render_memory_report(dest / group, profile_links, versions)
    if dest.is_dir():
        for old in dest.iterdir():
            if old.name not in memory:
                shutil.rmtree(old, ignore_errors=True)


def cached_artifact(output, inputs, write, version=None):
    # Hub snapshots link to immutable blobs. Include size/mtime for ordinary local snapshots.
    sources = [
        (str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in inputs
    ]
    signature = json.dumps(sources if version is None else [version, sources])
    stamp = output.with_suffix(output.suffix + ".inputs")
    if output.is_file() and stamp.is_file() and stamp.read_text() == signature:
        return
    temporary = output.with_suffix(output.suffix + ".tmp")
    write(temporary)
    temporary.replace(output)
    stamp.write_text(signature)


def legacy_firefox_profile(source, target):
    """Older Hub runs only have the folded stacks. Cache their compact export by its two input files."""
    from tperf.common.firefox_profile import FILENAME, write_profile

    folded = source / "python.folded"
    summary = source / "python_summary.json"
    if not folded.is_file() or not summary.is_file():
        return None
    rate = json.loads(summary.read_text()).get("rate")
    if not rate:
        return None
    cached_artifact(
        target / FILENAME,
        [folded, summary],
        lambda out: write_profile(folded, out, rate),
    )
    return capture_url(target, FILENAME)


def capture_url(target, name):
    base = os.environ.get(
        "TCI_BENCHMARK_PUBLIC_URL", "https://transformers-ci.huggingface.cool"
    ).rstrip("/")
    return f"{base}/benchmarks/memory/{target.name}/{name}"


def render_memory_report(target, profile_links=None, gpu_versions=None):
    """report.json ({title, css, body}) for the exporter to put inside the site's
    page, rendered by the pinned transformers-perf from the published summaries:
    no script, every value escaped; and time.json, the time report, the same way,
    when there is a python pass. Reports published before the summaries were
    keep their standalone report.html only."""
    try:
        from tperf.memory.report import load_summaries, render_fragment
    except ImportError:
        return
    if not (target / "profile.json").is_file():
        return
    profile, gpu, host = load_summaries(target)
    try:  # the python pass (py-spy): transformers-perf after 1190a10 (pinned at acef2ad)
        from tperf.memory.report import load_python_summary
    except ImportError:
        load_python_summary = None
    python = load_python_summary(target) if load_python_summary else None
    links = {}
    if (target / "host-flamegraph.html").is_file():
        links["flamegraph"] = "host-flamegraph.html"
    if (target / "gpu_snapshot.pickle.gz").is_file():
        links["memory_viz"] = "memory-viz.html"
    if (target / "python.folded").is_file():
        links["python_stacks"] = "python.folded"
    try:  # the time report, its own page: transformers-perf after the split
        from tperf.memory.report import render_time_fragment
    except ImportError:
        render_time_fragment = None
    time_json = target / "time.json"
    if (
        python is not None or profile.get("device")
    ) and render_time_fragment is not None:
        # a whole-program run (serve, processors) has a memory page only when it
        # recorded the GPU or the host (transformers-perf 07b0eb1); the same rule
        # as tperf's own time_report_page
        whole = profile.get("kind") in ("serve", "processors")
        recorded = gpu is not None or host is not None
        time_links = {"memory": "report.html"} if recorded or not whole else {}
        if "python_stacks" in links:
            time_links["python_stacks"] = links["python_stacks"]
        time_links.update(profile_links or {})
        temp = target / "time.json.tmp"
        fragment = (
            render_time_fragment(profile, python, time_links, gpu_versions)
            if gpu_versions
            else render_time_fragment(profile, python, time_links)
        )
        temp.write_text(json.dumps(fragment))
        temp.replace(time_json)
        links["time"] = "time.html"
    elif time_json.exists():
        time_json.unlink()
    fragment = (
        render_fragment(profile, gpu, host, links, python)
        if python is not None
        else render_fragment(profile, gpu, host, links)
    )
    temp = target / "report.json.tmp"
    temp.write_text(json.dumps(fragment))
    temp.replace(target / "report.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument(
        "--path",
        type=Path,
        default=os.environ.get("TCI_BENCHMARK_SNAPSHOT", "/benchmarks/snapshot.json"),
    )
    parser.add_argument(
        "--dataset", default=os.environ.get("TCI_BENCHMARK_DATASET", DATASET)
    )
    parser.add_argument("--interval", type=int, default=900)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    while True:
        try:
            if refresh(args.path, args.dataset):
                LOGGER.info("Refreshed benchmarks from %s", args.dataset)
        except Exception:
            LOGGER.exception("Benchmark refresh failed; retaining last snapshot")
            if args.once:
                raise
        if args.once:
            return
        time.sleep(max(60, args.interval))


if __name__ == "__main__":
    main()
