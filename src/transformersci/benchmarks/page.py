"""Server-rendered benchmark pages: HTML forms, SVG charts, no JavaScript.

Snapshot data is built by the pinned tperf dashboard analysis, shared with the
original Space. Only presentation lives here; statistical calculations stay in
transformers-perf.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from html import escape
from pathlib import Path
from urllib.parse import urlencode

from transformersci.otel import dashboard_ui

CSS = (
    dashboard_ui.CSS
    + """
.tabs,.section-menu{display:flex;flex-wrap:wrap;gap:4px;margin:0 0 8px;border-bottom:1px solid var(--line)}
.section-menu{position:sticky;top:0;background:var(--bg);z-index:10}
.tabs a,.section-menu a{color:var(--muted);padding:6px 12px;text-decoration:none;border-bottom:2px solid transparent;font-size:13px}
.tabs a:hover,.section-menu a:hover{color:var(--fg);background:var(--hover)}.tabs a[aria-current=page]{color:var(--fg);border-bottom-color:var(--accent)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(360px,100%),1fr));gap:8px}
.card,.notice,.benchmark-group{background:var(--panel);border:1px solid var(--line);border-radius:3px;padding:10px 12px;min-width:0}
.benchmark-group{margin:12px 0;scroll-margin-top:48px}.benchmark-group>.panel-heading{display:flex;align-items:center;flex-wrap:wrap;gap:8px;justify-content:space-between;margin:0 0 8px}.panel-heading form{margin:0}
.benchmark-group .card{background:var(--bg);padding:8px 10px}.headline{font-size:18px;font-weight:500}.meta{font-size:11px;line-height:16px;color:var(--muted);overflow-wrap:anywhere}.filters{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:8px 0}.filters label{display:flex;align-items:center;gap:6px;font-size:12px}.filters select,.filters button{font-size:12px}.filters select{max-width:360px}label{display:grid;gap:4px}
.plot{width:100%;height:auto}.plot text{fill:var(--muted);font:11px Inter,system-ui}.plot .gridline{stroke:var(--line)}.plot .line{fill:none;stroke:var(--accent);stroke-width:2}.plot .band{fill:var(--accent);opacity:.15}.plot circle{fill:var(--accent)}.tabs .queue-busy{display:inline-block;width:8px;height:8px;margin-right:6px;border-radius:50%;background:var(--accent);vertical-align:1px;animation:queue-ring 1.4s ease-out infinite}@keyframes queue-ring{0%{box-shadow:0 0 0 0 color-mix(in srgb,var(--accent) 70%,transparent)}100%{box-shadow:0 0 0 7px transparent}}@media (prefers-reduced-motion:reduce){.tabs .queue-busy{animation:none}}.tabs .tci-lock{width:11px;height:11px;margin-left:5px;opacity:.75}.bisect-dialog{background:var(--panel);color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:16px 18px;min-width:min(420px,90vw)}.bisect-dialog::backdrop{background:rgba(0,0,0,.45)}.bisect-dialog h3{margin:0 0 6px}.bisect-dialog select{margin-top:4px}.bisect-dialog menu{display:flex;justify-content:flex-end;gap:8px;padding:0;margin:12px 0 0}.bisect-dialog .primary{background:var(--accent);color:#fff;border-color:var(--accent)}.bisect-live{display:inline-flex;align-items:center;gap:6px;font-size:12px;padding:2px 8px;border:1px solid var(--accent);border-radius:99px;text-decoration:none}.bisect-live .dot{width:7px;height:7px;border-radius:50%;background:var(--accent);animation:bisect-blink 1.2s ease-in-out infinite}@keyframes bisect-blink{50%{opacity:.25}}@media (prefers-reduced-motion:reduce){.bisect-live .dot{animation:none}}.plot .step{fill:var(--bad);opacity:.12}.plot .step-line{stroke:var(--bad);stroke-width:3}
summary{cursor:pointer;color:var(--accent);margin:4px 0;font-size:12px}.good{color:var(--good)}.bad{color:var(--bad)}.chip{display:inline-block;font-size:11px;border:1px solid var(--line);border-radius:3px;padding:0 5px;margin:2px}.metric-value{display:flex;align-items:baseline;gap:8px;margin:4px 0 0}.delta{font-size:11px;margin:0}code{overflow-wrap:anywhere}footer{margin-top:20px;color:var(--muted);font-size:11px}.overview-card{margin:10px 0;padding:12px}.comparison-list{margin-top:12px}.comparison-list>h2{margin-bottom:4px}.comparison-list>.scroll{background:var(--panel);border:1px solid var(--line);border-radius:3px;margin-top:8px}td{white-space:nowrap}td.wrap{white-space:normal;min-width:150px}.card>h2{margin-bottom:6px}.card>h2~h3{margin-top:12px}
"""
)


def esc(value):
    return escape(str(value if value is not None else ""), quote=True)


def link(url, label, current=False):
    return (
        f'<a href="{esc(url)}"'
        + (' aria-current="page"' if current else "")
        + f">{esc(label)}</a>"
    )


def tabs(current, theme="dark"):
    """The benchmarks section menu; Bench queue (members only, hence the lock) when bisect jobs are on."""
    from transformersci.otel.dashboard_ui import LOCK

    out = (
        '<nav class="tabs" aria-label="Benchmarks">'
        + link(url(theme=theme), "Overview", current == "index")
        + link(url("main", theme=theme), "Daily main", current == "main")
    )
    if bisect_enabled():
        queue = "/benchmarks/queue" + ("?theme=light" if theme == "light" else "")
        from transformersci.benchmarks import bisect as bisect_jobs

        mark = ' aria-current="page"' if current == "queue" else ""
        busy = any(j["state"] == "running" for j in bisect_jobs.active().values())
        dot = (
            '<span class="queue-busy" title="A bench is running"></span>'
            if busy
            else ""
        )
        out += f'<a href="{esc(queue)}"{mark}>{dot}Bench queue{LOCK}</a>'
    return out + "</nav>"


def url(page="index", *, theme="dark", **params):
    if theme == "light":
        params["theme"] = "light"
    path = "/benchmarks" + ("/" + page if page != "index" else "")
    return path + (
        "?" + urlencode({k: v for k, v in params.items() if v})
        if any(params.values())
        else ""
    )


def fmt(value, unit=""):
    if not isinstance(value, (float, int)) or not math.isfinite(value):
        return "—"
    digits = 1 if abs(value) >= 100 else 2 if abs(value) >= 10 else 3
    number = f"{value:,.{digits}f}".rstrip("0").rstrip(".")
    return number + (f" {unit}" if unit else "")


def commit(sha):
    if not re.fullmatch(r"[a-fA-F0-9]{7,40}", str(sha or "")):
        return esc(sha)
    return link("https://github.com/huggingface/transformers/commit/" + sha, sha[:10])


def table(headings, rows):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join(f"<th>{esc(h)}</th>" for h in headings)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>"
            + "".join(
                f'<td class="{"wrap" if headings[i] in ("Title", "Models", "Subject", "Verdicts") else ""}">{c}</td>'
                for i, c in enumerate(row)
            )
            + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


TIMELINE_RESIZE = """<script>
window.addEventListener('message', (event) => {
  const frame = document.querySelector('iframe.kernel-timeline');
  if (!frame || event.source !== frame.contentWindow || event.data?.type !== 'tperf:timeline-height') return;
  const height = event.data.height;
  if (Number.isSafeInteger(height) && height > 0 && height <= 100000) {
    frame.style.height = (height + frame.offsetHeight - frame.clientHeight) + 'px';
  }
});
</script>"""


def document(title, body, theme="dark", *, timeline=False):
    nav = dashboard_ui.header("Benchmarks", theme)
    return f'<!doctype html><html lang="en" data-theme="{theme}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{esc(title)} · Transformers CI</title><style>{CSS}</style>{TIMELINE_RESIZE if timeline else ""}</head><body>{nav}<main>{body}</main></body></html>'


def chart(points, metric, unit, step=None):
    """The series' daily medians; `step` = (before, after) commits of the step the Bisect button targets, shaded."""
    values = [(p, p["values"][metric]) for p in points if metric in p["values"]]
    if not values:
        return '<p class="muted">No measurements for this metric.</p>'
    # Use timestamps, so gaps in the daily runs remain visible.
    times = [
        datetime.fromisoformat(p["date"].replace("Z", "+00:00")).timestamp()
        for p, _ in values
    ]
    low = min(v[1] for _, v in values)
    high = max(v[2] for _, v in values)
    pad = max((high - low) * 0.12, abs(high) * 0.03, 0.001)
    low, high = max(0, low - pad), high + pad

    def x(i):
        return (
            54 + (times[i] - times[0]) / (times[-1] - times[0]) * 400
            if times[-1] != times[0]
            else 254
        )

    def y(v):
        return 150 - (v - low) / (high - low) * 125

    line = " ".join(f"{x(i):.2f},{y(v[0]):.2f}" for i, (_, v) in enumerate(values))
    band = (
        " ".join(f"{x(i):.2f},{y(v[2]):.2f}" for i, (_, v) in enumerate(values))
        + " "
        + " ".join(
            f"{x(i):.2f},{y(values[i][1][1]):.2f}" for i in reversed(range(len(values)))
        )
    )
    shade = segment = ""
    commits = [p["commit"] for p, _ in values]
    if step and step[0] in commits and step[1] in commits:
        a, b = commits.index(step[0]), commits.index(step[1])
        x0, x1 = x(a), x(b)
        shade = (
            f'<rect class="step" x="{x0:.2f}" y="20" width="{max(x1 - x0, 2):.2f}" height="135">'
            f"<title>Step the Bisect button targets: {esc(values[a][0]['date'][:10])} → "
            f"{esc(values[b][0]['date'][:10])}</title></rect>"
        )
        segment = (
            f'<line class="step-line" x1="{x0:.2f}" y1="{y(values[a][1][0]):.2f}" '
            f'x2="{x1:.2f}" y2="{y(values[b][1][0]):.2f}"/>'
        )
    marks = ""
    for i, (point, val) in enumerate(values):
        title = f"{point['date']}: {fmt(val[0], unit)} (min {fmt(val[1])}, max {fmt(val[2])}); {point['commit']}"
        marks += f'<circle tabindex="0" cx="{x(i):.2f}" cy="{y(val[0]):.2f}" r="4"><title>{esc(title)}</title></circle>'
    axes = "".join(
        f'<line class="gridline" x1="54" x2="454" y1="{y(v):.2f}" y2="{y(v):.2f}"/><text x="49" y="{y(v) + 4:.2f}" text-anchor="end">{esc(fmt(v))}</text>'
        for v in (low, (low + high) / 2, high)
    )
    return f'<svg class="plot" viewBox="0 0 480 180" role="img" aria-label="{esc(metric)} history in {esc(unit)}"><title>Daily medians and min–max band; exact values in the data table below</title>{axes}{shade}<polygon class="band" points="{band}"/><polyline class="line" points="{line}"/>{segment}{marks}<text x="54" y="174">{esc(values[0][0]["date"][:10])}</text><text x="454" y="174" text-anchor="end">{esc(values[-1][0]["date"][:10])}</text></svg>'


def select(name, label, choices, selected):
    options = "".join(
        f'<option value="{esc(key)}"'
        + (" selected" if key == selected else "")
        + f">{esc(text)}</option>"
        for key, text in choices
    )
    # Changing the value reloads the page (no Apply button); a <noscript> button covers browsers without scripts.
    return f'<label>{esc(label)}<select name="{esc(name)}" onchange="this.form.submit()">{options}</select></label>'


MEMORY_PATH = re.compile(
    r"/benchmarks/memory/([A-Za-z0-9][A-Za-z0-9._-]*)/"
    r"(report\.html|time\.html|host-flamegraph\.html|kernel-timeline\.html|memory-viz\.html|gpu_snapshot\.pickle|python\.folded|host\.firefox\.json\.gz|device_trace(?:_host)?\.json\.gz)"
)
# Pages that run scripts (memray's flamegraph, PyTorch's memory viewer) get an
# opaque origin: their scripts cannot reach the dashboard's cookies or storage
SANDBOX = {
    "Content-Security-Policy": "sandbox allow-scripts allow-popups allow-popups-to-escape-sandbox",
    "X-Content-Type-Options": "nosniff",
}
# PyTorch's memory viewer, pinned to the bench host's torch release (the
# snapshot format follows torch); it builds its own page in <body>
MEMORY_VIZ_JS = (
    "https://cdn.jsdelivr.net/gh/pytorch/pytorch@v2.15.0/torch/utils/viz/MemoryViz.js"
)
MEMORY_VIZ_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>GPU allocations · {title}</title></head><body><script type="module">
import {{add_remote_files}} from "{js}";
add_remote_files([{{name: {name}, url: "gpu_snapshot.pickle"}}]);
</script></body></html>"""


def memory_file(path, theme="dark"):
    """A daily memory report copied by the refresher: (status, body, content
    type, headers). The report is the site's page around the fragment rendered
    by the refresher; the flamegraph and the memory viewer run sandboxed."""
    match = MEMORY_PATH.fullmatch(path)
    text = "text/html; charset=utf-8"
    if not match or ".." in match.group(1):
        return 404, b"Not found", "text/plain; charset=utf-8", {}
    group, name = match.groups()
    root = (
        Path(
            os.environ.get("TCI_BENCHMARK_SNAPSHOT", "/benchmarks/snapshot.json")
        ).parent
        / "memory"
        / group
    )
    missing = (
        404,
        b"Memory report not found (reports are kept for 14 days)",
        "text/plain; charset=utf-8",
        {},
    )
    try:
        fragment_file = {"report.html": "report.json", "time.html": "time.json"}.get(
            name
        )
        if fragment_file and (root / fragment_file).is_file():
            fragment = json.loads((root / fragment_file).read_text())
            # an A/B side's profile (<ab id>-base / -head) goes back to its PR's page
            pr = re.search(r"-pr(\d+)-(?:base|head)$", group)
            back = (
                link(url(f"pr-{pr.group(1)}", theme=theme), f"← PR #{pr.group(1)}")
                if pr
                else link(url("main", theme=theme), "← Daily main")
            )
            body = (
                f"<style>{fragment['css']}</style>"
                + f'<p class="meta">{back}</p>'
                + fragment["body"]
            )
            return (
                200,
                document(
                    fragment["title"], body, theme, timeline=name == "time.html"
                ).encode(),
                text,
                {},
            )
        if name == "time.html":
            return missing
        if name == "memory-viz.html":
            if not (root / "gpu_snapshot.pickle.gz").is_file():
                return missing
            page = MEMORY_VIZ_PAGE.format(
                title=esc(group), js=MEMORY_VIZ_JS, name=json.dumps(group)
            )
            return 200, page.encode(), text, SANDBOX
        if name == "gpu_snapshot.pickle":
            # Stored gzipped; every browser decodes it. Fetched by the sandboxed
            # viewer, whose origin is opaque: hence the CORS header
            return (
                200,
                (root / "gpu_snapshot.pickle.gz").read_bytes(),
                "application/octet-stream",
                {"Content-Encoding": "gzip", "Access-Control-Allow-Origin": "*"},
            )
        if name in {
            "host.firefox.json.gz",
            "device_trace.json.gz",
            "device_trace_host.json.gz",
        }:
            return (
                200,
                (root / name).read_bytes(),
                "application/gzip",
                {
                    "Access-Control-Allow-Origin": "https://profiler.firefox.com",
                    "X-Content-Type-Options": "nosniff",
                },
            )
        if name == "python.folded":
            # py-spy's folded stacks, for speedscope.app or flamegraph.pl: plain text
            return (
                200,
                (root / name).read_bytes(),
                "text/plain; charset=utf-8",
                {**SANDBOX, "Content-Disposition": 'inline; filename="python.folded"'},
            )
        return 200, (root / name).read_bytes(), text, SANDBOX
    except (OSError, ValueError, KeyError):
        return missing


def time_report(memory_url):
    """The time report next to a memory report (/benchmarks/memory/<group>/report.html),
    or None when the refresher rendered none for it."""
    match = MEMORY_PATH.fullmatch(memory_url)
    if not match:
        return None
    root = Path(
        os.environ.get("TCI_BENCHMARK_SNAPSHOT", "/benchmarks/snapshot.json")
    ).parent
    if not (root / "memory" / match.group(1) / "time.json").is_file():
        return None
    return memory_url.removesuffix("report.html") + "time.html"


SERVE_METRICS = ("ttft", "itl", "e2e", "tps")


def daily(data, params, theme="dark"):
    get = lambda name, default="": (params.get(name) or [default])[0]
    series = data["series"]
    metrics = data["metrics"]
    from transformersci.benchmarks import bisect as bisect_jobs

    running = bisect_jobs.active() if bisect_enabled() else {}
    metric = get("metric", next(iter(metrics), "e2e"))
    if metric not in metrics:
        metric = next(iter(metrics), "e2e")
    model = get("model")
    group = get("group")
    proc_metric = get("processor_metric", "time")
    if proc_metric not in ("time", "syncs"):
        proc_metric = "time"
    # The serve suite (a multi-turn chat on `transformers serve`) records the latency metrics only
    serve_metrics = [k for k in SERVE_METRICS if k in metrics]
    serve_metric = get("serve_metric", "ttft")
    if serve_metric not in serve_metrics:
        serve_metric = serve_metrics[0] if serve_metrics else "ttft"
    values = {
        "theme": theme if theme == "light" else "",
        "model": model,
        "group": group,
        "metric": metric,
        "processor_metric": proc_metric,
        "serve_metric": serve_metric,
    }

    def hidden(exclude):
        return "".join(
            f'<input type="hidden" name="{key}" value="{esc(value)}">'
            for key, value in values.items()
            if value and key != exclude
        )

    model_filter = select(
        "model",
        "Model",
        [("", "All models")] + [(m, m) for m in sorted({s["model"] for s in series})],
        model,
    )
    out = '<p class="meta">Daily main · median and min–max across runs · metrics recorded throughout the last seven daily runs</p>'
    out += f'<form class="filters" method="get" action="/benchmarks/main">{hidden("model")}{model_filter}<noscript><button>Apply</button></noscript>{link(url("main", theme=theme), "Reset")}</form>'
    groups = defaultdict(list)
    for s in series:
        if (not model or s["model"] == model) and (not group or s["group"] == group):
            groups[s["group"]].append(s)
    if not groups:
        return out + '<p class="notice">No daily series match these filters.</p>'
    sections = {
        "Generation": "generation",
        "Serve": "serve",
        "Multimodal processors (CPU)": "processors",
        "Multimodal encoders (GPU, bf16)": "encoders",
        "Rust libraries (tokenizers, safetensors)": "rustlib",
    }
    groups = dict(
        sorted(
            groups.items(),
            key=lambda kv: (
                list(sections).index(kv[0]) if kv[0] in sections else len(sections)
            ),
        )
    )
    out += (
        '<nav class="section-menu" aria-label="Benchmark sections">'
        + "".join(link("#" + sections.get(name, "series"), name) for name in groups)
        + "</nav>"
    )
    for name, items in groups.items():
        anchor = sections.get(name, "series")
        controls = ""
        if name == "Generation":
            controls = select(
                "metric",
                "Metric",
                [(k, v["label"]) for k, v in metrics.items()],
                metric,
            )
            controls = hidden("metric") + controls
        elif name == "Serve":
            controls = hidden("serve_metric") + select(
                "serve_metric",
                "Metric",
                [(k, metrics[k]["label"]) for k in serve_metrics],
                serve_metric,
            )
        elif name == "Multimodal encoders (GPU, bf16)":
            controls = hidden("processor_metric") + select(
                "processor_metric",
                "Metric",
                [("time", "Call time"), ("syncs", "GPU→CPU syncs")],
                proc_metric,
            )
        if controls:
            controls = f'<form class="filters" method="get" action="/benchmarks/main#{anchor}">{controls}<noscript><button>Apply</button></noscript></form>'
        out += f'<section class="benchmark-group" id="{anchor}"><div class="panel-heading"><h2>{esc(name)}</h2>{controls}</div><div class="grid">'
        for s in items:
            m = (
                metric
                if name == "Generation"
                else serve_metric
                if name == "Serve"
                else "time"
                if name == "Multimodal processors (CPU)"
                # each Rust-library series carries its own metric (tok/s for tokenize, MB/s for safetensors)
                else s["metric"]
                if name == "Rust libraries (tokenizers, safetensors)"
                else proc_metric
            )
            meta = (
                metrics if name in ("Generation", "Serve") else data["series_metrics"]
            ).get(m, {})
            unit = meta.get("unit", "")
            out += f'<article class="card"><h3>{esc(s["model"])}</h3><p class="meta">{esc(s["scenario"])}<br>{esc(s["gpu"])}</p>'
            points = [p for p in s["points"] if m in p["values"]]
            if not points:
                out += '<p class="muted">This metric is not available for this series.</p></article>'
                continue
            last = points[-1]["values"][m][0]
            first = points[0]["values"][m][0]
            out += f'<p class="metric-value"><span class="meta">{esc(meta.get("label", m))}</span><span class="headline">{esc(fmt(last, unit))}</span></p>'
            if first and len(points) > 1:
                change = (last / first - 1) * 100
                worse = change < 0 if meta.get("higher_is_better") else change > 0
                out += f'<p class="delta {"bad" if worse else "good"}">{change:+.2f}% since {esc(points[0]["date"][:10])}</p>'
            bisectable = bool(
                bisect_enabled() and s.get("bisect") and name == "Generation"
            )
            step = largest_step(s["points"]) if bisectable else None
            series_box_name = bisect_jobs.bisect_box(s)["name"] if bisectable else ""
            out += chart(
                points,
                m,
                unit,
                (step[0]["commit"], step[1]["commit"]) if step else None,
            )
            if step:
                before, after, change = step
                out += (
                    f'<p class="meta">Largest day-over-day e2e step (shaded on the chart): {esc(before["date"][:10])} → '
                    f"{esc(after['date'][:10])}, {change:+.2f}% "
                    + bisect_button(
                        s["key"],
                        before["commit"],
                        after["commit"],
                        "Bisect this step",
                        running,
                        box=series_box_name,
                    )
                    + "</p>"
                )
            reports = [p for p in s["points"] if p.get("memory")]
            theme_query = "?theme=light" if theme == "light" else ""
            if reports:
                memory = "/benchmarks/" + reports[-1]["memory"]
                out += (
                    '<p class="meta">'
                    + link(memory + theme_query, "Memory report")
                    + (
                        " · " + link(time_report(memory) + theme_query, "Time report")
                        if time_report(memory)
                        else ""
                    )
                    + f", {esc(reports[-1]['date'][:10])}"
                    + " · what held GPU and host memory at the peak, and where the time went</p>"
                )
            rows = []
            previous = {p["commit"]: q for q, p in zip(s["points"], s["points"][1:])}
            for p in reversed(points):
                v = p["values"][m]
                rows.append(
                    [
                        esc(p["date"]),
                        commit(p["commit"]),
                        esc(p.get("subject", "")),
                        esc(fmt(v[0], unit)),
                        esc(f"{fmt(v[1])} – {fmt(v[2])}"),
                        esc(p["runs"]),
                        esc(p["failed"]),
                    ]
                    + (
                        [
                            link("/benchmarks/" + p["memory"] + theme_query, "report")
                            if p.get("memory")
                            else ""
                        ]
                        if reports
                        else []
                    )
                    + (
                        [
                            bisect_button(
                                s["key"],
                                previous[p["commit"]]["commit"],
                                p["commit"],
                                active=running,
                                box=series_box_name,
                            )
                            if p["commit"] in previous
                            else ""
                        ]
                        if bisectable
                        else []
                    )
                )
            out += (
                "<details><summary>Data and commits</summary>"
                + table(
                    [
                        "Date",
                        "Commit",
                        "Subject",
                        "Median",
                        "Min–max",
                        "Runs",
                        "Failed",
                    ]
                    + (["Memory"] if reports else [])
                    + (["Bisect"] if bisectable else []),
                    rows,
                )
                + "</details>"
            )
            if points[-1].get("sync_sources"):
                out += (
                    "<details><summary>Latest GPU→CPU sync sources</summary>"
                    + table(
                        ["Source", "Count"],
                        [
                            [esc(k), esc(v)]
                            for k, v in points[-1]["sync_sources"].items()
                        ],
                    )
                    + "</details>"
                )
            if points[-1].get("outputs"):
                out += (
                    "<details><summary>Latest output hashes</summary><code>"
                    + "<br>".join(esc(v) for v in points[-1]["outputs"])
                    + "</code></details>"
                )
            out += "</article>"
        out += "</div></section>"
    if bisect_enabled():
        out += bisect_dialog() + BISECT_SCRIPT
    return out


def bisect_dialog():
    """The confirmation dialog of the Bisect buttons, with the bench box to run on (the series' own preselected)."""
    from transformersci.benchmarks import bisect as bisect_jobs

    options = "".join(
        f'<option value="{esc(b["name"])}">{esc(b["label"])}{" (default)" if b["default"] else ""}</option>'
        for b in bisect_jobs.boxes()
    )
    return (
        '<dialog id="bisect-dialog" class="bisect-dialog"><form method="dialog">'
        '<h3>Start a bisect</h3><p class="what meta"></p>'
        f'<label>Bench box<select name="box">{options}</select></label>'
        '<p class="meta">The daily series ran on the preselected box: a regression on one box may not show on '
        "another. The result is posted to #transformers-benchmark.</p>"
        '<menu><button value="cancel">Cancel</button><button value="ok" class="primary">Bisect</button></menu>'
        "</form></dialog>"
    )


def bisect_enabled():
    return os.getenv("TCI_BENCHMARK_BISECT_ENABLED") == "1"


BISECT_SCRIPT = """<script>
(() => {
  const buttons = [...document.querySelectorAll('button.bisect')];
  const signIn = () => { location.href = '/auth/github?next=' + encodeURIComponent(location.pathname + location.search); };
  fetch('/auth/me', {cache: 'no-store'}).then(r => {
    if (r.ok) return;
    for (const b of buttons) { b.textContent = 'Sign in to bisect'; b.dataset.signin = '1'; }
  }).catch(() => {});
  for (const b of buttons) b.addEventListener('click', async () => {
    if (b.dataset.signin) return signIn();
    const dialog = document.getElementById('bisect-dialog');
    dialog.querySelector('.what').textContent = b.dataset.good.slice(0, 10) + '..' + b.dataset.bad.slice(0, 10);
    const select = dialog.querySelector('select');
    if ([...select.options].some(o => o.value === b.dataset.box)) select.value = b.dataset.box;
    dialog.returnValue = '';
    dialog.showModal();
    await new Promise(resolve => dialog.addEventListener('close', resolve, {once: true}));
    if (dialog.returnValue !== 'ok') return;
    b.disabled = true;
    const r = await fetch('/benchmarks/bisect', {method: 'POST', cache: 'no-store',
      headers: {'Content-Type': 'application/json', 'X-TCI-Action': '1'},
      body: JSON.stringify({series: b.dataset.series, good: b.dataset.good, bad: b.dataset.bad, box: select.value})});
    const data = await r.json().catch(() => ({}));
    if (r.status === 401) return signIn();
    if (r.ok) { location.href = data.url; return; }
    b.disabled = false;
    alert('Bisect not queued: ' + (data.error || r.status));
  });
})();
</script>"""


def bisect_button(series, good, bad, label="Bisect", active=None, box=""):
    """The Bisect button, or a link to the series' bisect when one is already queued or running."""
    job = (active or {}).get(series)
    if job:
        state = "queued" if job["state"] == "queued" else "in progress"
        return (
            f'<a class="bisect-live" href="/benchmarks/bisect/{esc(job["id"])}">'
            f'<span class="dot"></span>Bisect {state}</a>'
        )
    return (
        f'<button type="button" class="bisect" data-series="{esc(series)}" data-good="{esc(good)}" '
        f'data-bad="{esc(bad)}" data-box="{esc(box)}">{esc(label)}</button>'
    )


BISECT_MIN_STEP = 2.0  # %: smaller day-over-day steps are within the daily run's own spread, no button


def largest_step(points, minimum=BISECT_MIN_STEP):
    """The adjacent daily points with the largest e2e change, as (before, after, %); None under `minimum` %."""
    steps = [
        (a, b, (b["values"]["e2e"][0] / a["values"]["e2e"][0] - 1) * 100)
        for a, b in zip(points, points[1:])
        if a["values"].get("e2e") and b["values"].get("e2e") and a["values"]["e2e"][0]
    ]
    step = max(steps, key=lambda s: abs(s[2]), default=None)
    return step if step and abs(step[2]) >= minimum else None


def profile_links(profiles):
    """The memory and time reports of an A/B's base and head (tperf ab with PROFILE)."""
    sides = []
    for side in ("base", "head"):
        if side not in profiles:
            continue
        memory = "/benchmarks/" + profiles[side]
        time_url = time_report(memory)
        sides.append(
            f"{side.capitalize()}: "
            + link(memory, "memory report")
            + (" · " + link(time_url, "time report") if time_url else "")
        )
    if not sides:
        return ""
    return (
        '<p class="meta">Profiles (a separate, untimed run of each side): '
        + " · ".join(sides)
        + "</p>"
    )


def pr_jobs(pr, theme="dark"):
    """The PR's bench jobs (tperf bench, /askserge bench), above its runs: each job's runs are published here."""
    from transformersci.benchmarks import bisect as bisect_jobs

    jobs = bisect_jobs.jobs_for_pr(pr)
    if not jobs:
        return ""
    items = "".join(
        f"<li>{link(bisect_jobs.job_path(j), j['id'])} · {esc(bisect_jobs.job_state(j))} · "
        f"{esc(bisect_jobs.box_label(j))} · requested by {esc(j['requester'])}</li>"
        for j in jobs[:5]
    )
    return f'<section class="notice"><strong>Bench jobs for this PR</strong> (their runs are below)<ul>{items}</ul></section>'


def comparisons(data):
    out = '<p class="muted">Base and head run side by side, swapping GPUs each round. Change fits out the GPU difference; positive means worse (slower or less throughput). Confidence intervals are 95%; verdict threshold is 1%.</p>'
    for run in data["abs"]:
        out += f'<section class="card"><h2>{esc(run["model"])} · {esc(run["date"])}</h2><p>Base {commit(run["base_commit"])} → head {commit(run["head_commit"])}</p><p class="meta">{esc(run["ab_id"])}</p><details><summary>Benchmark arguments</summary><code>{esc(run["bench_args"])}</code></details>'
        out += profile_links(run.get("profiles") or {})
        for scenario in run["scenarios"]:
            out += f"<h3>{esc(scenario['scenario'])} · {scenario['rounds']} paired rounds</h3>"
            rows = []
            for m in scenario["metrics"]:
                cls = (
                    "bad"
                    if m["verdict"] == "REGRESSION"
                    else "good"
                    if m["verdict"] == "improvement"
                    else "muted"
                )
                lo, hi = m["ci"]
                interval = (
                    f"{fmt(lo)}% to {fmt(hi)}%"
                    if lo is not None and hi is not None
                    else "Unbounded (insufficient rounds)"
                )
                rows.append(
                    [
                        esc(m["name"]),
                        esc(fmt(m["base"])),
                        esc(fmt(m["head"])),
                        esc(fmt(m["change_pct"], "%")),
                        esc(interval),
                        f'<span class="{cls}">{esc(m["verdict"])}</span>',
                    ]
                )
            out += (
                table(["Metric", "Base", "Head", "Change", "95% CI", "Verdict"], rows)
                if rows
                else "<p>No complete measurement pairs.</p>"
            )
            if scenario["counters"]:
                out += (
                    '<p class="meta">Counters: first generation / warmup / measurement</p>'
                    + table(
                        ["Counter", "Base", "Head"],
                        [
                            [esc(k), esc(v["base"]), esc(v["head"])]
                            for k, v in scenario["counters"].items()
                        ],
                    )
                )
        if run["failed"]:
            out += (
                '<p class="bad">Failed scenarios: '
                + esc(", ".join(run["failed"]))
                + "</p>"
            )
        out += "</section>"
    return out or "<p>No comparisons yet.</p>"


def overview(data, theme="dark"):
    main = data["main"]
    out = f'<section class="card overview-card"><h2>{link(url("main", theme=theme), "Daily main")}</h2><p><span class="headline">{main["series"]}</span> series across {main["days"]} days</p><p>Latest: {esc(main["last_date"] or "No daily runs yet")} · {commit(main["last_commit"])}</p></section>'
    if profiles := data.get("device_profiles"):
        rows = []
        for profile in profiles:
            group = profile["group"]
            mode = "Compiled" if profile["compiled"] else "Eager"
            rows.append(
                [
                    link(f"/benchmarks/memory/{group}/time.html", profile["model"]),
                    esc(profile["attention"]),
                    mode,
                    f"{profile['launches']:,}",
                    f"{profile['attributed']:,}",
                ]
            )
        out += (
            '<section class="benchmark-group" id="cuda-profiles"><h2>CUDA profiles</h2>'
        )
        out += table(
            [
                "Model and timeline",
                "Attention",
                "Execution",
                "CUDA launches",
                "Observed Hub caller",
            ],
            rows,
        )
        out += "</section>"
    out += '<section class="comparison-list"><h2>Pull requests and benchmark changes</h2><p class="muted">Verdicts describe the latest run. Open a comparison to see every run.</p>'
    if not data["prs"]:
        return out + '<p class="notice">No side-by-side runs yet.</p></section>'
    rows = []
    # newest run first (PR benches from Slack or tperf bench land at the top)
    for pr in sorted(data["prs"], key=lambda p: p.get("last_date") or "", reverse=True):
        verdicts = " ".join(
            f'<span class="chip {"bad" if k == "regression" else "good" if k == "improvement" else ""}">{v} {esc(k)}</span>'
            for k, v in pr["verdicts"].items()
        )
        rows.append(
            [
                link(url(pr["file"].removesuffix(".html"), theme=theme), pr["label"]),
                esc(pr["title"]),
                esc(", ".join(pr["models"])),
                esc(pr["runs"]),
                esc(pr["last_date"]),
                verdicts,
            ]
        )
    return (
        out
        + table(["Comparison", "Title", "Models", "Runs", "Latest", "Verdicts"], rows)
        + "</section>"
    )


@lru_cache(maxsize=1)
def _read_snapshot(path, mtime_ns):
    return json.loads(Path(path).read_text())


def render(path, params):
    theme = "light" if (params.get("theme") or [""])[0] == "light" else "dark"
    name = path.removeprefix("/benchmarks").strip("/") or "index"
    if not re.fullmatch(r"index|main|benchmark-changes|pr-[1-9][0-9]*", name):
        return 404, document(
            "Not found",
            "<h1>Benchmark page not found</h1>" + link(url(theme=theme), "Benchmarks"),
            theme,
        )
    snapshot = Path(
        os.environ.get("TCI_BENCHMARK_SNAPSHOT", "/benchmarks/snapshot.json")
    )
    try:
        data = _read_snapshot(str(snapshot), snapshot.stat().st_mtime_ns)
    except (OSError, ValueError):
        return 503, document(
            "Benchmarks",
            '<h1>Benchmarks</h1><p class="notice">Benchmark data is temporarily unavailable. Please try again shortly.</p>',
            theme,
        )
    pages = data["pages"]
    page = pages.get(name + ".html")
    if page is None:
        return 404, document(
            "Not found",
            "<h1>Benchmark page not found</h1>" + link(url(theme=theme), "Benchmarks"),
            theme,
        )
    title = "Benchmarks" if name == "index" else page["page"]["heading"]
    body = tabs(name, theme)
    body += f'<h1>{esc(title)}</h1><p class="muted">{esc(page["host"])}</p>'
    if page["page"].get("link"):
        body += (
            "<p>" + link(page["page"]["link"], "View pull request on GitHub") + "</p>"
        )
    if time.time() - data["updated_at"] > 48 * 3600:
        body += '<p class="notice" role="status">These results are more than 48 hours old. Showing the last complete dataset snapshot.</p>'
    if name == "index":
        body += overview(page, theme)
    elif name == "main":
        body += daily(page, params, theme)
    else:
        body += pr_jobs(int(name.removeprefix("pr-")), theme) + comparisons(page)
    updated = datetime.fromtimestamp(data["updated_at"], timezone.utc).strftime(
        "%Y-%m-%d %H:%M UTC"
    )
    body += (
        "<footer>"
        + link("https://huggingface.co/datasets/" + data["dataset"], data["dataset"])
        + f" · Snapshot {esc(data['revision'][:10])} · Updated {esc(updated)}</footer>"
    )
    return 200, document(title, body, theme)
