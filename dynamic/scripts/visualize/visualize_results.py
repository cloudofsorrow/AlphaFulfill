"""Generate an interactive HTML visualization of an experiment run.

Reads ``report.json`` produced by ``scripts/run_online_evolve.py`` and renders:
- a cost comparison table (instance × mode, plus Δ% vs baseline);
- a grouped bar chart of mean total cost per mode per instance;
- per-instance per-segment cost curves (adaptation speed after demand shifts);
- an online-evolve summary (LLM calls, generated candidates) when the run
  directory contains ``archive_online_evolve/`` outputs.

The output is a single self-contained HTML file (uses Chart.js from CDN).

Example:
    python scripts/visualize/visualize_results.py \
        --run-dir runs/online_evolve/20260807_120000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
               background: #f8f9fa; color: #212529; margin: 0; padding: 24px; }}
        h1 {{ font-size: 22px; }} h2 {{ font-size: 17px; margin-top: 32px; }}
        .muted {{ color: #6c757d; font-size: 13px; }}
        .panel {{ background: #fff; border: 1px solid #dee2e6; border-radius: 8px;
                  padding: 16px; margin-bottom: 16px; }}
        table {{ border-collapse: collapse; font-size: 13px; }}
        th, td {{ border: 1px solid #dee2e6; padding: 6px 10px; text-align: right; }}
        th {{ background: #f1f3f5; }} td:first-child, th:first-child {{ text-align: left; }}
        .chart-box {{ max-width: 960px; }}
        .headline {{ font-size: 15px; font-weight: 600; color: #2563eb; }}
    </style>
</head>
<body>
    <h1>{title}</h1>
    <div class="muted">{config_line}</div>
    <div class="panel"><span class="headline">{headline}</span></div>

    <h2>Mean total cost per instance</h2>
    <div class="panel">{cost_table}</div>
    <div class="panel chart-box"><canvas id="costBar" style="height:320px !important;"></canvas></div>

    <h2>Per-segment cost curves</h2>
    {segment_charts}

    {online_section}

<script>
const REPORT = {report_json};
const MODES = REPORT.modes;
const INSTANCES = Object.keys(REPORT.instances);
const COLORS = ["#6c757d", "#2563eb", "#16a34a", "#dc2626", "#d97706", "#7c3aed"];

new Chart(document.getElementById("costBar"), {{
    type: "bar",
    data: {{
        labels: INSTANCES,
        datasets: MODES.map((m, i) => ({{
            label: m,
            data: INSTANCES.map(inst => REPORT.instances[inst].cost_mean[m]),
            backgroundColor: COLORS[i % COLORS.length],
        }})),
    }},
    options: {{ responsive: true, plugins: {{ legend: {{ position: "top" }} }} }},
}};

INSTANCES.forEach(inst => {{
    const canvas = document.getElementById("seg_" + inst);
    if (!canvas) return;
    const nSegs = Math.max(...MODES.map(m => (REPORT.segment_costs[m] || {{}})[inst]?.length || 0));
    new Chart(canvas, {{
        type: "line",
        data: {{
            labels: Array.from({{length: nSegs}}, (_, i) => i),
            datasets: MODES.map((m, i) => ({{
                label: m,
                data: (REPORT.segment_costs[m] || {{}})[inst] || [],
                borderColor: COLORS[i % COLORS.length],
                backgroundColor: COLORS[i % COLORS.length],
                pointRadius: 2,
                tension: 0.2,
            }})),
        }},
        options: {{
            responsive: true,
            plugins: {{ legend: {{ position: "top" }},
                       title: {{ display: true, text: inst }} }},
            scales: {{ x: {{ title: {{ display: true, text: "segment" }} }},
                       y: {{ title: {{ display: true, text: "cost" }} }} }},
        }},
    }});
}});
</script>
</body>
</html>
"""


def _fmt_cost(v: float | None) -> str:
    if v is None or v != v:  # None or NaN
        return "FAILED"
    return f"{v:,.1f}"


def _build_cost_table(report: dict) -> str:
    modes = report["modes"]
    baseline = report["baseline_mode"]
    other_modes = [m for m in modes if m != baseline]
    header = "<tr><th>instance</th>" + "".join(f"<th>{m}</th>" for m in modes)
    header += "".join(f"<th>Δ% {m}</th>" for m in other_modes) + "</tr>"
    rows = []
    for inst, entry in report["instances"].items():
        row = f"<td>{inst}</td>"
        row += "".join(f"<td>{_fmt_cost(entry['cost_mean'].get(m))}</td>" for m in modes)
        for m in other_modes:
            stats = entry["improvement_vs_baseline"].get(m)
            row += f"<td>{-100 * stats['mean']:.2f}%</td>" if stats else "<td>N/A</td>"
        rows.append("<tr>" + row + "</tr>")
    return "<table>" + header + "".join(rows) + "</table>"


def _build_segment_charts(report: dict) -> str:
    return "".join(
        f'<div class="panel chart-box"><canvas id="seg_{inst}" '
        f'style="height:260px !important;"></canvas></div>'
        for inst in report["instances"]
    )


def _collect_online_summaries(run_dir: Path) -> list[dict]:
    """Collect online_archive.json summaries from archive_online_evolve/."""
    out = []
    archive_root = run_dir / f"archive_online_evolve"
    if not archive_root.is_dir():
        return out
    for path in sorted(archive_root.glob("*/*/online_archive.json")):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        out.append(
            {
                "instance": path.parent.parent.name,
                "seed": path.parent.name,
                "api_calls_used": data.get("api_calls_used"),
                "n_candidates": data.get("n_candidates"),
                "total_cost": data.get("total_cost"),
            }
        )
    return out


def _build_online_section(run_dir: Path) -> str:
    rows = _collect_online_summaries(run_dir)
    if not rows:
        return ""
    header = (
        "<tr><th>instance</th><th>seed</th><th>api_calls</th>"
        "<th>candidates</th><th>total_cost</th></tr>"
    )
    body = "".join(
        f"<tr><td>{r['instance']}</td><td>{r['seed']}</td>"
        f"<td>{r['api_calls_used']}</td><td>{r['n_candidates']}</td>"
        f"<td>{_fmt_cost(r['total_cost'])}</td></tr>"
        for r in rows
    )
    return (
        "<h2>Online-evolve archive</h2>"
        f'<div class="panel"><table>{header}{body}</table></div>'
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="Experiment run directory containing report.json.")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output HTML path (default: <run-dir>/visualization.html).")
    args = parser.parse_args(argv)

    report_path = args.run_dir / "report.json"
    if not report_path.is_file():
        print(f"Error: {report_path} not found")
        return 1
    with open(report_path, encoding="utf-8") as f:
        report = json.load(f)

    config = report.get("config", {})
    config_line = (
        f"run: {args.run_dir} &nbsp;|&nbsp; population: {config.get('population')} "
        f"&nbsp;|&nbsp; modes: {config.get('modes')} &nbsp;|&nbsp; "
        f"seeds: {config.get('seeds') or 'instance default'}"
    )
    agg = report.get("aggregate_improvement_vs_baseline")
    if agg:
        headline = (
            f"Aggregate vs {report['baseline_mode']}: "
            f"total cost {-100 * agg['mean']:+.2f}% "
            f"(95% CI ±{100 * agg['ci95']:.2f}%, win rate {agg['win_rate']:.2f}, n={agg['n']})"
        )
    else:
        headline = "No paired improvement statistics available."

    html = HTML_TEMPLATE.format(
        title=f"Experiment results: {args.run_dir.name}",
        config_line=config_line,
        headline=headline,
        cost_table=_build_cost_table(report),
        segment_charts=_build_segment_charts(report),
        online_section=_build_online_section(args.run_dir),
        report_json=json.dumps(report),
    )

    out_path = args.output or (args.run_dir / "visualization.html")
    out_path.write_text(html, encoding="utf-8")
    print(f"Visualization saved to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
