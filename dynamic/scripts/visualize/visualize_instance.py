"""Generate an interactive HTML visualization of a dynamic instance.

The HTML contains:
- A time slider to scrub through the horizon.
- A grid of bar charts, one per region, showing the order-type demand
  distribution at the selected period.
- Play/pause buttons to animate through time.

The output is a single self-contained HTML file (uses Chart.js from CDN).

Example:
    python scripts/visualize/visualize_instance.py \
        --instance data/instances/region_hotspot_100 \
        --output-dir runs/visualizations
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.scenarios.dynamic_instance import DynamicInstance


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
    <style>
        :root {{
            --bg: #f8f9fa;
            --panel: #ffffff;
            --text: #212529;
            --muted: #6c757d;
            --accent: #2563eb;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background: var(--bg);
            color: var(--text);
            margin: 0;
            padding: 24px;
        }}
        h1 {{
            margin: 0 0 8px 0;
            font-size: 22px;
        }}
        .subtitle {{
            color: var(--muted);
            font-size: 14px;
            margin-bottom: 20px;
        }}
        .controls {{
            display: flex;
            align-items: center;
            gap: 16px;
            background: var(--panel);
            padding: 16px 20px;
            border-radius: 12px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.08);
            margin-bottom: 20px;
            flex-wrap: wrap;
        }}
        .controls label {{
            font-size: 14px;
            font-weight: 500;
        }}
        input[type=range] {{
            flex: 1 1 300px;
            min-width: 200px;
        }}
        .period-display {{
            font-variant-numeric: tabular-nums;
            font-weight: 600;
            color: var(--accent);
            min-width: 80px;
        }}
        button {{
            padding: 8px 16px;
            border: none;
            border-radius: 8px;
            background: var(--accent);
            color: white;
            font-size: 14px;
            cursor: pointer;
        }}
        button:hover {{
            opacity: 0.9;
        }}
        .grid {{
            display: grid;
            grid-template-columns: repeat({cols}, minmax(280px, 1fr));
            gap: 16px;
        }}
        .chart-card {{
            background: var(--panel);
            border-radius: 12px;
            padding: 16px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.08);
        }}
        .chart-card h3 {{
            margin: 0 0 12px 0;
            font-size: 14px;
            color: var(--muted);
            text-align: center;
        }}
        canvas {{
            width: 100% !important;
            height: 220px !important;
        }}
        @media (max-width: 1200px) {{
            .grid {{ grid-template-columns: repeat({cols_small}, 1fr); }}
        }}
        @media (max-width: 768px) {{
            .grid {{ grid-template-columns: 1fr; }}
        }}
    </style>
</head>
<body>
    <h1>{title}</h1>
    <div class="subtitle">
        Horizon: {horizon} periods &middot; {n_regions} regions &middot; {n_types} order types &middot; {n_changes} demand changes
    </div>
    <div class="subtitle">
        {scenario_desc}
    </div>

    <div class="controls">
        <label for="periodSlider">Period</label>
        <input type="range" id="periodSlider" min="0" max="{max_slider}" value="0" step="1">
        <span class="period-display" id="periodDisplay">0</span>
        <button id="playBtn">Play</button>
        <button id="pauseBtn" style="display:none">Pause</button>
    </div>

    <div class="chart-card" style="margin-bottom: 20px;">
        <h3>Region total demand over time</h3>
        <canvas id="totalChart" style="height: 260px !important;"></canvas>
    </div>

    <div class="grid" id="chartGrid"></div>

    <script>
        const TIME_LABELS = {time_labels};
        const ORDER_TYPE_LABELS = {order_type_labels};
        const REGION_LABELS = {region_labels};
        const TARGET_REGION = {target_region_js};
        const DATA = {data};  // DATA[time_idx][region_idx][order_type_idx]

        const nRegions = REGION_LABELS.length;
        const nTypes = ORDER_TYPE_LABELS.length;
        const charts = [];

        // Build a qualitative palette that works for up to ~12 categories.
        function hsl(i, n) {{
            const hue = (i * 360 / Math.max(n, 1)) % 360;
            return `hsl(${{hue}}, 70%, 55%)`;
        }}
        const colors = Array.from({{length: nTypes}}, (_, i) => hsl(i, nTypes));
        const regionColors = Array.from({{length: nRegions}}, (_, i) => hsl(i, nRegions));

        // ---- Top line chart: per-region total demand over time ----
        const regionTotals = DATA.map(frame => frame.map(col => col.reduce((a, b) => a + b, 0)));
        const totalChart = new Chart(document.getElementById('totalChart').getContext('2d'), {{
            type: 'line',
            data: {{
                labels: TIME_LABELS,
                datasets: REGION_LABELS.map((lbl, r) => ({{
                    label: lbl,
                    data: regionTotals.map(row => row[r]),
                    borderColor: regionColors[r],
                    backgroundColor: regionColors[r],
                    borderWidth: r === TARGET_REGION ? 3.5 : 1.2,
                    borderDash: r === TARGET_REGION ? [] : [4, 3],
                    pointRadius: 0,
                    tension: 0.1,
                }}))
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                interaction: {{ mode: 'index', intersect: false }},
                plugins: {{
                    legend: {{ position: 'right', labels: {{ boxWidth: 12, font: {{ size: 10 }} }} }},
                    tooltip: {{
                        callbacks: {{ label: ctx => `${{ctx.dataset.label}}: ${{ctx.raw.toFixed(4)}}` }}
                    }}
                }},
                scales: {{
                    x: {{ ticks: {{ maxTicksLimit: 20, font: {{ size: 10 }} }} }},
                    y: {{ beginAtZero: true, title: {{ display: true, text: 'Region total demand' }} }}
                }}
            }}
        }});

        // ---- Per-region bar charts ----

        const grid = document.getElementById('chartGrid');
        for (let r = 0; r < nRegions; r++) {{
            const card = document.createElement('div');
            card.className = 'chart-card';
            const targetMark = r === TARGET_REGION ? ' (target)' : '';
            card.innerHTML = `<h3>${{REGION_LABELS[r]}}${{targetMark}}</h3><canvas id="chart-${{r}}"></canvas>`;
            if (r === TARGET_REGION) {{
                card.style.border = '2px solid var(--accent)';
            }}
            grid.appendChild(card);

            const ctx = document.getElementById(`chart-${{r}}`).getContext('2d');
            charts.push(new Chart(ctx, {{
                type: 'bar',
                data: {{
                    labels: ORDER_TYPE_LABELS,
                    datasets: [{{
                        data: DATA[0][r],
                        backgroundColor: colors,
                        borderWidth: 0,
                        borderRadius: 3,
                    }}]
                }},
                options: {{
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {{
                        legend: {{ display: false }},
                        tooltip: {{
                            callbacks: {{
                                label: ctx => `${{ctx.raw.toFixed(5)}}`
                            }}
                        }}
                    }},
                    scales: {{
                        y: {{
                            beginAtZero: true,
                            max: {y_max},
                            title: {{ display: true, text: 'Demand probability' }},
                            ticks: {{ font: {{ size: 10 }} }}
                        }},
                        x: {{
                            ticks: {{ font: {{ size: 9 }}, maxRotation: 90, minRotation: 90 }}
                        }}
                    }}
                }}
            }}));
        }}

        const slider = document.getElementById('periodSlider');
        const display = document.getElementById('periodDisplay');
        const playBtn = document.getElementById('playBtn');
        const pauseBtn = document.getElementById('pauseBtn');

        function updateCharts(idx) {{
            display.textContent = TIME_LABELS[idx];
            for (let r = 0; r < nRegions; r++) {{
                charts[r].data.datasets[0].data = DATA[idx][r];
                charts[r].update('none');  // efficient update
            }}
        }}
        slider.addEventListener('input', () => updateCharts(parseInt(slider.value, 10)));

        let intervalId = null;
        playBtn.addEventListener('click', () => {{
            playBtn.style.display = 'none';
            pauseBtn.style.display = 'inline-block';
            intervalId = setInterval(() => {{
                let idx = parseInt(slider.value, 10) + 1;
                if (idx >= TIME_LABELS.length) idx = 0;
                slider.value = idx;
                updateCharts(idx);
            }}, {play_interval_ms});
        }});
        pauseBtn.addEventListener('click', () => {{
            clearInterval(intervalId);
            playBtn.style.display = 'inline-block';
            pauseBtn.style.display = 'none';
        }});

        // Initialize
        updateCharts(0);
    </script>
</body>
</html>
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate interactive HTML visualization of a dynamic instance."
    )
    parser.add_argument(
        "--instance",
        type=Path,
        required=True,
        help="Path to a saved DynamicInstance directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output HTML path (default: <instance_dir>/visualization.html).",
    )
    parser.add_argument(
        "--sample-every",
        type=int,
        default=10,
        help="Sample every N periods for the slider (default: 10).",
    )
    parser.add_argument(
        "--play-interval-ms",
        type=int,
        default=200,
        help="Milliseconds between frames during auto-play (default: 200).",
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=None,
        help="Number of columns in the grid (default: auto).",
    )
    return parser.parse_args(argv)


def compute_sampled_data(dyn_inst: DynamicInstance, sample_every: int) -> tuple[list[int], np.ndarray]:
    """Return sampled period indices and lam array of shape (T_sampled, Q, J)."""
    periods = list(range(0, dyn_inst.T, sample_every))
    if periods[-1] != dyn_inst.T - 1:
        periods.append(dyn_inst.T - 1)

    lam_traj = []
    for t in periods:
        lam_t, _ = dyn_inst.demand_at(t)
        lam_traj.append(lam_t)

    return periods, np.stack(lam_traj, axis=0)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    dyn_inst = DynamicInstance.load(args.instance)
    print(f"Loaded instance: {args.instance.name}")
    print(f"Horizon: {dyn_inst.T}, changes: {dyn_inst.n_changes}")

    output_path = args.output or (args.instance / "visualization.html")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    periods, lam_traj = compute_sampled_data(dyn_inst, args.sample_every)
    # lam_traj shape: (T_sampled, n_order_types, n_regions)
    # We want DATA[time][region][order_type]
    data = lam_traj.transpose(0, 2, 1).tolist()

    n_regions = dyn_inst.initial.n_regions
    n_types = dyn_inst.initial.n_order_types
    cols = args.cols or min(5, n_regions)
    cols_small = min(3, n_regions)

    # Scenario description from instance metadata.
    meta = dyn_inst.meta
    change_type = meta.get("change_type", "unknown")
    pattern = meta.get("pattern", "unknown")
    amplitude = meta.get("amplitude", "?")
    target_region = meta.get("target_region")
    seed_change = meta.get("seed_change", "?")
    seed_order = meta.get("seed_order", "-")
    scenario_parts = [
        f"Scenario: {change_type} / {pattern}, amplitude={amplitude}",
    ]
    if target_region is not None:
        scenario_parts.append(f"target=R{target_region}")
    scenario_parts.append(f"seed_change={seed_change}, seed_order={seed_order}")
    scenario_desc = " &middot; ".join(scenario_parts)

    # Determine a sensible y-axis max (round up to nearest 0.05).
    y_max = float(np.ceil(lam_traj.max() / 0.05) * 0.05)

    html = HTML_TEMPLATE.format(
        title=f"Dynamic Demand: {args.instance.name}",
        horizon=dyn_inst.T,
        n_regions=n_regions,
        n_types=n_types,
        n_changes=dyn_inst.n_changes,
        scenario_desc=scenario_desc,
        target_region_js=json.dumps(target_region),
        max_slider=len(periods) - 1,
        time_labels=json.dumps(periods),
        order_type_labels=json.dumps([f"Q{q}" for q in range(n_types)]),
        region_labels=json.dumps([f"R{j}" for j in range(n_regions)]),
        data=json.dumps(data),
        y_max=y_max,
        play_interval_ms=args.play_interval_ms,
        cols=cols,
        cols_small=cols_small,
    )

    output_path.write_text(html, encoding="utf-8")
    print(f"Saved interactive visualization to: {output_path}")
    print(f"Open it in a browser. File size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
