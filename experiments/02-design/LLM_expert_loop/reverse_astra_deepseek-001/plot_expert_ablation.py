"""Plot the held-out Astra trajectory through g018 and its g005 ablation."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter
import numpy as np


DEFAULT_ANALYSIS = Path(__file__).resolve().parent / "analysis/figure-g000-g018"
BLUE = "#146db0"
GREEN = "#14865d"
GRAY = "#8e99a5"


def read_curves(analysis):
    specs = {"guided": list(range(19)), "control": [5, 6, 7]}
    curves = {name: {} for name in specs}
    with (analysis / "generation_best_cost.csv").open() as stream:
        for row in csv.DictReader(stream):
            method = row["method"]
            if method not in specs:
                continue
            if row["status"] != "ok":
                raise ValueError(f"Incomplete held-out results for {method} g{row['generation']}")
            curves[method][int(row["generation"])] = float(row["best_mean_cost"])
    for name, expected in specs.items():
        if sorted(curves[name]) != expected:
            raise ValueError(f"{name} generations do not match {expected}")
    if curves["control"][5] != curves["guided"][5]:
        raise ValueError("The two curves must share their g005 checkpoint cost")
    return curves


def draw_line(ax, curve, color, start, end, *, transform=lambda x: x, control=False, label=None):
    xs = sorted(g for g in curve if start <= g <= end)
    ax.plot(xs, [transform(curve[g]) for g in xs], color=color,
            linestyle=(0, (5, 2.2)) if control else "-", linewidth=1.8 if control else 2.4,
            marker="D" if control else "o", markersize=4.5,
            markerfacecolor="white" if control else color, label=label,
            zorder=4 if control else 3)


def zoom(ax, curves, start, end, title, *, show_control=False):
    guided = curves["guided"]
    draw_line(ax, guided, BLUE, start, end)
    values = [guided[g] for g in range(start, end + 1)]
    if show_control:
        draw_line(ax, curves["control"], GREEN, start, end, control=True)
        values.extend(curves["control"][g] for g in range(start, end + 1))
    low, high = min(values), max(values)
    span = max(high - low, 1)
    ax.set_xlim(start - .21, end + .21)
    ax.set_ylim(low - span * .35, high + span * .4)
    ax.set_xticks(range(start, end + 1))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:,.0f}"))
    ax.set(xlabel="Generation", ylabel="Minimum mean test cost")
    ax.set_title(title, loc="left", fontsize=11, pad=8, fontweight="semibold")
    ax.grid(True, color="#e1e5ea", linewidth=.65, alpha=.75)
    delta = guided[end] - guided[start]
    ax.annotate(f"{delta:+.2f}".replace("-", "−"), (end, guided[end]),
                xytext=(-8, -4), textcoords="offset points", ha="right", va="top",
                color=BLUE, fontsize=10, fontweight="semibold")
    if show_control:
        ax.annotate("Early stop · patience = 2", (end, curves["control"][end]),
                    xytext=(-7, 9), textcoords="offset points", ha="right", va="bottom",
                    color=GREEN, fontsize=9)


def create_plot(curves, reference, output, preview=None):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    fig = plt.figure(figsize=(11.8, 7.4), facecolor="white")
    grid = fig.add_gridspec(2, 2, height_ratios=(2.05, 1.26), left=.095, right=.978,
                            bottom=.12, top=.89, hspace=.47, wspace=.33)
    main = fig.add_subplot(grid[0, :])
    guided, control = curves["guided"], curves["control"]
    gap = lambda cost: cost - reference
    draw_line(main, guided, BLUE, 0, 18, transform=gap, label="Astra mainline · DeepSeek expert from g005")
    draw_line(main, control, GREEN, 5, 7, transform=gap, control=True, label="Astra without expert · patience = 2")
    gaps = [gap(cost) for curve in curves.values() for cost in curve.values()]
    if min(gaps) <= 0:
        raise ValueError("The reference log scale requires positive DLP gaps")
    log_low, log_high = math.log(min(gaps)), math.log(max(gaps))
    pad = max(.10 * (log_high - log_low), .02)
    main.set_yscale("log")
    main.set_ylim(math.exp(log_low - pad), math.exp(log_high + pad))
    main.set_yticks(np.geomspace(*main.get_ylim(), 7))
    main.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y + reference:,.0f}"))
    main.yaxis.set_minor_formatter(NullFormatter())
    main.set_xlim(-.3, 18.35)
    main.set_xticks(range(19))
    main.set_xlabel("Generation")
    main.set_ylabel("Minimum mean test cost\n(log-scaled DLP gap; raw-cost ticks)")
    main.grid(axis="y", color="#d9dde3", linewidth=.7, alpha=.65)
    main.grid(axis="x", color="#e9edf2", linewidth=.5, alpha=.6)
    for generation in (5, 11, 15):
        main.axvline(generation, color=GRAY, linestyle="--", linewidth=1, zorder=1)
        main.scatter([generation], [gap(guided[generation])], s=65, facecolor="white",
                     edgecolor=BLUE, linewidth=1.5, zorder=6)
    main.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e1e5ea",
                fontsize=9, handlelength=2.8)
    zoom(fig.add_subplot(grid[1, 0]), curves, 5, 7, "After g005: matched two generations", show_control=True)
    zoom(fig.add_subplot(grid[1, 1]), curves, 15, 18, "After g015: cost improvement")
    fig.suptitle("Expert-guided Astra evolution and unguided control",
                 x=.095, y=.967, ha="left", fontsize=16, fontweight="bold")
    fig.text(.095, .035, "Held-out evaluation: five instances × two arrival seeds. "
                         "Each point is the minimum mean cost among that generation’s survivors.",
             fontsize=8.6, color="#526073")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="svg", bbox_inches="tight", pad_inches=.12, facecolor="white")
    if preview:
        fig.savefig(preview, format="png", bbox_inches="tight", pad_inches=.12, dpi=135, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, default=DEFAULT_ANALYSIS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    output = args.output or args.analysis / "ASTRA_DEEPSEEK_ABLATION_G018.svg"
    if output.suffix.lower() != ".svg":
        parser.error("Use an .svg output path.")
    curves = read_curves(args.analysis)
    reference = statistics.mean(json.loads((args.analysis / "dlp.json").read_text())["costs"])
    create_plot(curves, reference, output, args.preview)
    print(output)


if __name__ == "__main__":
    main()
