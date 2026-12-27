"""Plot the four archived Basic, High, and Max population trajectories."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

from plot_population_test_regret import NAMES, REVERSE

PANELS = ("basic", "high", "max")
SERIES = ("deepseek_astra", "astra_deepseek", "human", "codex")
ARCHIVE = REVERSE / "analysis/cross-model-study/population-test-regret-expanded"
FIGURE = "population_regret_four_runs_triptych.png"


def read_panel(path):
    curves = {name: [] for name in SERIES}
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            name = row["series"]
            if int(row["pending"]) or not row["mean_regret"]:
                raise ValueError(f"Unsettled result in {path}: {name} g{row['generation']}")
            generation = int(row["generation"]) - int(name == "codex")
            curves[name].append((generation, float(row["mean_regret"])))
    for name, points in curves.items():
        points.sort()
        if not points or len({generation for generation, _ in points}) != len(points):
            raise ValueError(f"Missing or duplicate generations in {path}: {name}")
    return curves


def place_end_labels(ax, endpoints):
    """Keep endpoint labels separated in the axis' logarithmic display space."""
    bottom, top = map(math.log10, ax.get_ylim())
    span = top - bottom
    margin = 0.04 * span
    spacing = 0.092 * span
    ordered = sorted(endpoints, key=lambda item: item[2])
    positions = []
    for _, _, gap, _ in ordered:
        lower = positions[-1] + spacing if positions else bottom + margin
        positions.append(max(lower, math.log10(gap)))
    positions[-1] = min(positions[-1], top - margin)
    for index in range(len(positions) - 2, -1, -1):
        positions[index] = min(positions[index], positions[index + 1] - spacing)
    artists = []
    for (name, generation, gap, regret), position in zip(ordered, positions, strict=True):
        color = NAMES[name][1]
        height = 10 ** position
        ax.plot([generation, 22.1], [gap, height], color=color, lw=0.72, alpha=0.62, zorder=2)
        artists.append(ax.text(22.3, height, f"{regret:.6f}", color=color, va="center",
                               ha="left", fontsize=9.3, zorder=6))
    return artists


def draw_panel(ax, name, curves):
    regrets = [value for points in curves.values() for _, value in points]
    minimum = min(regrets)
    positive_gaps = [value - minimum for value in regrets if value > minimum]
    # Same minimum-anchored log-gap transform as the archived per-tier plots.
    floor = 0.64 * min(positive_gaps, default=1e-4)
    lo, hi = 0.84 * floor, 1.18 * max(positive_gaps, default=floor)
    ax.set(yscale="log", ylim=(lo, hi), xlim=(-0.55, 28.55), title=name.capitalize())
    ax.yaxis.set_major_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.tick_params(axis="x", length=2.5, color="#71808b", pad=4)
    for exponent in range(math.ceil(math.log10(lo)), math.floor(math.log10(hi)) + 1):
        ax.axhline(10.0 ** exponent, lw=0.6, color="#e1e7ed", zorder=0)
    for generation in (5, 11, 15):
        ax.axvline(generation, color="#aab8c5", lw=0.72, ls=(0, (3, 3)), zorder=1)

    lines, endpoints = [], []
    for key, points in curves.items():
        label, color, marker = NAMES[key]
        if key == "codex":
            label = "Codex self-iteration"
        generations, values = zip(*points, strict=True)
        gaps = [value - minimum if value > minimum else floor for value in values]
        line, = ax.plot(generations, gaps, color=color, marker=marker, markersize=3.7,
                        markeredgewidth=0.45, markeredgecolor="white", lw=1.65,
                        label=label, zorder=3)
        min_generations = [g for g, value in points if value == minimum]
        if min_generations:
            ax.scatter(min_generations, [floor] * len(min_generations), marker="v",
                       color=color, edgecolors="white", linewidths=0.5, s=22, zorder=4)
        lines.append(line)
        endpoints.append((key, generations[-1], gaps[-1], values[-1]))
    return lines, place_end_labels(ax, endpoints)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    target = args.output or args.input / FIGURE
    target.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 13,
        "axes.titleweight": "semibold", "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#8c98a3",
    })
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6))
    fig.subplots_adjust(left=0.067, right=0.987, bottom=0.16, top=0.809, wspace=0.124)
    panels = [draw_panel(ax, name, read_panel(args.input / name / "generation_best_regret.csv"))
              for ax, name in zip(axes, PANELS, strict=True)]
    handles = panels[0][0]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.978),
               ncol=4, frameon=False, fontsize=9.7, columnspacing=1.55, handlelength=1.9)
    fig.supxlabel("Generation / Codex batch index", y=0.036, fontsize=11)
    fig.supylabel("Mean Cost / DLP", x=0.023, fontsize=11)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, (_, annotations) in zip(axes, panels, strict=True):
        boxes = [annotation.get_window_extent(renderer) for annotation in annotations]
        for index, box in enumerate(boxes):
            if any(box.overlaps(other) for other in boxes[index + 1:]):
                raise ValueError("Overlapping endpoint labels")
            if not ax.bbox.contains(box.x0, box.y0) or not ax.bbox.contains(box.x1, box.y1):
                raise ValueError(f"Endpoint label outside the {ax.get_title()} panel: "
                                 f"{box.extents} outside {ax.bbox.extents}")
    fig.savefig(target, dpi=360, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
