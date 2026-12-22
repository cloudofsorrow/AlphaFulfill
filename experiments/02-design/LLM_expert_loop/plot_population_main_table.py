"""Draw the main-table population curves with a log axis anchored at their minimum."""
from __future__ import annotations

import argparse
import csv
import math
import os
from collections import defaultdict
from pathlib import Path

from plot_population_test_regret import NAMES, OUT

ARCHIVE = OUT.with_name("population-test-regret-main-table")


def render(output, points):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/alphafill-mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator

    curves = defaultdict(list)
    for row in points:
        curves[row["series"]].append(row)
    for curve in curves.values():
        curve.sort(key=lambda r: r["generation"])

    minimum = min(r["mean_regret"] for r in points)
    min_gap = min(r["mean_regret"] - minimum for r in points if r["mean_regret"] > minimum)
    # log(0) is off the visible scale. Show the observations equal to the
    # minimum at a dedicated boundary level below every positive gap.
    floor = min_gap * 0.64
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})

    def gap(row):
        value = row["mean_regret"] - minimum
        return value if value > 0 else floor

    def draw_curve(ax, key, first):
        rows = [r for r in curves[key] if r["generation"] >= first]
        label, color, marker = NAMES[key]
        xs = [r["generation"] for r in rows]
        ys = [gap(r) for r in rows]
        ax.plot(xs, ys, color=color, marker=marker, markersize=4.8, lw=2.0,
                markeredgewidth=.55, markeredgecolor="white", label=label, zorder=3)
        best_x = [r["generation"] for r in rows if r["mean_regret"] == minimum]
        if best_x:
            ax.scatter(best_x, [floor] * len(best_x), marker="v", color=color,
                       edgecolors="white", linewidths=.65, s=37, zorder=4)
        return ys

    def mark_result(ax, key, generation, offset, align="left"):
        row = next(r for r in curves[key] if r["generation"] == generation)
        ax.annotate(f"{row['mean_regret']:.6f}", (generation, gap(row)),
                    xytext=offset, textcoords="offset points", ha=align, va="center",
                    color=NAMES[key][1], fontsize=8.4, zorder=6)

    def format_axis(ax, first, values, label_reviews=True):
        upper = max(values) * 1.13
        lo = floor * 0.84
        ax.set_yscale("log")
        ax.set_ylim(lo, upper)
        ax.yaxis.set_major_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        for exponent in range(math.ceil(math.log10(lo)), math.floor(math.log10(upper)) + 1):
            ax.axhline(10.0**exponent, lw=.7, color="#e1e7ed", zorder=0)
        ax.set_xlim(first - .24, 19.35)
        ax.set_xticks(range(first, 20))
        for g in (5, 11, 15):
            ax.axvline(g, color="#aab8c5", lw=.85, ls=(0, (3, 3)), zorder=1)
            if label_reviews:
                ax.text(g + .12, .966, f"G{g:02d} review", transform=ax.get_xaxis_transform(),
                        color="#516071", fontsize=8, va="top")
        ax.set_ylabel("Mean Cost / DLP")

    for extended in (False, True):
        fig, ax = plt.subplots(figsize=(11.4, 7.15 if extended else 5.0))
        keys = ["deepseek_astra", "astra_deepseek"] + (["codex", "human"] if extended else [])
        title = ("Test regret by generation" if extended
                 else "Test regret with reciprocal AI experts from generation 4")
        fig.text(.127, .962, title, fontsize=17, fontweight="bold", va="top", color="#1e2a36")
        fig.text(.127, .901 if extended else .889,
                 f"Main-table Basic 081–085 · 10 paired seeds · log distance above {minimum:.6f}",
                 fontsize=9.5, color="#516071")
        first = 0 if extended else 4
        values = []
        if not extended:
            prefix = [r for r in curves["human"] if first <= r["generation"] <= 5]
            ys = [gap(r) for r in prefix]
            values.extend(ys)
            ax.plot([r["generation"] for r in prefix], ys, "--", color=NAMES["deepseek_astra"][1],
                    alpha=.65, label="Shared DeepSeek prefix", lw=1.7)
        for key in keys:
            values.extend(draw_curve(ax, key, first))
        format_axis(ax, first, values, label_reviews=not extended)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.025), ncol=2 if extended else 3,
                  fontsize=8.5, frameon=False, borderaxespad=0)
        if extended:
            ax.set_position([.127, .535, .85, .218])
            mark_result(ax, "codex", 1, (8, -1))
            focus = fig.add_axes([.127, .113, .85, .325])
            detail = [y for key in keys for y in draw_curve(focus, key, 4)]
            format_axis(focus, 4, detail)
            mark_result(focus, "codex", 7, (7, 11))
            mark_result(focus, "deepseek_astra", 18, (-4, -13), "right")
            mark_result(focus, "human", 19, (-3, 11), "right")
            mark_result(focus, "astra_deepseek", 19, (-4, 12), "right")
            focus.set_xlabel("Generation / Codex submission batch")
            focus.set_title("Detail from generation 4", loc="left", color="#516071", fontsize=10, pad=7)
        else:
            mark_result(ax, "deepseek_astra", 5, (-8, -13), "right")
            mark_result(ax, "deepseek_astra", 18, (0, 11), "center")
            mark_result(ax, "astra_deepseek", 4, (0, 11), "left")
            mark_result(ax, "astra_deepseek", 10, (0, 11), "center")
            mark_result(ax, "astra_deepseek", 19, (-5, 12), "right")
            ax.set_xlabel("Generation")
            fig.subplots_adjust(left=.127, right=.977, bottom=.15, top=.766)
        fig.text(.127, .026, "Downward triangles mark the exact minimum at the display boundary. "
                 "Review lines mark feedback after that generation.", color="#516071", fontsize=8.25)
        filename = "population_regret_four_runs.svg" if extended else "population_regret_reciprocal_experts.svg"
        fig.savefig(output / filename, metadata={"Date": None})
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ARCHIVE / "generation_best_regret.csv")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with args.input.open(newline="") as source:
        points = [
            dict(series=row["series"], generation=int(row["generation"]),
                 mean_regret=float(row["mean_regret"]))
            for row in csv.DictReader(source)
        ]
    args.output.mkdir(parents=True, exist_ok=True)
    render(args.output, points)


if __name__ == "__main__":
    main()
