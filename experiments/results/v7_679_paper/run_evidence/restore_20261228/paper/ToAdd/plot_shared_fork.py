"""Redraw the matched DeepSeek forks from archived population test results."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

ARCHIVE = Path(__file__).resolve().parent
FORKS = (5, 11, 15)
STYLES = {
    "human": ("DeepSeek with human expert", "#203c5b", "o"),
    "astra": ("DeepSeek with Astra expert", "#e27822", "s"),
    "evolution": ("DeepSeek without an expert", "#47ade0", "D"),
}


def read_data():
    data = {("human", 0): {}}
    data.update({(kind, g): {} for kind in ("astra", "evolution") for g in FORKS})
    with (ARCHIVE / "S-expert-identity-generation-best-cost.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["kind"], int(row["fork_generation"])
            if key not in data:
                continue
            g = int(row["generation"])
            if row["status"] != "ok" or int(row["pending_candidates"]) or g in data[key]:
                raise ValueError(f"Unsettled or duplicate record for {key} g{g}")
            data[key][g] = float(row["mean_regret_of_cost_winner"])
    main = data["human", 0]
    for (kind, start), series in data.items():
        if sorted(series) != list(range(start, max(series) + 1)) or series[start] != main[start]:
            raise ValueError(f"Invalid shared origin or discontinuous curve for {kind} g{start}")
    # The archived Cost winners also minimize mean Cost/DLP at all 69 plotted points.
    times = json.loads((ARCHIVE / "S-expert-identity-runtime.json").read_text())
    runtime = {}
    for kind in STYLES:
        name = "human" if kind == "human" else f"{kind}_g015"
        runtime[kind, 0 if kind == "human" else 15] = {
            r["generation"]: r["total_seconds"] for r in times[name]
        }
    return data, runtime


def panel(ax, data, fork=None):
    overview = fork is None
    timing = fork == 15
    main = data["human", 0]
    start = fork or 0
    def y(value):
        return value - 1 if overview else value

    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e1e7ed", lw=0.6)
    ax.tick_params(length=2.5, color="#71808b", pad=4, labelsize=9.4)
    pad = .32 if overview else (19 - start) * .036
    ax.set_xlim(start - pad, 19 + pad)
    ax.set_xticks(range(start, 20, 2 if fork == 5 else 1))
    if overview:
        ax.set_yscale("log")
        ax.set_ylim(.00171, .0136)
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylabel("Mean Cost / DLP", fontsize=11)
        ticks = [1.002, 1.003, 1.005, 1.008, 1.012]
        for g in FORKS:
            ax.axvline(g, color="#aab8c5", lw=.72, ls=(0, (3, 3)), zorder=1)
    else:
        metric = "Runtime (s)" if timing else "Regret"
        ax.set_title(f"{metric} from g{fork:03d}", pad=9)
        if timing:
            ax.set_ylim(0, .71)
            ticks = [0, .2, .4, .6]
        elif fork == 5:
            ax.set_ylim(1.0018, 1.0039)
            ticks = [1.002, 1.0025, 1.003, 1.0035]
        else:
            ax.set_ylim(1.0019, 1.00275)
            ticks = [1.002, 1.0022, 1.0024, 1.0026]
    precision = 1 if timing else (3 if overview else 4)
    ax.set_yticks([y(tick) for tick in ticks], [f"{tick:.{precision}f}" for tick in ticks])

    handles = {}
    for (kind, origin), series in data.items():
        if not overview and origin not in (0, fork):
            continue
        label, color, marker = STYLES[kind]
        gens = sorted(g for g in series if g >= start)
        vals = [y(series[g]) for g in gens]
        # Offset the same dash pattern by half a cycle for coincident paths.
        style = "-" if kind == "human" else (0 if kind == "astra" else 3.4, (2.6, 4.2))
        line, = ax.plot(gens, vals, color=color, marker=marker, markersize=3.7,
                        markeredgecolor="white", markeredgewidth=.45,
                        lw=(2.25 if kind == "human" else 2.05) if overview else 1.65,
                        ls=style, label=label, zorder=3 if kind == "human" else 4)
        handles.setdefault(kind, line)
        if origin == 15 and kind == "evolution" and series == data["astra", 15]:
            # Alternate symbols without displacing identical observations.
            line.set_markevery((0, 2))
        if origin == 15 and kind == "astra" and series == data["evolution", 15]:
            line.set_markevery((1, 2))
    for g in FORKS if overview else (fork,):
        ax.scatter(g, y(main[g]), s=40, facecolor="white", edgecolor=STYLES["human"][1],
                   linewidth=1.25, zorder=6)
    return list(handles.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ARCHIVE.parent / "figures/human-ai-shared-fork-regret.png")
    parser.add_argument("--dpi", type=int, default=360)
    args = parser.parse_args()
    data, runtime = read_data()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 13,
        "axes.titleweight": "semibold", "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#8c98a3",
    })
    fig = plt.figure(figsize=(10.8, 5.65))
    grid = fig.add_gridspec(2, 3, height_ratios=(1.19, 1), left=.087, right=.982,
                            bottom=.105, top=.902, hspace=.49, wspace=.33)
    handles = panel(fig.add_subplot(grid[0, :]), data)
    for col, fork in enumerate(FORKS):
        panel(fig.add_subplot(grid[1, col]), runtime if fork == 15 else data, fork)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, .992),
               ncol=3, frameon=False, fontsize=9.7, columnspacing=1.55, handlelength=2.6)
    fig.supxlabel("Generation", x=.535, y=.017, fontsize=11)
    fig.savefig(args.output, dpi=args.dpi, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
