#!/usr/bin/env python3
"""Per-generation fuzzy-Pareto-front progression for a v7 run (cost vs time).

One subplot per generation transition (g-1 -> g). Each subplot shows only the
fuzzy-Pareto-optimal individuals of the two populations (cost on x, dispatch
time on y, log scale): gen g-1 front as blue circles, gen g front as orange
circles, both with thin black borders and id labels. An arrow parent -> child
(colored/styled by the child's mutation origin, same ORIGIN_STYLE as
evolve_tree_viz.py) marks how new front members arose. A dashed horizontal
line marks the trivial-baseline dispatch-time floor.

Front membership uses the same fuzzy dominance rule as the engine
(BoundedChannelEoHEngine._fuzzy_dominates) over the given objectives.

Usage:
    .venv/bin/python static/scripts/evolve_pareto_front_viz.py \
        static/runs/v7/<run> --gens 15 16 17 18 \
        [--objectives cost,dispatch_time] [--tol 0.005] \
        [--floor-dispatch 0.025] [--out report/pareto_front-<run>.png]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from static.src.evolve_v7.eoh.evolution import BoundedChannelEoHEngine  # noqa: E402
from static.scripts.evolve_tree_viz import ORIGIN_STYLE, origin_style  # noqa: E402

GEN_COLOR_OLD = "#0072B2"  # gen g-1 front
GEN_COLOR_NEW = "#D55E00"  # gen g   front

GETTERS = {
    "cost": lambda ind: ind.get("cost"),
    "dispatch_time": lambda ind: ind.get("dispatch_time"),
    "presolve_time": lambda ind: ind.get("presolve_time"),
}


def load_population(run_dir: Path, gen: int) -> list[dict]:
    """End-of-generation population ids from the consistency record."""
    path = run_dir / "consistency" / f"gen_{gen:03d}.json"
    records = json.loads(path.read_text(encoding="utf-8"))["records"]
    out = []
    for rec in records:
        iid = int(rec["individual_id"])
        sub = run_dir / "individuals" / f"{iid:05d}"
        if not sub.is_dir():
            continue
        meta = json.loads((sub / "result.json").read_text(encoding="utf-8"))
        res = meta.get("result") or {}
        out.append(
            {
                "id": iid,
                "cost": res.get("cost_real"),
                "dispatch_time": res.get("dispatch_time_sec"),
                "presolve_time": res.get("presolve_time_sec"),
                "origin": meta.get("origin", ""),
                "parents": meta.get("parent_ids") or [],
            }
        )
    return out


def fuzzy_front(pop: list[dict], objectives: list[str], tol: float) -> list[dict]:
    dom = BoundedChannelEoHEngine._fuzzy_dominates
    vecs = {}
    for ind in pop:
        vec = []
        for name in objectives:
            v = GETTERS[name](ind)
            vec.append(float("inf") if v is None else float(v))
        vecs[ind["id"]] = vec
    return [
        ind
        for ind in pop
        if math.isfinite(vecs[ind["id"]][0])
        and not any(
            other["id"] != ind["id"] and dom(vecs[other["id"]], vecs[ind["id"]], tol)
            for other in pop
        )
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--gens", type=int, nargs="+", required=True,
                        help="generations to compare; consecutive pairs form panels")
    parser.add_argument("--objectives", type=str, default="cost,dispatch_time",
                        help="comma-separated fuzzy-dominance objectives")
    parser.add_argument("--tol", type=float, default=0.005)
    parser.add_argument("--floor-dispatch", type=float, default=None,
                        help="trivial-baseline dispatch seconds (horizontal floor line)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    objectives = [s.strip() for s in args.objectives.split(",") if s.strip()]
    unknown = set(objectives) - set(GETTERS)
    if unknown:
        parser.error(f"unknown objectives: {sorted(unknown)}")

    gens = args.gens
    pops = {g: load_population(args.run_dir, g) for g in gens}
    fronts = {g: fuzzy_front(pops[g], objectives, args.tol) for g in gens}
    for g in gens:
        print(f"gen {g}: pop={len(pops[g])} front={len(fronts[g])} "
              f"ids={[i['id'] for i in fronts[g]]}")

    transitions = list(zip(gens[:-1], gens[1:]))
    n = len(transitions)
    fig, axes = plt.subplots(1, n, figsize=(6.4 * n, 5.6), sharex=True, sharey=True)
    if n == 1:
        axes = [axes]

    for ax, (g0, g1) in zip(axes, transitions):
        old_front = fronts[g0]
        new_front = fronts[g1]
        old_by_id = {i["id"]: i for i in pops[g0]}

        # mutation edges first (under the markers)
        for child in new_front:
            for pid in child["parents"]:
                parent = old_by_id.get(pid)
                if parent is None or parent["cost"] is None:
                    continue
                if not (math.isfinite(parent["cost"]) and math.isfinite(child["cost"])):
                    continue
                if parent["dispatch_time"] is None or child["dispatch_time"] is None:
                    continue
                st = origin_style(child["origin"])
                ax.annotate(
                    "",
                    xy=(child["cost"], child["dispatch_time"]),
                    xytext=(parent["cost"], parent["dispatch_time"]),
                    arrowprops=dict(
                        arrowstyle="-|>", color=st["color"], ls=st["ls"],
                        lw=1.6, alpha=0.85, shrinkA=10, shrinkB=10,
                    ),
                    zorder=2,
                )

        for front, color, z in ((old_front, GEN_COLOR_OLD, 3), (new_front, GEN_COLOR_NEW, 4)):
            pts = [i for i in front if i["dispatch_time"] is not None and math.isfinite(i["cost"])]
            ax.scatter(
                [i["cost"] for i in pts],
                [i["dispatch_time"] for i in pts],
                s=130, facecolor=color, edgecolor="black", linewidths=0.8,
                alpha=0.85 if z == 4 else 0.55, zorder=z,
            )
            for i in pts:
                ax.annotate(
                    str(i["id"]), (i["cost"], i["dispatch_time"]),
                    textcoords="offset points", xytext=(7, 5), fontsize=8.5, zorder=5,
                )

        if args.floor_dispatch:
            ax.axhline(args.floor_dispatch, color="#555555", ls=":", lw=1.0, zorder=1)
            ax.text(ax.get_xlim()[0], args.floor_dispatch * 1.05, "baseline floor",
                    fontsize=8, color="#555555")

        ax.set_yscale("log")
        ax.set_title(f"gen {g0} → {g1}", fontsize=12)
        ax.set_xlabel("train cost (basic_001-020, seed 111)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("dispatch time / order (s, log)")

    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=GEN_COLOR_OLD,
               markeredgecolor="black", markersize=9, alpha=0.55, label="gen g-1 front"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=GEN_COLOR_NEW,
               markeredgecolor="black", markersize=9, label="gen g front"),
    ]
    seen = set()
    for g in gens[1:]:
        for ind in fronts[g]:
            st = origin_style(ind["origin"])
            if st["label"] in seen:
                continue
            seen.add(st["label"])
            legend.append(Line2D([0], [1], color=st["color"], ls=st["ls"], lw=1.6,
                                 label=st["label"]))
    if args.floor_dispatch:
        legend.append(Line2D([0], [1], color="#555555", ls=":", lw=1.0,
                             label="baseline dispatch floor"))
    fig.legend(handles=legend, loc="upper right", fontsize=9, framealpha=0.9)
    fig.suptitle(
        f"fuzzy Pareto front progression (tol={args.tol}) — {args.run_dir.name}",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 0.97, 0.94))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
