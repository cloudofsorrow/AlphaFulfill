"""Paired DPFC sensitivity study on a preselected base and change seed."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dynamic"))

from experiment_store import ManagedRun, RunLock, atomic_json, capture_console, sha256, snapshot_panel
from src.evolve_2sevolve.adaptation_runner import AdaptationConfig, run_adaptation
from src.evolve_2sevolve.algorithm_adapters import resolve_algorithm
from src.scenarios.benchmark import benchmark_recipe, build_benchmark_instance, trajectory_fingerprint
from src.scenarios.dynamic_instance import DynamicInstance
from static.src.scenarios.jasin_sinha import Instance


def demand_diagnostics(dyn):
    times = np.r_[0, dyn.change_periods]
    durations = np.diff(np.r_[times, dyn.T])
    lams = np.array([dyn.demand_at(int(t))[0] for t in times])
    mass = lams.sum(axis=(1, 2))
    region = lams.sum(axis=1) / mass[:, None]
    p0 = dyn.initial.lam.sum(axis=0) / dyn.initial.lam.sum()
    w0 = np.divide(dyn.initial.lam, dyn.initial.lam.sum(axis=0),
                   out=np.zeros_like(dyn.initial.lam), where=dyn.initial.lam.sum(axis=0) > 0)
    conditional = np.divide(lams, lams.sum(axis=1)[:, None, :],
                            out=np.zeros_like(lams), where=lams.sum(axis=1)[:, None, :] > 0)
    region_tv = np.abs(region - p0).sum(axis=1) / 2
    mix_tv = (np.abs(conditional - w0).sum(axis=1) * p0).sum(axis=1) / 2
    joint_tv = (np.abs(lams - dyn.initial.lam).sum(axis=(1, 2))
                + np.abs(mass - dyn.initial.lam.sum())) / 2
    expected_counts = np.einsum("t,tqr->qr", durations, lams)
    expected_items = np.zeros(dyn.initial.n_items)
    for q, items in enumerate(dyn.initial.order_types):
        expected_items[list(items)] += expected_counts[q].sum()
    stock = dyn.initial.S[1:].sum(axis=0)
    raw_mass = np.r_[dyn.initial.lam.sum(),
                    (dyn.initial.lam[None] * dyn.city_scale[:, None, None] * dyn.mix_shift).sum(axis=(1, 2))]
    return {
        "horizon": dyn.T, "n_events": dyn.meta.get("n_events", 0),
        "n_coefficient_knots": dyn.n_changes,
        "mass_min": float(mass.min()), "mass_max": float(mass.max()),
        "expected_orders": float(durations @ mass),
        "clip_periods": int(durations[raw_mass > .99 + 1e-12].sum()),
        "max_region_tv": float(region_tv.max()), "max_mix_tv": float(mix_tv.max()),
        "mean_joint_tv": float(durations @ joint_tv / dyn.T),
        "expected_item_units": expected_items.tolist(), "initial_item_stock": stock.tolist(),
        "aggregate_stock_to_expected_units": float(stock.sum() / expected_items.sum()),
        "expected_item_shortage_fraction": float(np.maximum(expected_items - stock, 0).sum() / expected_items.sum()),
        "trajectory_sha256": trajectory_fingerprint(dyn),
        "trace": {"period": times.tolist(), "mass": mass.tolist(),
                  "region_tv": region_tv.tolist(), "mix_tv": mix_tv.tolist()},
    }


def summarize_runs(runs):
    out = {}
    for mode, cells in runs.items():
        units = sum(c["n_units"] for c in cells)
        arrivals = sum(c["n_arrivals"] for c in cells)
        out[mode] = {
            "cost_mean": float(np.mean([c["total_cost"] for c in cells])),
            "cost_per_order": sum(c["total_cost"] for c in cells) / arrivals,
            "arrivals_mean": arrivals / len(cells),
            "fictitious_unit_rate": sum(c["n_fictitious_units"] for c in cells) / units,
            "split_order_rate": sum(c["n_split_orders"] for c in cells) / arrivals,
            "failed_updates": sum(not u["ok"] for c in cells for u in c["updates"]),
        }
    gains = np.array([(f["total_cost"] - r["total_cost"]) / f["total_cost"]
                      for f, r in zip(runs["frozen"], runs["represolve"])])
    out["paired_represolve_gain"] = {"mean": float(gains.mean()), "min": float(gains.min()),
                                    "max": float(gains.max()), "per_seed": gains.tolist()}
    return out


def plot_report(report, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
    colors = {1.5: "#6d8791", 2.0: "#2874a6", 3.0: "#cc5533"}
    for col, frequency in enumerate(("few", "many")):
        for factor in (1.5, 2.0, 3.0):
            case = report["cases"][f"{frequency}_factor_{factor:g}"]
            trace = case["demand"]["trace"]
            times = [*trace["period"], report["horizon"]]
            axes[0, col].step(times, [*trace["mass"], trace["mass"][-1]], where="post",
                              label=f"factor {factor:g}", color=colors[factor])
            frozen = np.array([r["segment_costs"] for r in case["runs"]["frozen"]])
            reopt = np.array([r["segment_costs"] for r in case["runs"]["represolve"]])
            curve = (frozen - reopt).mean(axis=0).cumsum()
            end_times = np.minimum(np.arange(1, len(curve) + 1) * report["segment_len"], report["horizon"])
            axes[2, col].plot(np.r_[0, end_times], np.r_[0, curve], color=colors[factor], label=f"factor {factor:g}")
        trace = report["cases"][f"{frequency}_factor_3"]["demand"]["trace"]
        for metric, label in (("region_tv", "region shares"), ("mix_tv", "order mix")):
            axes[1, col].step([*trace["period"], report["horizon"]],
                              [*trace[metric], trace[metric][-1]], where="post", label=label)
        static = report["cases"]["static"]["runs"]
        gap = (np.array([r["segment_costs"] for r in static["frozen"]])
               - np.array([r["segment_costs"] for r in static["represolve"]])).mean(axis=0).cumsum()
        axes[2, col].plot(np.r_[0, end_times], np.r_[0, gap], "--", color="gray", label="static control")
        axes[0, col].set_title(f"{frequency}: {'6' if frequency == 'few' else '18'} mixed events")
        axes[0, col].set_ylabel("Arrival probability")
        axes[1, col].set_ylabel("TV from initial (factor 3)")
        axes[2, col].set_ylabel("Cumulative frozen - reopt cost")
        axes[2, col].set_xlabel("Atomic period")
        for ax in axes[:, col]:
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
    fig.suptitle(f"DPFC amplitude sensitivity: {report['base_name']}, change seed {report['change_seed']}\n"
                 f"Costs averaged over order seeds {report['order_seeds']}; update every {report['segment_len']} periods")
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(out / "amplitude_comparison.png", dpi=180)
    fig.savefig(out / "amplitude_comparison.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "static/data/instances/basic_set/basic_081")
    parser.add_argument("--change-seed", type=int, default=0)
    parser.add_argument("--order-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--segment-len", type=int, default=500)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.order_seeds)) != len(args.order_seeds) or min(args.order_seeds) < 0:
        parser.error("order seeds must be unique and nonnegative")
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("output directory must be new or empty")
    with RunLock(out):
        store = ManagedRun(out)
        store.initialize(vars(args), kind="dynamic_amplitude_sensitivity")
        store.start(vars(args))
        try:
            with capture_console(store.attempt / "console.log"):
                panel = snapshot_panel(args.base.parent, out / "inputs/static_bases", names={args.base.name})
                atomic_json(out / "inputs.json", {"panels": {"static_bases": panel},
                            "recipe": benchmark_recipe(), "diagnostic_factors": [1.5, 2.0, 3.0]}, exclusive=True)
                store.events.append("inputs_snapshotted", sha256=sha256(out / "inputs.json"), panels={"static_bases": panel})
                base = Instance.load(out / "inputs/static_bases" / args.base.name)
                report = {"base_name": args.base.name, "change_seed": args.change_seed,
                          "order_seeds": args.order_seeds, "horizon": base.T,
                          "segment_len": args.segment_len, "estimate_window": 1000,
                          "estimator": "blend", "prior_strength": 50, "solver_threads": 1,
                          "presolve_timeout": 10, "recipe": benchmark_recipe(), "cases": {}}
                cases = [("static", DynamicInstance.from_static(base))]
                for frequency in ("few", "many"):
                    for factor in (1.5, 2.0, 3.0):
                        cases.append((f"{frequency}_factor_{factor:g}", build_benchmark_instance(
                            base, tier=f"large_{frequency}", change_seed=args.change_seed, amplitude_factor=factor)))
                spec = resolve_algorithm("base:dpfc")
                for name, dyn in cases:
                    case = {"demand": demand_diagnostics(dyn), "events": dyn.meta.get("events", []), "runs": {}}
                    for mode in ("frozen", "represolve"):
                        config = AdaptationConfig(mode=mode, segment_len=args.segment_len,
                            estimator="blend", solver_threads=1, arrival_stream="continuous")
                        case["runs"][mode] = []
                        for seed in args.order_seeds:
                            result = run_adaptation(dyn, spec, config, seed=seed)
                            case["runs"][mode].append(asdict(result))
                            print(f"{name} {mode} seed={seed}: cost={result.total_cost:.2f}", flush=True)
                    case["summary"] = summarize_runs(case["runs"])
                    report["cases"][name] = case
                    atomic_json(out / "report.json", report)
                plot_report(report, out)
            store.finish("completed")
        except BaseException as exc:
            store.finish("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
            raise


if __name__ == "__main__":
    main()
