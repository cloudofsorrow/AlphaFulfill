"""E5: L1* (clairvoyant re-presolve) vs L1 vs L0 — full-horizon paired evaluation.

Question: how much of the remaining gap above L1 is due to IMPERFECT
INFORMATION (estimated demand, fixed schedule) vs the value that L1 already
captures? L1* is the clairvoyant upper bound of "re-presolve only": at every
ground-truth change point it re-runs the SAME individual's presolve on the
TRUE post-change demand (remaining horizon + current inventory). Comparing

    L1* - L1  =  information value (true vs estimated demand)
               + timing value (change-point aligned vs fixed 200-period)
    L1  - L0  =  what periodic estimated re-presolve already captures
    L1* - L0  =  total headroom of the re-presolve layer (no re-selection)

Pairing: the stock simulator seeds the arrival stream per epoch, so different
segmentations would see different order streams. To make the comparison
exactly paired across modes with DIFFERENT update schedules, this script
simulates PERIOD BY PERIOD with the period seed derived from (base_seed, t)
only — the arrival at period t is then identical for every mode regardless of
where each mode's update boundaries fall.

Usage:
    python -u experiments/clairvoyant_represolve.py \
        --run-dir ../static/runs/v4/deepseek-v4-pro_20260628_165110 \
        --instances hetero_100,hetero_region_100,hetero_mix_100 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evolve_2sevolve.artifacts import DEFAULT_MAX_ARTIFACT_BYTES
from src.evolve_2sevolve.interface import (
    make_dynamic_dispatcher_with_artifacts,
    run_presolve,
)
from src.scenarios.dynamic_instance import DynamicInstance
from src.base_algorithm.jasin_sinha.simulator import simulate_epoch

SEED_STRIDE = 1_000_003


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="L1* clairvoyant re-presolve upper bound")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--instances", type=str, required=True)
    parser.add_argument("--instances-dir", type=Path, default=Path("data/instances"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--modes", type=str, default="L0,L1,L1*",
                        help="comma-separated subset of L0,L1,L1*,L1*fa")
    parser.add_argument("--segment-len", type=int, default=200)
    parser.add_argument("--pop-cap", type=int, default=10)
    parser.add_argument("--individual", type=str, default=None,
                        help="population member name (e.g. ind344); default = static rank-1")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("experiments/results/clairvoyant_represolve"))
    return parser.parse_args(argv)


def period_seed(base_seed: int, t: int) -> int:
    """Arrival/dispatch seed for period t: identical across modes (paired)."""
    return (base_seed * SEED_STRIDE + t) % (2**31 - 1)


def run_mode(
    mode: str,
    dyn: DynamicInstance,
    presolve_code: str,
    dispatch_code: str,
    seed: int,
    segment_len: int,
) -> dict:
    """One full-horizon paired run of L0 / L1 / L1* with per-period seeding.

    - L0 : presolve once at t=0 on the (estimated-demand) InstanceView;
    - L1 : presolve at t = 0, segment_len, 2*segment_len, ... on the
           remaining-horizon InstanceView (estimated demand) — same as
           deployment.py's represolve mode;
    - L1*: presolve at t = 0 and at every ground-truth change point on a
           CLAIRVOYANT static instance (true post-change lam/lam0,
           remaining horizon, current inventory);
    - L1*fa: like L1*, but the presolve demand input is the TRUE FUTURE
           AVERAGE over the remaining horizon (mean of demand_at(s) for
           s >= t) instead of the instantaneous current regime. This is the
           strongest information a represolve-style policy could ever use:
           it matches the planning target D_exp = lam * T_remaining exactly.
    """
    T = dyn.T
    arrivals: list[tuple[int, int, int]] = []
    wrapper = make_dynamic_dispatcher_with_artifacts(
        dispatch_code, dyn, {}, epoch=segment_len, observed_arrivals=arrivals
    )

    if mode == "L0":
        update_points = {0}
    elif mode == "L1":
        update_points = set(range(0, T, segment_len))
    elif mode in ("L1*", "L1*fa"):
        update_points = {0} | {int(t) for t in dyn.change_periods}
    else:
        raise ValueError(mode)

    # Pre-compute the true future-average demand for L1*fa.
    future_lam: dict[int, tuple[np.ndarray, float]] = {}
    if mode == "L1*fa":
        lams = np.array([dyn.demand_at(t)[0] for t in range(T)])  # (T, Q, J)
        lam0s = np.array([dyn.demand_at(t)[1] for t in range(T)])
        cum = np.cumsum(lams[::-1], axis=0)[::-1]  # cum[i] = sum_{s>=i} lam(s)
        cum0 = np.cumsum(lam0s[::-1])[::-1]
        for t in update_points:
            n = T - t
            future_lam[t] = (cum[t] / n, float(cum0[t] / n))

    S = dyn.initial.S.copy()
    artifact = None
    total_cost = 0.0
    n_arrivals = 0
    n_fictitious = 0
    n_presolve = 0
    presolve_time = 0.0
    period_costs: list[float] = []

    for t in range(T):
        if t in update_points:
            t0 = time.perf_counter()
            if mode in ("L1*", "L1*fa"):
                if mode == "L1*fa":
                    lam_t, lam0_t = future_lam[t]  # true future average
                else:
                    lam_t, lam0_t = dyn.demand_at(t)  # current regime (clairvoyant)
                cv_inst = dataclasses.replace(
                    dyn.initial, lam=lam_t, lam0=lam0_t, T=T - t, S=S.copy()
                )
                pr = run_presolve(
                    presolve_code, cv_inst, max_artifact_bytes=DEFAULT_MAX_ARTIFACT_BYTES
                )
            else:
                view = dyn.view(t, S.copy(), arrivals)
                pr = run_presolve(
                    presolve_code,
                    view.remaining_view(),
                    max_artifact_bytes=DEFAULT_MAX_ARTIFACT_BYTES,
                )
            presolve_time += time.perf_counter() - t0
            n_presolve += 1
            if not pr.ok:
                raise RuntimeError(f"{mode} presolve failed at t={t}: {pr.error}")
            artifact = pr.artifact

        res, S = simulate_epoch(
            dyn,
            wrapper,
            artifact,
            epoch_start=t,
            epoch_end=t + 1,
            S_start=S,
            epoch_index=t,
            seed=period_seed(seed, t),
            policy_name=f"{mode}_t{t}",
            observed_arrivals=arrivals,
        )
        total_cost += res.total_cost
        n_arrivals += res.n_arrivals
        n_fictitious += res.n_fictitious_units
        period_costs.append(res.total_cost)

    return {
        "mode": mode,
        "seed": seed,
        "total_cost": total_cost,
        "n_arrivals": n_arrivals,
        "n_fictitious_units": n_fictitious,
        "n_presolve": n_presolve,
        "presolve_time_sec": presolve_time,
        "period_costs": period_costs,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from src.evolve_2sevolve.experiment import load_population_from_run

    population = load_population_from_run(args.run_dir, args.pop_cap)
    if args.individual:
        pair = next(p for p in population if p.name == args.individual)
    else:
        pair = population[0]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    print(f"deploying {pair.name} (static rank-1), modes={modes}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for inst_name in (n.strip() for n in args.instances.split(",") if n.strip()):
        dyn = DynamicInstance.load(args.instances_dir / inst_name)
        print(f"=== {inst_name}: T={dyn.T}, {dyn.n_changes} changes ===", flush=True)
        t_start = time.time()
        runs: dict[str, dict[int, dict]] = {m: {} for m in modes}
        for mode in modes:
            for seed in args.seeds:
                t0 = time.time()
                r = run_mode(mode, dyn, pair.presolve_code, pair.dispatch_code,
                             seed, args.segment_len)
                runs[mode][seed] = r
                print(f"  {mode:3s} seed={seed}: cost={r['total_cost']:.1f} "
                      f"({time.time()-t0:.0f}s, {r['n_presolve']} presolves)",
                      flush=True)

        def mean_cost(mode: str) -> float:
            return float(np.mean([runs[mode][s]["total_cost"] for s in args.seeds]))

        summary: dict = {
            "costs": {m: mean_cost(m) for m in modes},
            "n_changes": dyn.n_changes,
            "horizon": dyn.T,
            "seeds": args.seeds,
            "individual": pair.name,
            "elapsed_sec": time.time() - t_start,
        }
        # paired deltas per seed (only when the three standard modes ran)
        if all(m in runs for m in ("L0", "L1", "L1*")):
            deltas = {}
            for seed in args.seeds:
                c0 = runs["L0"][seed]["total_cost"]
                c1 = runs["L1"][seed]["total_cost"]
                cs = runs["L1*"][seed]["total_cost"]
                deltas[str(seed)] = {
                    "L1_vs_L0_pct": (c0 - c1) / c0 * 100,
                    "L1star_vs_L0_pct": (c0 - cs) / c0 * 100,
                    "L1star_vs_L1_pct": (c1 - cs) / c1 * 100,
                }
            summary["per_seed_deltas"] = deltas
            summary["mean_L1_vs_L0_pct"] = float(np.mean([d["L1_vs_L0_pct"] for d in deltas.values()]))
            summary["mean_L1star_vs_L0_pct"] = float(np.mean([d["L1star_vs_L0_pct"] for d in deltas.values()]))
            summary["mean_L1star_vs_L1_pct"] = float(np.mean([d["L1star_vs_L1_pct"] for d in deltas.values()]))
        out = args.output_dir / f"{inst_name}.json"
        if out.exists() and not all(m in runs for m in ("L0", "L1", "L1*")):
            # merge extra modes into an existing full-run file
            old = json.loads(out.read_text())
            old["runs"].update(runs)
            for m in modes:
                old["summary"]["costs"][m] = mean_cost(m)
            out.write_text(json.dumps(old, indent=2))
        else:
            out.write_text(json.dumps({"summary": summary, "runs": runs}, indent=2))
        print("  -> " + " | ".join(f"{m}: {mean_cost(m):.1f}" for m in modes),
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
