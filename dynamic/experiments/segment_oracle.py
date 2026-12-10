"""Per-segment oracle: is the best population individual different in every
inter-change segment?

For each segment between two consecutive ground-truth demand changes, the
segment is treated as an independent STATIC problem (ground-truth segment
demand, initial inventory, segment length). Every population individual is
evaluated on it (presolve once + simulated), so we can ask:

1. Does the argmin (best individual) VARY across segments?
   (If yes, no single individual is optimal throughout, and deployment-time
   re-selection has headroom.)
2. How much does the clairvoyant per-segment oracle (pick the best
   individual for each segment with full knowledge of the segment's demand)
   beat any fixed individual? This is an UPPER BOUND reference for any
   online update mechanism (monitor / reselect / online evolution).

Usage:
    python -u experiments/segment_oracle.py \
        --run-dir ../static/runs/v4/deepseek-v4-pro_20260628_165110 \
        --instances hetero_100,hetero_rapid_200,mix_churn_100 --seeds 0 1

Notes:
- Individuals whose presolve exceeds --presolve-timeout are SKIPPED
  (deployment-infeasible), matching the deployment runner's rule.
- Segments are evaluated independently with initial inventory: this measures
  algorithm-regime FIT, not a chained trajectory. The oracle number is
  therefore a reference for headroom, not a directly deployable policy.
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
from src.evolve_2sevolve.deployment import (
    DeploymentConfig,
    PairSpec,
    _evaluate_candidate_on_proxy,
)
from src.evolve_2sevolve.interface import run_presolve
from src.scenarios.dynamic_instance import DynamicInstance


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Per-segment oracle analysis")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--instances", type=str, required=True)
    parser.add_argument("--instances-dir", type=Path, default=Path("data/instances"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--presolve-timeout", type=float, default=10.0)
    parser.add_argument("--pop-cap", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/results/segment_oracle"))
    return parser.parse_args(argv)


def load_population(run_dir: Path, pop_cap: int) -> list[PairSpec]:
    from src.evolve_2sevolve.experiment import load_population_from_run

    return load_population_from_run(run_dir, pop_cap)


def segment_instances(dyn: DynamicInstance):
    """Yield (seg_idx, start, end, static Instance) for each inter-change segment.

    Inventory is scaled by seg_len / T so the segment keeps the original
    instance's inventory criticality. (Using the full initial stock would make
    inventory non-binding inside a ~100-period segment: bid prices collapse to
    ~0 and every competent policy degenerates to the same greedy assignment,
    erasing all inter-individual differences.)
    """
    bounds = [0] + [int(t) for t in dyn.change_periods] + [dyn.T]
    for i in range(len(bounds) - 1):
        start, end = bounds[i], bounds[i + 1]
        lam, lam0 = dyn.demand_at(start)  # ground truth (oracle)
        seg_len = end - start
        S_seg = np.maximum(
            np.floor(dyn.initial.S * (seg_len / dyn.T)), 0
        ).astype(dyn.initial.S.dtype)
        seg_inst = dataclasses.replace(
            dyn.initial,
            lam=lam,
            lam0=lam0,
            T=seg_len,
            S=S_seg,
        )
        yield i, start, end, seg_inst


def kendall_tau(rank_a: list[int], rank_b: list[int]) -> float:
    """Kendall tau between two rankings (ranks of items, lower=better)."""
    n = len(rank_a)
    if n < 2:
        return 1.0
    concordant = discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            da = rank_a[i] - rank_a[j]
            db = rank_b[i] - rank_b[j]
            prod = da * db
            if prod > 0:
                concordant += 1
            elif prod < 0:
                discordant += 1
    denom = n * (n - 1) / 2
    return (concordant - discordant) / denom


def run_instance(
    dyn: DynamicInstance,
    population: list[PairSpec],
    seeds: list[int],
    presolve_timeout: float,
) -> dict:
    from src.scenarios.dynamic_instance import DynamicInstance as _DI

    names = [p.name for p in population]
    segments = []
    skipped_pairs: set[str] = set()

    for seg_idx, start, end, seg_inst in segment_instances(dyn):
        proxy_dyn = _DI.from_static(seg_inst)
        seg_costs: dict[str, float] = {}
        for pair in population:
            if pair.name in skipped_pairs:
                continue
            t0 = time.perf_counter()
            try:
                pr = run_presolve(
                    pair.presolve_code,
                    seg_inst,
                    max_artifact_bytes=DEFAULT_MAX_ARTIFACT_BYTES,
                )
                if time.perf_counter() - t0 > presolve_timeout:
                    raise TimeoutError(f"presolve {time.perf_counter()-t0:.1f}s > budget")
                if not pr.ok:
                    raise RuntimeError(pr.error)
                cost = _evaluate_candidate_on_proxy(pair, proxy_dyn, pr.artifact, seeds)
                seg_costs[pair.name] = cost
            except (TimeoutError, RuntimeError) as exc:
                # Permanently skip chronically slow/broken individuals.
                skipped_pairs.add(pair.name)
                print(f"    skip {pair.name} from seg {seg_idx}: {exc}", flush=True)
        if not seg_costs:
            continue
        best = min(seg_costs, key=seg_costs.get)
        order = sorted(seg_costs, key=seg_costs.get)
        ranks = {name: order.index(name) for name in seg_costs}
        segments.append(
            {
                "seg_idx": seg_idx,
                "start": start,
                "end": end,
                "costs": seg_costs,
                "best": best,
                "ranks": ranks,
            }
        )
        if seg_idx % 10 == 0:
            print(f"  seg {seg_idx}: best={best}", flush=True)

    # ---------------- aggregate ----------------
    # "single-best" = individual minimizing total cost across all segments.
    common = [n for n in names if all(n in s["costs"] for s in segments)]
    totals = {n: sum(s["costs"][n] for s in segments) for n in common}
    oracle_total = sum(min(s["costs"].values()) for s in segments)
    single_best = min(totals, key=totals.get) if totals else None

    best_seq = [s["best"] for s in segments]
    switches = sum(1 for a, b in zip(best_seq, best_seq[1:]) if a != b)
    distinct_best = sorted(set(best_seq))

    taus = []
    for a, b in zip(segments, segments[1:]):
        shared = [n for n in a["ranks"] if n in b["ranks"]]
        if len(shared) >= 2:
            taus.append(kendall_tau([a["ranks"][n] for n in shared],
                                    [b["ranks"][n] for n in shared]))

    # headroom of oracle vs each individual (relative, per segment)
    headroom = {}
    for n in common:
        gaps = [
            (s["costs"][n] - min(s["costs"].values())) / s["costs"][n]
            for s in segments
        ]
        headroom[n] = float(np.mean(gaps))

    return {
        "instance_meta": {
            "n_changes": dyn.n_changes,
            "horizon": dyn.T,
            "n_segments": len(segments),
        },
        "population": names,
        "skipped_pairs": sorted(skipped_pairs),
        "segments": segments,
        "summary": {
            "n_segments": len(segments),
            "distinct_best": distinct_best,
            "n_best_switches": switches,
            "best_switch_rate": switches / max(len(best_seq) - 1, 1),
            "mean_kendall_tau_consecutive": float(np.mean(taus)) if taus else None,
            "single_best_individual": single_best,
            "single_best_total": totals.get(single_best),
            "oracle_total": oracle_total,
            "oracle_vs_single_best": (
                (totals[single_best] - oracle_total) / totals[single_best]
                if single_best
                else None
            ),
            "totals": totals,
            "headroom_vs_oracle_mean": headroom,
            "best_counts": {n: best_seq.count(n) for n in distinct_best},
        },
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    population = load_population(args.run_dir, args.pop_cap)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for inst_name in (n.strip() for n in args.instances.split(",") if n.strip()):
        dyn = DynamicInstance.load(args.instances_dir / inst_name)
        print(f"=== {inst_name}: {dyn.n_changes} changes, "
              f"{dyn.n_changes + 1} segments ===", flush=True)
        t0 = time.time()
        result = run_instance(dyn, population, args.seeds, args.presolve_timeout)
        result["seeds"] = args.seeds
        result["run_dir"] = str(args.run_dir)
        result["elapsed_sec"] = time.time() - t0
        out = args.output_dir / f"{inst_name}.json"
        out.write_text(json.dumps(result, indent=2))
        s = result["summary"]
        print(
            f"  done in {result['elapsed_sec']:.0f}s | segments={s['n_segments']} "
            f"distinct_best={s['distinct_best']} switch_rate={s['best_switch_rate']:.2f}\n"
            f"  single_best={s['single_best_individual']} "
            f"oracle_vs_single_best={s['oracle_vs_single_best']:.4f} "
            f"tau_consecutive={s['mean_kendall_tau_consecutive']:.3f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
