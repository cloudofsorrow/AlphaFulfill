"""Deploy static-track algorithms on dynamic instances (adaptation experiment).

Two deployment modes, both served by one loop:

- ``frozen``: prepare once at t=0 on the initial view; the algorithm never
  recomputes anything while the demand regime drifts.
- ``represolve``: re-run the algorithm's offline step at every segment
  boundary on the latest view (current inventory + padded-window demand
  estimate + remaining horizon), swapping in the fresh dispatcher.

Algorithm code is never modified — the only dynamic-specific ingredient is
*when* the offline step runs and *which sub-problem view* it sees (see
``algorithm_adapters.prepare_on_view``).

All runs on the same instance share the same arrival streams: per-segment
seeds are derived from ``default_rng(seed)`` exactly like
``deployment.run_deployment``, and the simulator splits arrival vs decision
rng, so cross-mode / cross-algorithm comparisons are paired.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Iterable
from typing import Any

import numpy as np

from src.base_algorithm.jasin_sinha.simulator import simulate_epoch
from src.evolve_2sevolve.algorithm_adapters import (
    AlgorithmSpec,
    PreparedAlgorithm,
    as_dynamic_dispatch,
    prepare_on_view,
)
from src.evolve_2sevolve.deployment import _time_limit
from src.evolve_2sevolve.experiment import (
    _paired_stats,
    infer_n_update_points,
    load_instances,
    resolve_segment_len,
)
from src.scenarios.dynamic_instance import DynamicInstance

FROZEN = "frozen"
REPRESOLVE = "represolve"
ADAPTATION_MODES = (FROZEN, REPRESOLVE)


@dataclass
class AdaptationConfig:
    mode: str
    segment_len: int
    estimate_window: int | None = 1000
    estimator: str = "window"
    prior_strength: float = 50.0
    presolve_timeout: float = 10.0
    presolve_max_failures: int = 2
    solver_threads: int = 0
    output_flag: int = 0
    arrival_stream: str = "segmented"


@dataclass
class AdaptationResult:
    algo_id: str
    mode: str
    seed: int
    total_cost: float
    segment_costs: list[float]
    n_arrivals: int
    n_units: int
    n_boxes: int
    n_split_orders: int
    n_fictitious_units: int
    updates: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


def run_adaptation(
    dyn_inst: DynamicInstance,
    spec: AlgorithmSpec,
    config: AdaptationConfig,
    *,
    seed: int,
) -> AdaptationResult:
    """Deploy ``spec`` on ``dyn_inst`` under ``config.mode`` for one seed."""
    if config.mode not in ADAPTATION_MODES:
        raise ValueError(f"unknown adaptation mode {config.mode!r}")
    if config.segment_len < 1:
        raise ValueError("segment_len must be positive")
    if config.arrival_stream not in ("segmented", "continuous"):
        raise ValueError("arrival_stream must be segmented or continuous")

    T = dyn_inst.T
    S = dyn_inst.initial.S.copy()
    arrivals: list[tuple[int, int, int]] = []

    rng = np.random.default_rng(seed)
    segment_starts = list(range(0, T, config.segment_len))
    segment_seeds = [int(rng.integers(0, 2**31)) for _ in segment_starts]
    arrival_rng = np.random.default_rng(seed) if config.arrival_stream == "continuous" else None
    dispatch_rng = (
        np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
        if config.arrival_stream == "continuous" else None
    )

    prepared: PreparedAlgorithm | None = None
    n_failures = 0
    updates: list[dict[str, Any]] = []

    total_cost = 0.0
    segment_costs: list[float] = []
    n_arrivals = 0
    n_units = 0
    n_boxes = 0
    n_split = 0
    n_fictitious = 0

    for k, seg_start in enumerate(segment_starts):
        seg_end = min(seg_start + config.segment_len, T)

        need_prepare = prepared is None or (
            config.mode == REPRESOLVE and n_failures < config.presolve_max_failures
        )
        if need_prepare:
            view = dyn_inst.view(
                seg_start,
                S,
                arrivals,
                estimate_window=config.estimate_window,
                estimator=config.estimator,
                prior_strength=config.prior_strength,
            ).remaining_view()
            try:
                with _time_limit(config.presolve_timeout):
                    prepared = prepare_on_view(
                        spec,
                        view,
                        t0=seg_start,
                        solver_threads=config.solver_threads,
                        output_flag=config.output_flag,
                    )
                updates.append(
                    {
                        "t0": seg_start,
                        "ok": True,
                        "offline_sec": prepared.offline_sec,
                        "T_sub": prepared.T_sub,
                        **prepared.info,
                    }
                )
                n_failures = 0
            except Exception as exc:  # algorithm code is untrusted
                updates.append({"t0": seg_start, "ok": False, "error": str(exc)})
                if prepared is None:
                    raise
                n_failures += 1  # keep the previous prepared dispatcher

        seg_result, S = simulate_epoch(
            dyn_inst,
            as_dynamic_dispatch(prepared),
            None,
            epoch_start=seg_start,
            epoch_end=seg_end,
            S_start=S,
            epoch_index=k,
            seed=segment_seeds[k],
            policy_name=f"{spec.algo_id}:{config.mode}",
            observed_arrivals=arrivals,
            arrival_rng=arrival_rng,
            dispatch_rng=dispatch_rng,
        )
        total_cost += seg_result.total_cost
        segment_costs.append(seg_result.total_cost)
        n_arrivals += seg_result.n_arrivals
        n_units += seg_result.n_units
        n_boxes += seg_result.n_boxes
        n_split += seg_result.n_split_orders
        n_fictitious += seg_result.n_fictitious_units

    return AdaptationResult(
        algo_id=spec.algo_id,
        mode=config.mode,
        seed=seed,
        total_cost=total_cost,
        segment_costs=segment_costs,
        n_arrivals=n_arrivals,
        n_units=n_units,
        n_boxes=n_boxes,
        n_split_orders=n_split,
        n_fictitious_units=n_fictitious,
        updates=updates,
    )


# ---------------------------------------------------------------------------
# Experiment orchestration + report
# ---------------------------------------------------------------------------


def run_adaptation_experiment(
    instances_dir: Path,
    *,
    instances: str | None = None,
    algorithms: list[str] | None = None,
    modes: list[str] | None = None,
    seeds: list[int] | None = None,
    segment_len: int | None = None,
    n_update_points: int | None = None,
    estimate_window: int | None = 1000,
    estimator: str = "window",
    prior_strength: float = 50.0,
    presolve_timeout: float = 10.0,
    presolve_max_failures: int = 2,
    solver_threads: int = 0,
    output_dir: Path | None = None,
    instance_stream: Iterable[tuple[str, DynamicInstance]] | None = None,
    arrival_stream: str = "segmented",
) -> dict:
    """Run every (algorithm, mode, instance, seed) cell and build a report.

    Improvement is computed per algorithm as represolve vs frozen, paired on
    (instance, seed). Cross-algorithm comparison uses ``costs`` directly.
    """
    from src.evolve_2sevolve.algorithm_adapters import ALGORITHM_REGISTRY, resolve_algorithm

    modes = modes or [FROZEN, REPRESOLVE]
    for mode in modes:
        if mode not in ADAPTATION_MODES:
            raise ValueError(f"unknown mode {mode!r}; choose from {ADAPTATION_MODES}")
    if not algorithms:
        raise ValueError("algorithms must be explicit; no historical V7 run is bundled")
    specs = [resolve_algorithm(a) for a in algorithms]
    insts = load_instances(Path(instances_dir), instances) if instance_stream is None else instance_stream
    if len({s.algo_id for s in specs}) != len(specs):
        raise ValueError("algorithm IDs must be unique (individual directories must have distinct names)")

    if segment_len is None and n_update_points is None:
        if instance_stream is None:
            n_update_points = infer_n_update_points(Path(instances_dir), instances)
        else:
            segment_len = 500

    # costs[algo][mode][inst][seed]
    costs: dict[str, dict[str, dict[str, dict[int, float]]]] = {}
    seg_costs: dict[str, dict[str, dict[str, list[float]]]] = {}
    all_updates: dict[str, dict[str, dict[str, dict[int, list]]]] = {}
    # metrics[algo][mode][inst][seed] = fulfillment counters for one run
    metrics: dict[str, dict[str, dict[str, dict[int, dict[str, float]]]]] = {}
    errors: list[dict[str, Any]] = []
    resolved_segment_lens: dict[str, int] = {}
    inst_names: list[str] = []
    instance_records: dict[str, dict] = {}
    benchmark_reference: dict = {}

    for name, dyn in insts:
        if name in resolved_segment_lens:
            raise ValueError(f"duplicate instance name: {name}")
        inst_names.append(name)
        if "benchmark_tier" in dyn.meta:
            from src.scenarios.benchmark import instance_record
            instance_records[name] = instance_record(name, dyn)
        seg_len = resolve_segment_len(dyn, segment_len, n_update_points)
        resolved_segment_lens[name] = seg_len
        run_seeds = list(seeds) if seeds is not None else [
            dyn.meta["seed_order"] if dyn.meta.get("seed_order") is not None else 101
        ]
        if not run_seeds or len(set(run_seeds)) != len(run_seeds) or any(s < 0 for s in run_seeds):
            raise ValueError("order seeds must be nonempty, unique and nonnegative")
        if name in instance_records and not (
            any(spec.algo_id == "myopic_js" for spec in specs) and FROZEN in modes
        ):
            reference = ALGORITHM_REGISTRY()["myopic_js"]
            reference_config = AdaptationConfig(mode=FROZEN, segment_len=seg_len,
                                                arrival_stream=arrival_stream)
            benchmark_reference[name] = {
                seed: run_adaptation(dyn, reference, reference_config, seed=seed).total_cost
                for seed in run_seeds
            }
        for spec in specs:
            for mode in modes:
                config = AdaptationConfig(
                    mode=mode,
                    segment_len=seg_len,
                    estimate_window=estimate_window,
                    estimator=estimator,
                    prior_strength=prior_strength,
                    presolve_timeout=presolve_timeout,
                    presolve_max_failures=presolve_max_failures,
                    solver_threads=solver_threads,
                    arrival_stream=arrival_stream,
                )
                for seed in run_seeds:
                    t_start = time.perf_counter()
                    try:
                        res = run_adaptation(dyn, spec, config, seed=seed)
                        cost = res.total_cost
                        scosts = res.segment_costs
                        updates = res.updates
                        cell_metrics = {
                            "cost": res.total_cost,
                            "arrivals": res.n_arrivals,
                            "units": res.n_units,
                            "boxes": res.n_boxes,
                            "split_orders": res.n_split_orders,
                            "fictitious_units": res.n_fictitious_units,
                            "offline_sec_total": sum(
                                u.get("offline_sec", 0.0)
                                for u in res.updates
                                if u.get("ok")
                            ),
                        }
                    except Exception as exc:  # one bad cell must not kill the sweep
                        cost = float("inf")
                        scosts = []
                        updates = []
                        cell_metrics = None
                        errors.append(
                            {
                                "algorithm": spec.algo_id,
                                "mode": mode,
                                "instance": name,
                                "seed": seed,
                                "error": str(exc),
                            }
                        )
                    elapsed = time.perf_counter() - t_start
                    costs.setdefault(spec.algo_id, {}).setdefault(mode, {}).setdefault(
                        name, {}
                    )[seed] = cost
                    seg_costs.setdefault(spec.algo_id, {}).setdefault(mode, {}).setdefault(
                        name, []
                    ).append(scosts)
                    all_updates.setdefault(spec.algo_id, {}).setdefault(
                        mode, {}
                    ).setdefault(name, {})[seed] = updates
                    metrics.setdefault(spec.algo_id, {}).setdefault(mode, {}).setdefault(
                        name, {}
                    )[seed] = cell_metrics
                    status = f"{cost:,.1f}" if np.isfinite(cost) else "FAILED"
                    print(
                        f"[{name}] {spec.algo_id:<14s} {mode:<10s} seed={seed} "
                        f"cost={status} ({elapsed:.1f}s)",
                        flush=True,
                    )

    # Average segment curves over seeds (equal-length runs only).
    segment_costs_avg: dict[str, dict[str, dict[str, list[float]]]] = {}
    for algo, by_mode in seg_costs.items():
        for mode, by_inst in by_mode.items():
            for name, curves in by_inst.items():
                curves = [c for c in curves if c]
                if curves and len({len(c) for c in curves}) == 1:
                    segment_costs_avg.setdefault(algo, {}).setdefault(mode, {})[name] = (
                        np.mean(np.array(curves), axis=0).tolist()
                    )

    # Fulfillment metrics, averaged over seeds (rates aggregated by sums).
    metrics_mean: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for algo, by_mode in metrics.items():
        for mode, by_inst in by_mode.items():
            for name, by_seed in by_inst.items():
                cells = [m for m in by_seed.values() if m]
                if not cells:
                    continue
                arrivals = sum(c["arrivals"] for c in cells)
                units = sum(c["units"] for c in cells)
                metrics_mean.setdefault(algo, {}).setdefault(mode, {})[name] = {
                    "n_seeds": len(cells),
                    "cost_mean": float(np.mean([c["cost"] for c in cells])),
                    "cost_per_order": (
                        sum(c["cost"] for c in cells) / arrivals if arrivals else None
                    ),
                    "split_rate": (
                        sum(c["split_orders"] for c in cells) / arrivals
                        if arrivals
                        else None
                    ),
                    "fictitious_unit_rate": (
                        sum(c["fictitious_units"] for c in cells) / units
                        if units
                        else None
                    ),
                    "boxes_per_order": (
                        sum(c["boxes"] for c in cells) / arrivals if arrivals else None
                    ),
                    "units_per_order": (units / arrivals if arrivals else None),
                    "offline_sec_mean": float(
                        np.mean([c["offline_sec_total"] for c in cells])
                    ),
                }

    if not inst_names:
        raise ValueError("no dynamic instances supplied")
    report: dict[str, Any] = {
        "experiment": "dynamic_adaptation",
        "algorithms": [s.algo_id for s in specs],
        "modes": modes,
        "baseline_mode": FROZEN,
        "instances": {},
        "improvement_represolve_vs_frozen": {},
        "segment_costs": segment_costs_avg,
        "metrics_mean": metrics_mean,
        "metrics": metrics,
        "costs": costs,
        "updates": all_updates,
        "errors": errors,
        "config": {
            "instances_dir": str(instances_dir),
            "seeds": run_seeds,
            "segment_len": segment_len,
            "n_update_points": n_update_points,
            "resolved_segment_lens": resolved_segment_lens,
            "estimate_window": estimate_window,
            "estimator": estimator,
            "prior_strength": prior_strength,
            "presolve_timeout": presolve_timeout,
            "solver_threads": solver_threads,
            "arrival_stream": arrival_stream,
        },
    }

    for name in inst_names:
        entry: dict[str, Any] = {"cost_mean": {}}
        for spec in specs:
            per_mode = {}
            for mode in modes:
                vals = [
                    v
                    for v in costs[spec.algo_id][mode][name].values()
                    if np.isfinite(v)
                ]
                per_mode[mode] = float(np.mean(vals)) if vals else float("nan")
            entry["cost_mean"][spec.algo_id] = per_mode
        report["instances"][name] = entry

    if REPRESOLVE in modes and FROZEN in modes:
        for spec in specs:
            per_inst: dict[str, Any] = {}
            all_diffs: list[float] = []
            for name in inst_names:
                diffs = []
                for seed, base_cost in costs[spec.algo_id][FROZEN][name].items():
                    re_cost = costs[spec.algo_id][REPRESOLVE][name].get(seed)
                    if (
                        re_cost is not None
                        and np.isfinite(re_cost)
                        and np.isfinite(base_cost)
                        and base_cost > 0
                    ):
                        diffs.append((base_cost - re_cost) / base_cost)
                per_inst[name] = _paired_stats(np.array(diffs)) if diffs else None
                all_diffs.extend(diffs)
            report["improvement_represolve_vs_frozen"][spec.algo_id] = {
                "per_instance": per_inst,
                "aggregate": _paired_stats(np.array(all_diffs)) if all_diffs else None,
            }

    if instance_records:
        from src.scenarios.benchmark import benchmark_recipe
        benchmark_reference.update(costs.get("myopic_js", {}).get(FROZEN, {}))
        report["benchmark"] = {
            "recipe": benchmark_recipe(), "instances": instance_records,
            "reference": "myopic_js:frozen",
            "reference_costs": {name: by_seed for name, by_seed in benchmark_reference.items()
                                if name in instance_records},
            "summary": summarize_benchmark(costs, metrics, instance_records, benchmark_reference),
        }

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"\nreport saved to {output_dir / 'report.json'}")

    return report


def summarize_benchmark(costs: dict, metrics: dict, records: dict, reference: dict) -> dict:
    """Normalize each paired run, then weight trajectories and bases equally."""
    summary = {}
    for tier in sorted({r["benchmark_tier"] for r in records.values()}):
        names = [n for n, r in records.items() if r["benchmark_tier"] == tier]
        cell = {"n_instances": len(names), "n_bases": len({records[n]["base_name"] for n in names}),
                "algorithms": {}}
        for algo, by_mode in costs.items():
            cell["algorithms"][algo] = {}
            for mode, by_instance in by_mode.items():
                ratios = defaultdict(list)
                virtual_rates = defaultdict(list)
                failed = invalid_reference = undefined_virtual = n_runs = 0
                for name in names:
                    instance_ratios, instance_virtual = [], []
                    for seed, cost in by_instance[name].items():
                        n_runs += 1
                        if not np.isfinite(cost):
                            failed += 1
                            continue
                        ref = reference.get(name, {}).get(seed)
                        if ref is None or not np.isfinite(ref) or ref <= 0:
                            invalid_reference += 1
                        else:
                            instance_ratios.append(cost / ref)
                        counters = metrics[algo][mode][name][seed]
                        if counters and counters["units"]:
                            instance_virtual.append(counters["fictitious_units"] / counters["units"])
                        else:
                            undefined_virtual += 1
                    base = records[name]["base_name"]
                    if instance_ratios:
                        ratios[base].append(np.mean(instance_ratios))
                    if instance_virtual:
                        virtual_rates[base].append(np.mean(instance_virtual))
                cell["algorithms"][algo][mode] = {
                    "n_runs": n_runs, "n_failed": failed, "failure_rate": failed / n_runs,
                    "n_invalid_reference": invalid_reference,
                    "normalized_cost": (float(np.mean([np.mean(v) for v in ratios.values()]))
                                        if not (failed or invalid_reference) else None),
                    "fictitious_unit_rate": (float(np.mean([np.mean(v) for v in virtual_rates.values()]))
                                             if not (failed or undefined_virtual) else None),
                }
        summary[tier] = cell
    return summary


def print_adaptation_report(report: dict) -> None:
    """Print per-instance cost table + fulfillment metrics + improvement."""
    algos = report["algorithms"]
    modes = report["modes"]
    if "benchmark" in report:
        print("\nDynamic benchmark (cost / paired Myopic JS Frozen; lower is better):")
        for tier, cell in report["benchmark"]["summary"].items():
            print(f"\n{tier}: {cell['n_bases']} bases, {cell['n_instances']} trajectories")
            for algo, by_mode in cell["algorithms"].items():
                for mode, values in by_mode.items():
                    cost = values["normalized_cost"]
                    virtual = values["fictitious_unit_rate"]
                    label = f"{cost:.4f}" if cost is not None else "N/A"
                    service = f"{virtual:.2%}" if virtual is not None else "N/A"
                    print(f"  {algo} {mode}: cost ratio={label}, virtual units={service}, "
                          f"runs={values['n_runs']}, failures={values['n_failed']}")
        return
    metrics_mean = report.get("metrics_mean") or {}
    for name, entry in report["instances"].items():
        header = f"{'algorithm':<16s}" + "".join(f"{m:>16s}" for m in modes)
        if REPRESOLVE in modes and FROZEN in modes:
            header += f"{'Δ represolve':>16s}"
        print(f"\n[{name}]  seg_len={report['config']['resolved_segment_lens'].get(name)}")
        print(header)
        print("-" * len(header))
        for algo in algos:
            row = f"{algo:<16s}"
            for mode in modes:
                v = entry["cost_mean"][algo][mode]
                row += f"{v:>16,.1f}" if np.isfinite(v) else f"{'FAILED':>16s}"
            if REPRESOLVE in modes and FROZEN in modes:
                stats = (
                    report["improvement_represolve_vs_frozen"]
                    .get(algo, {})
                    .get("per_instance", {})
                    .get(name)
                )
                row += (
                    f"{-100 * stats['mean']:>15.2f}%" if stats else f"{'N/A':>16s}"
                )
            print(row)

        if metrics_mean:
            fm_header = f"{'algorithm':<16s}" + "".join(
                f"{m + ': fict%':>14s}{m + ': split%':>14s}{m + ': box/ord':>14s}"
                for m in modes
            )
            print(fm_header)
            print("-" * len(fm_header))
            for algo in algos:
                row = f"{algo:<16s}"
                for mode in modes:
                    m = metrics_mean.get(algo, {}).get(mode, {}).get(name)
                    if m and m.get("fictitious_unit_rate") is not None:
                        row += (
                            f"{100 * m['fictitious_unit_rate']:>13.2f}%"
                            f"{100 * m['split_rate']:>13.2f}%"
                            f"{m['boxes_per_order']:>14.2f}"
                        )
                    else:
                        row += f"{'—':>14s}{'—':>14s}{'—':>14s}"
                print(row)
    agg_block = report.get("improvement_represolve_vs_frozen") or {}
    if agg_block:
        print("\naggregate represolve vs frozen (paired, per algorithm):")
        for algo in algos:
            agg = agg_block.get(algo, {}).get("aggregate")
            if agg:
                print(
                    f"  {algo:<16s} cost {-100 * agg['mean']:+.2f}% "
                    f"± {100 * agg['ci95']:.2f}% (95% CI), "
                    f"win rate {agg['win_rate']:.2f}, n={agg['n']}"
                )
