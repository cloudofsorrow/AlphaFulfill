"""Experiment orchestration for deployment-time evolution.

This is the reusable core behind ``scripts/run_online_evolve.py``.  It loads
dynamic instances and presolve/dispatch populations, runs the deployment
engine (:func:`src.evolve_2sevolve.deployment.run_deployment`) for any subset
of modes, and builds the paired-comparison report.

Baselines (``frozen`` = L0, ``represolve`` = L1) deploy a population without
any evolution: the deliverable is simply the realized total cost (a scalar)
and the per-segment cost trajectory (a curve).  ``online_evolve`` runs the
same loop but additionally mutates the population with an LLM during
deployment, so its results are directly comparable to the baselines.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.evolve_2sevolve.baselines import (
    DLP_PRESOLVE,
    DLP_ROUNDING_DISPATCH,
    HISTORICAL_AVG_PRESOLVE,
    SCORE_DISPATCH,
    SIMPLE_PRESOLVE,
)
from src.evolve_2sevolve.deployment import (
    FROZEN,
    ONLINE_EVOLVE,
    DeploymentConfig,
    PairSpec,
    resolve_deployment_seeds,
    run_deployment,
)
from src.scenarios.dynamic_instance import DynamicInstance


DEFAULT_INSTANCES_DIR = Path(__file__).resolve().parents[2] / "data" / "instances"

#: Built-in presolve/dispatch pairs that can serve as the initial population.
BUILTIN_PAIRS: dict[str, PairSpec] = {
    "dlp": PairSpec(DLP_PRESOLVE, DLP_ROUNDING_DISPATCH, name="dlp"),
    "dlp_hist_avg": PairSpec(HISTORICAL_AVG_PRESOLVE, DLP_ROUNDING_DISPATCH, name="dlp_hist_avg"),
    "simple": PairSpec(SIMPLE_PRESOLVE, SCORE_DISPATCH, name="simple"),
}


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------


def load_instances(
    instances_dir: Path,
    name_filter: str | None = None,
) -> list[tuple[str, DynamicInstance]]:
    """Load dynamic instances (dirs containing changes.json + meta.json)."""
    names = None
    if name_filter:
        names = {n.strip() for n in name_filter.split(",") if n.strip()}
    out: list[tuple[str, DynamicInstance]] = []
    for subdir in sorted(instances_dir.iterdir()):
        if not subdir.is_dir():
            continue
        if names is not None and subdir.name not in names:
            continue
        if (subdir / "changes.json").is_file() and (subdir / "meta.json").is_file():
            out.append((subdir.name, DynamicInstance.load(subdir)))
    if not out:
        raise ValueError(f"No dynamic instances found in {instances_dir} (filter={name_filter})")
    return out


def resolve_segment_len(
    dyn: DynamicInstance,
    segment_len: int | None = None,
    n_update_points: int | None = None,
) -> int:
    """Resolve the atomic-time update interval for one instance."""
    if segment_len is not None:
        return int(segment_len)
    if n_update_points is not None:
        if n_update_points < 1:
            raise ValueError("n_update_points must be at least 1")
        return max(1, int(math.ceil(dyn.T / n_update_points)))
    return 200


def infer_n_update_points(
    instances_dir: Path,
    name_filter: str | None = None,
) -> int:
    """Infer a default number of update points from instance metadata.

    Prefers the recorded ``base_T`` (one update per base segment); falls back
    to ``horizon / theta`` or ``n_changes``; ultimate fallback is 100.
    """
    names = [n.strip() for n in name_filter.split(",") if n.strip()] if name_filter else []
    candidates = (
        [instances_dir / names[0]]
        if names
        else sorted(p for p in instances_dir.iterdir() if p.is_dir())
    )
    for inst_dir in candidates:
        meta_path = inst_dir / "meta.json"
        if not meta_path.is_file():
            continue
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        # Dynamic ground-truth fields live in the private dynamic_meta.json;
        # instances saved by older code kept them inside meta.json.
        dyn_meta_path = inst_dir / "dynamic_meta.json"
        if dyn_meta_path.is_file():
            with open(dyn_meta_path, encoding="utf-8") as f:
                meta = {**meta, **json.load(f)}
        base_t = int(meta.get("base_T") or 0)
        if base_t > 0:
            return base_t
        horizon = int(meta.get("T") or meta.get("horizon") or 0)
        theta = int(meta.get("theta") or 0)
        if horizon > 0 and theta > 0:
            return max(1, round(horizon / theta))
        n_changes = int(meta.get("n_changes") or 0)
        if n_changes > 0:
            return n_changes
    return 100


def load_population_from_run(run_dir: Path, pop_cap: int = 10) -> list[PairSpec]:
    """Load a 2sevolve run's population (best cost_real first, capped)."""
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        raise ValueError(f"{summary_path} not found")
    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)
    evaluated = [
        ind
        for ind in summary.get("population", [])
        if np.isfinite((ind.get("result") or {}).get("cost_real", float("inf")))
    ]
    if not evaluated:
        raise ValueError(f"No evaluated individuals in {summary_path}")
    evaluated.sort(key=lambda ind: ind["result"]["cost_real"])
    return [
        PairSpec(
            presolve_code=ind["presolve_code"],
            dispatch_code=ind["dispatch_code"],
            name=f"ind{ind.get('id', '?')}",
            individual_id=ind.get("id"),
        )
        for ind in evaluated[:pop_cap]
    ]


def resolve_population(
    pair_names: str | None = None,
    run_dir: Path | None = None,
    pop_cap: int = 10,
) -> list[PairSpec]:
    """Resolve the initial population from built-in pair names or a run dir."""
    if run_dir:
        return load_population_from_run(run_dir, pop_cap)
    population: list[PairSpec] = []
    for name in (n.strip() for n in (pair_names or "dlp").split(",")):
        if not name:
            continue
        if name not in BUILTIN_PAIRS:
            raise ValueError(
                f"Unknown built-in pair {name!r}; available: {sorted(BUILTIN_PAIRS)}"
            )
        population.append(BUILTIN_PAIRS[name])
    if not population:
        raise ValueError("empty population")
    return population


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _paired_stats(diffs: np.ndarray) -> dict:
    """Mean, 95% CI (normal approx) and win rate of paired differences."""
    n = len(diffs)
    mean = float(np.mean(diffs))
    ci = float(1.96 * np.std(diffs, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": mean,
        "ci95": ci,
        "win_rate": float(np.mean(diffs > 0)),
    }


def build_report(
    costs: dict[str, dict[str, dict[int, float]]],
    segment_costs: dict[str, dict[str, list[float]]],
    baseline_mode: str,
) -> dict:
    """Build the comparison report.

    ``costs[mode][instance][seed] = total_cost``;
    ``segment_costs[mode][instance] = per-segment costs averaged over seeds``.
    """
    modes = sorted(costs)
    instances = sorted(next(iter(costs.values())).keys())
    report: dict = {"baseline_mode": baseline_mode, "modes": modes, "instances": {}}

    all_diffs: list[float] = []
    for inst in instances:
        inst_entry: dict = {"cost_mean": {}, "improvement_vs_baseline": {}}
        base = costs[baseline_mode][inst]
        for mode in modes:
            vals = [v for v in costs[mode][inst].values() if np.isfinite(v)]
            inst_entry["cost_mean"][mode] = float(np.mean(vals)) if vals else float("nan")
        for mode in modes:
            if mode == baseline_mode:
                continue
            diffs = []
            for seed, base_cost in base.items():
                mode_cost = costs[mode][inst].get(seed)
                if (
                    mode_cost is not None
                    and np.isfinite(mode_cost)
                    and np.isfinite(base_cost)
                    and base_cost > 0
                ):
                    diffs.append((base_cost - mode_cost) / base_cost)
            stats = _paired_stats(np.array(diffs)) if diffs else None
            inst_entry["improvement_vs_baseline"][mode] = stats
            if stats:
                all_diffs.extend(diffs)
        report["instances"][inst] = inst_entry

    if all_diffs:
        report["aggregate_improvement_vs_baseline"] = _paired_stats(np.array(all_diffs))
    report["segment_costs"] = segment_costs
    return report


def print_report(report: dict) -> None:
    baseline = report["baseline_mode"]
    modes = report["modes"]
    header = f"{'instance':<24s}" + "".join(f"{m:>14s}" for m in modes)
    header += "".join(f"{'Δ% ' + m:>14s}" for m in modes if m != baseline)
    print("\n" + header)
    print("-" * len(header))
    for inst, entry in report["instances"].items():
        row = f"{inst:<24s}"
        for mode in modes:
            v = entry["cost_mean"][mode]
            row += f"{v:>14,.1f}" if np.isfinite(v) else f"{'FAILED':>14s}"
        for mode in modes:
            if mode == baseline:
                continue
            stats = entry["improvement_vs_baseline"].get(mode)
            if stats:
                row += f"{-100 * stats['mean']:>13.2f}%"  # -XX% = cost reduction
            else:
                row += f"{'N/A':>14s}"
        print(row)
    agg = report.get("aggregate_improvement_vs_baseline")
    if agg:
        print("-" * len(header))
        print(
            f"aggregate vs {baseline}: improvement {100 * agg['mean']:.2f}% "
            f"± {100 * agg['ci95']:.2f}% (95% CI), win rate {agg['win_rate']:.2f}, "
            f"n={agg['n']} paired (instance, seed)"
        )
        print(f"headline: total cost {-100 * agg['mean']:+.2f}% vs no-evolve baseline")


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------


def run_experiment(
    instances: list[tuple[str, DynamicInstance]],
    population: list[PairSpec],
    modes: list[str],
    *,
    baseline_mode: str = FROZEN,
    seeds: list[int] | None = None,
    segment_len: int | None = None,
    n_update_points: int | None = None,
    output_dir: Path | None = None,
    **deployment_kwargs: Any,
) -> dict:
    """Run every mode on every (instance, seed) pair and build the report.

    All modes share the same arrival streams (same seeds, split rng in the
    simulator), so differences are paired.  ``deployment_kwargs`` are
    forwarded verbatim to :class:`DeploymentConfig` (e.g. ``proxy_horizon``,
    ``online_model``, ``online_max_api_calls``).
    """
    if baseline_mode not in modes:
        raise ValueError(f"baseline mode {baseline_mode!r} must be in modes")

    costs: dict[str, dict[str, dict[int, float]]] = {m: {} for m in modes}
    segment_acc: dict[str, dict[str, list[list[float]]]] = {m: {} for m in modes}

    for mode in modes:
        for inst_name, dyn in instances:
            run_seeds = resolve_deployment_seeds(dyn, seeds)
            seg_len = resolve_segment_len(dyn, segment_len, n_update_points)
            costs[mode][inst_name] = {}
            segment_acc[mode][inst_name] = []
            for seed in run_seeds:
                cfg = DeploymentConfig(
                    mode=mode,
                    segment_len=seg_len,
                    online_archive_dir=(
                        output_dir / f"archive_{mode}" / inst_name / f"seed_{seed}"
                        if mode == ONLINE_EVOLVE and output_dir is not None
                        else None
                    ),
                    **deployment_kwargs,
                )
                try:
                    result = run_deployment(dyn, population, cfg, seed=seed)
                except Exception as exc:
                    print(f"  FAILED: {mode}/{inst_name}/seed{seed}: {exc}")
                    continue
                costs[mode][inst_name][seed] = result.total_cost
                segment_acc[mode][inst_name].append(result.segment_costs)
                if result.n_presolve_failures:
                    print(
                        f"  WARNING: {mode}/{inst_name}/seed{seed}: "
                        f"{result.n_presolve_failures} presolve failures/timeouts "
                        f"(reused previous artifact)"
                    )
            print(
                f"  {mode:<12s} {inst_name:<24s} "
                f"cost={np.mean(list(costs[mode][inst_name].values())):,.1f} "
                f"(seeds={run_seeds}, segment_len={seg_len})"
            )

    segment_costs = {
        mode: {
            inst: [float(x) for x in np.mean(np.asarray(runs), axis=0)]
            for inst, runs in per_inst.items()
        }
        for mode, per_inst in segment_acc.items()
    }
    report = build_report(costs, segment_costs, baseline_mode)
    report["config"] = {
        "population": [p.name for p in population],
        "modes": modes,
        "segment_len": segment_len,
        "n_update_points": n_update_points,
        "resolved_segment_lens": {
            inst_name: resolve_segment_len(dyn, segment_len, n_update_points)
            for inst_name, dyn in instances
        },
        "seeds": seeds,
        "deployment": {k: str(v) for k, v in deployment_kwargs.items()},
    }
    report["costs"] = {
        mode: {inst: {str(s): c for s, c in per_seed.items()} for inst, per_seed in per_inst.items()}
        for mode, per_inst in costs.items()
    }

    print_report(report)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / "report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nreport saved to {report_path}")
    return report
