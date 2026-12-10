#!/usr/bin/env python3
"""Per-metric evaluation of one evolved individual from a v7 run.

Implements the metric table in ``instruction.md`` — one function per metric
(cross-instance metrics are explicitly out of scope there and not included):

- ``regret_vs_dlp``                最终成本: C / C_DLP
- ``split_order_rate``             Multi-item: 被拆订单比例
- ``packages_per_order``           Multi-item: 平均每单几个 shipment
- ``multi_item_consolidation_rate`` Multi-item: 多 item 订单整单发出比例
- ``split_rate_by_order_size``     Multi-item: 按订单大小的拆单率
- ``spillover_rate_cost``          库存机制: 被迫走虚拟仓的单位比例 / 溢价
- ``runtime_per_order``            计算: 在线 dispatch 耗时 / 订单 (+ presolve 耗时)

Input: a v7 run directory + ``--individual-id`` (required) + optionally one
specific test instance (``--instance basic_085``; default = the whole held-out
test set basic_081..100).  Every metric is computed per (instance, seed) run
and then averaged (equal weight per run).  Results are printed and returned.

Presolve outputs are cached under ``static/.cache/test_eval/<run>/presolve_cache``
(shared with eval_test_regret.py); DLP bounds for basic_081..100 come from
``static/.cache/test_eval/dlp_costs_basic_test20.json`` (other instances are
solved live).

Usage:
    .venv/bin/python static/scripts/eval/eval_algorithm.py \
        static/runs/v7/<run> --individual-id 319 \
        [--instance basic_085] [--seeds 111 202 303] [--concurrency 4]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from static.src.base_algorithm.jasin_sinha.dlp import solve_dlp  # noqa: E402
from static.src.base_algorithm.jasin_sinha.simulator import simulate  # noqa: E402
from static.src.evolve_v7.evaluator import PresolveCache, instance_id  # noqa: E402
from static.src.evolve_v7.interface import make_dispatcher  # noqa: E402
from static.src.scenarios.jasin_sinha import Instance  # noqa: E402

TEST_DIR = REPO_ROOT / "static/data/instances/basic_set"
TEST_NAMES = [f"basic_{i:03d}" for i in range(81, 101)]
TEST_INSTANCES_DIR = REPO_ROOT / "static/data/test_instances"
CACHE_ROOT = REPO_ROOT / "static/.cache/test_eval"
DLP_CACHE = CACHE_ROOT / "dlp_costs_basic_test20.json"
DEFAULT_SEEDS = [111, 202, 303]


@dataclass
class SeedRun:
    """One (instance, seed) simulation with per-order records."""

    instance: str
    seed: int
    cost: float
    dlp: float | None
    n_arrivals: int
    n_units: int
    dispatch_sec: float
    presolve_sec: float
    records: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------- metrics
# Each metric = one function over the list of per-(instance, seed) runs.
# Rates are computed per run, then averaged with equal weight per run.

def regret_vs_dlp(runs: list[SeedRun]) -> float | None:
    """C / C_DLP — mean of per-run cost/DLP ratios."""
    ratios = [r.cost / r.dlp for r in runs if r.dlp and r.dlp > 0]
    return sum(ratios) / len(ratios) if ratios else None


def split_order_rate(runs: list[SeedRun]) -> float:
    """Fraction of orders shipped from more than one facility (incl. virtual)."""
    per_run = []
    for r in runs:
        n_split = sum(1 for rec in r.records if rec["n_boxes"] > 1)
        per_run.append(n_split / max(r.n_arrivals, 1))
    return sum(per_run) / len(per_run)


def packages_per_order(runs: list[SeedRun]) -> float:
    """Average number of shipments (boxes) per order."""
    per_run = [
        sum(rec["n_boxes"] for rec in r.records) / max(r.n_arrivals, 1)
        for r in runs
    ]
    return sum(per_run) / len(per_run)


def multi_item_consolidation_rate(runs: list[SeedRun]) -> float:
    """Among multi-item orders (>= 2 units), fraction shipped as one package."""
    per_run = []
    for r in runs:
        multi = [rec for rec in r.records if rec["n_items"] >= 2]
        if not multi:
            continue
        per_run.append(sum(1 for rec in multi if rec["n_boxes"] == 1) / len(multi))
    return sum(per_run) / len(per_run) if per_run else 0.0


def split_rate_by_order_size(runs: list[SeedRun]) -> dict[int, dict]:
    """Split rate stratified by order size (units in the order)."""
    sizes = sorted({rec["n_items"] for r in runs for rec in r.records})
    out: dict[int, dict] = {}
    for size in sizes:
        per_run = []
        n_orders = 0
        for r in runs:
            recs = [rec for rec in r.records if rec["n_items"] == size]
            n_orders += len(recs)
            if recs:
                per_run.append(sum(1 for rec in recs if rec["n_boxes"] > 1) / len(recs))
        out[size] = {
            "split_rate": sum(per_run) / len(per_run) if per_run else 0.0,
            "n_orders": n_orders,
        }
    return out


def spillover_rate_cost(runs: list[SeedRun]) -> dict[str, float]:
    """Units forced to the virtual (fictitious) warehouse: share + cost premium.

    Premium = per fictitious unit, c[virtual] - cheapest real facility cost,
    summed per order and averaged per order.
    """
    unit_rates, premiums = [], []
    for r in runs:
        fict_units = sum(rec["n_fict_units"] for rec in r.records)
        unit_rates.append(fict_units / max(r.n_units, 1))
        premiums.append(sum(rec["fict_premium"] for rec in r.records) / max(r.n_arrivals, 1))
    return {
        "unit_rate": sum(unit_rates) / len(unit_rates),
        "premium_per_order": sum(premiums) / len(premiums),
    }


def runtime_per_order(runs: list[SeedRun]) -> dict[str, float]:
    """Online dispatch wall time per order (ms); presolve time per instance (s)."""
    per_run = [r.dispatch_sec / max(r.n_arrivals, 1) for r in runs]
    presolve = sorted({r.instance: r.presolve_sec for r in runs}.values())
    return {
        "dispatch_ms_per_order": 1000.0 * sum(per_run) / len(per_run),
        "presolve_sec_per_instance": sum(presolve) / len(presolve) if presolve else 0.0,
    }


# ---------------------------------------------------------------- driver

def _load_individual(run_dir: Path, individual_id: int) -> tuple[str, str, dict]:
    sub = run_dir / "individuals" / f"{individual_id:05d}"
    if not sub.is_dir():
        raise SystemExit(f"individual not found: {sub}")
    presolve_code = (sub / "presolve.py").read_text(encoding="utf-8")
    dispatch_code = (sub / "dispatch.py").read_text(encoding="utf-8")
    meta = json.loads((sub / "result.json").read_text(encoding="utf-8")) if (sub / "result.json").is_file() else {}
    return presolve_code, dispatch_code, meta


def _resolve_instances(instance_arg: str | None = None,
                       instances_dir: Path | None = None) -> list[Instance]:
    """Instance selection: --instances-dir (all instances in a directory), or
    --instance (one specific name/path), or the default held-out set."""
    if instances_dir is not None:
        names = sorted(p.name for p in Path(instances_dir).iterdir()
                       if p.is_dir() and (p / "meta.json").is_file())
        base = Path(instances_dir)
        return [Instance.load(base / n) for n in names]
    names = TEST_NAMES if instance_arg is None else [instance_arg]
    instances = []
    for name in names:
        sub = Path(name)
        if not sub.is_dir():
            sub = TEST_DIR / name
        if not (sub / "meta.json").is_file():
            raise SystemExit(f"missing test instance {sub}")
        instances.append(Instance.load(sub))
    return instances


def _dlp_costs(instances: list[Instance]) -> dict[str, float]:
    """DLP bound per instance name.

    Sources, in order: the basic_081..100 cache (``dlp_costs_basic_test20.json``),
    the per-instance cache of the test_instances suite
    (``test_instances/dlp_cache/<name>_dlp.json``, written through on miss),
    else solved live.
    """
    cached: dict[str, float] = {}
    if DLP_CACHE.is_file():
        cached = json.loads(DLP_CACHE.read_text())
    out: dict[str, float] = {}
    for inst in instances:
        name = str(inst.meta.get("name", instance_id(inst)))
        m = re.fullmatch(r"basic_(\d+)", name)
        idx = int(m.group(1)) - 81 if m else None
        suite_cache = TEST_INSTANCES_DIR / "dlp_cache" / f"{name}_dlp.json"
        if idx is not None and 0 <= idx < 20 and str(idx) in cached:
            out[name] = float(cached[str(idx)])
        elif suite_cache.is_file():
            out[name] = float(json.loads(suite_cache.read_text())["optimal_cost"])
        else:
            t0 = time.perf_counter()
            cost = float(solve_dlp(inst, output_flag=0).optimal_cost)
            solve_time = time.perf_counter() - t0
            print(f"  DLP {name}: {cost:,.2f} (solved live)", flush=True)
            out[name] = cost
            if (TEST_INSTANCES_DIR / name).is_dir():
                suite_cache.parent.mkdir(parents=True, exist_ok=True)
                suite_cache.write_text(json.dumps(
                    {"optimal_cost": cost, "solve_time": solve_time}, indent=2))
    return out


def evaluate_codes(
    presolve_code: str,
    dispatch_code: str,
    *,
    instances: list[Instance],
    seeds: list[int] | None = None,
    concurrency: int = 4,
    cache_dir: Path | None = None,
    max_artifact_bytes: int = 256_000,
) -> dict:
    """Run all metrics for a presolve/dispatch code pair over `instances`."""
    seeds = seeds or DEFAULT_SEEDS
    dlp_by_name = _dlp_costs(instances)
    cache = PresolveCache(cache_dir)

    # presolve once per instance (cached), then simulate every seed
    prep = []
    for inst in instances:
        name = str(inst.meta.get("name", instance_id(inst)))
        res = cache.get_or_compute(
            presolve_code, inst, max_artifact_bytes=max_artifact_bytes
        )
        if not res.ok:
            raise SystemExit(f"presolve failed on {name}: {res.error}")
        dispatcher = make_dispatcher(dispatch_code, inst, res.artifact)
        prep.append((name, inst, dispatcher, res.elapsed_sec))

    def run_one(task: tuple, seed: int) -> SeedRun:
        name, inst, dispatcher, presolve_sec = task
        dispatch_sec = 0.0

        def timed(q, j, S, rng, t):
            nonlocal dispatch_sec
            t0 = time.perf_counter()
            out = dispatcher(q, j, S, rng, t)
            dispatch_sec += time.perf_counter() - t0
            return out

        sim = simulate(inst, timed, policy_name="eval",
                       seed=seed, pass_period=True, record_orders=True)
        return SeedRun(
            instance=name, seed=seed, cost=sim.total_cost, dlp=dlp_by_name.get(name),
            n_arrivals=sim.n_arrivals, n_units=sim.n_units,
            dispatch_sec=dispatch_sec, presolve_sec=presolve_sec,
            records=sim.order_records or [],
        )

    tasks = [(task, seed) for task in prep for seed in seeds]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        runs = list(pool.map(lambda a: run_one(*a), tasks))

    return {
        "regret_vs_dlp": regret_vs_dlp(runs),
        "split_order_rate": split_order_rate(runs),
        "packages_per_order": packages_per_order(runs),
        "multi_item_consolidation_rate": multi_item_consolidation_rate(runs),
        "split_rate_by_order_size": split_rate_by_order_size(runs),
        "spillover": spillover_rate_cost(runs),
        "runtime": runtime_per_order(runs),
    }


def evaluate(
    run_dir: Path,
    individual_id: int,
    *,
    instance: str | None = None,
    instances_dir: Path | None = None,
    seeds: list[int] | None = None,
    concurrency: int = 4,
    verbose: bool = True,
) -> dict:
    """Run all metrics for one individual; print and return them."""
    seeds = seeds or DEFAULT_SEEDS
    presolve_code, dispatch_code, meta = _load_individual(run_dir, individual_id)
    instances = _resolve_instances(instance, instances_dir)
    metrics = evaluate_codes(
        presolve_code, dispatch_code, instances=instances, seeds=seeds,
        concurrency=concurrency,
        cache_dir=CACHE_ROOT / run_dir.name / "presolve_cache",
    )
    _print = _print_report if verbose else lambda *a: None
    _print(run_dir, individual_id, meta, [str(i.meta.get("name", instance_id(i))) for i in instances],
           seeds, metrics)
    return metrics


def _print_report(run_dir: Path, individual_id: int, meta: dict,
                  instance_names: list[str], seeds: list[str], metrics: dict) -> None:
    result = meta.get("result") or {}
    train_regret = result.get("regret")
    print(f"\nrun:       {run_dir.name}")
    print(f"individual: {individual_id:05d} (origin={meta.get('origin', '?')}, "
          f"gen={meta.get('generation', '?')}, train_regret={train_regret})")
    if len(instance_names) == 1:
        print(f"instance:  {instance_names[0]}")
    else:
        print(f"instances: {instance_names[0]}..{instance_names[-1]} ({len(instance_names)})")
    print(f"seeds:     {' '.join(map(str, seeds))}\n")

    r = metrics["regret_vs_dlp"]
    print("== 最终成本 ==")
    print(f"  C/C_DLP (regret)              : {r:.4f}" if r is not None else "  C/C_DLP: n/a")
    print("== Multi-item ==")
    print(f"  split order rate              : {metrics['split_order_rate']:.4f}")
    print(f"  packages per order            : {metrics['packages_per_order']:.4f}")
    print(f"  multi-item consolidation rate : {metrics['multi_item_consolidation_rate']:.4f}")
    sizes = metrics["split_rate_by_order_size"]
    by_size = "  ".join(f"{s}: {v['split_rate']:.3f} (n={v['n_orders']})" for s, v in sizes.items())
    print(f"  split rate by order size      : {by_size}")
    print("== 库存机制 ==")
    sp = metrics["spillover"]
    print(f"  spillover unit rate           : {sp['unit_rate']:.4f}")
    print(f"  spillover premium / order     : {sp['premium_per_order']:.2f}")
    print("== 计算 ==")
    rt = metrics["runtime"]
    print(f"  dispatch runtime / order      : {rt['dispatch_ms_per_order']:.3f} ms")
    print(f"  presolve runtime / instance   : {rt['presolve_sec_per_instance']:.2f} s")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--individual-id", type=int, required=True)
    parser.add_argument("--instance", type=str, default=None,
                        help="one specific test instance (e.g. basic_085); "
                             "default = the whole held-out set basic_081..100")
    parser.add_argument("--instances-dir", type=Path, default=None,
                        help="evaluate on every instance in this directory "
                             "(e.g. static/data/test_instances)")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args(argv)
    evaluate(args.run_dir, args.individual_id, instance=args.instance,
             instances_dir=args.instances_dir,
             seeds=args.seeds, concurrency=args.concurrency)
    return 0


if __name__ == "__main__":
    sys.exit(main())
