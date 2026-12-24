"""Stress-test the frozen node winners from the two reciprocal expert runs."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import math
import multiprocessing as mp
from pathlib import Path
import shutil
import statistics

import compare_test_populations as replay
from experiment_store import RunLock, atomic_json, read_json
from experiments.v7_679_paper.config import ARRIVAL_SEEDS


HERE = Path(__file__).resolve().parent
ASTRA = HERE / "reverse_astra_deepseek-001/analysis/figure-g000-g018"
DEEPSEEK = HERE / "analysis/human_branch_tree_with_evolution"
PILOT = HERE / "reverse_astra_deepseek-001/analysis/cross-model-study/scale"
OUTPUT = PILOT.with_name("scale-5x10")
INSTANCE_ROOT = replay.ROOT / "static/data/instances"
BASIC = INSTANCE_ROOT / "basic_test20"
SCALED = INSTANCE_ROOT / "scale-5x10"
NODES = (5, 11, 15, 18)
INSTANCE_SEEDS = (81, 82, 83, 84, 85)
SCALES = {"high": (20, 60, 78), "max": (40, 200, 260)}
SOURCES = {"astra_deepseek": (ASTRA, "guided"), "deepseek_astra": (DEEPSEEK, "astra_g005")}


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def select_winners():
    selected, code_pairs = [], {}
    for label, (source, method) in SOURCES.items():
        points = {int(row["generation"]): row for row in records(source / "generation_best_cost.csv")
                  if row["method"] == method and int(row["generation"]) in NODES}
        if set(points) != set(NODES):
            raise ValueError(f"missing checkpoint winners for {label}")
        for generation, row in sorted(points.items()):
            if row["status"] != "ok":
                raise ValueError(f"incomplete source winner for {label} g{generation:03d}")
            key = row["best_code_key"]
            candidate = int(row["best_candidate_id"])
            raw_spec = dict(method=label, generation=generation, candidate_id=candidate, code_key=key)
            codes = {stage: (source / "code" / key / f"{stage}.py").read_text()
                     for stage in ("presolve", "dispatch")}
            if replay.digest(codes) != key:
                raise ValueError(f"code digest mismatch for {label} g{generation:03d}")
            code_pairs[key] = codes
            selected.append(dict(**raw_spec, source=str(source), original_mean_cost=float(row["best_mean_cost"])))
    return selected, code_pairs


def generate_instances():
    from static.src.scenarios.jasin_sinha import Instance, make_instance

    paths, dimensions = {}, []
    for tier in ("basic", *SCALES):
        for number in INSTANCE_SEEDS:
            name = f"{tier}_{number:03d}"
            folder = BASIC / name if tier == "basic" else SCALED / tier / name
            archived = folder.with_name(name + "_old")
            if tier != "basic" and archived.is_dir():
                folder = archived
            origin = "original_basic" if tier == "basic" else "pilot" if number <= 83 else "new"
            files = ("meta.json", "arrays.npz")
            if origin == "pilot":
                pilot_folder = PILOT / "instances" / tier / name
                folder.mkdir(parents=True, exist_ok=True)
                for filename in files:
                    target = folder / filename
                    source = pilot_folder / filename
                    if not target.is_file():
                        shutil.copyfile(source, target)
                    if source.is_file() and replay.sha256(source) != replay.sha256(target):
                        raise ValueError(f"pilot copy differs for {target}")
            if origin == "new" and not all((folder / filename).is_file() for filename in files):
                regions, items, orders = SCALES[tier]
                inst = make_instance(n_regions=regions, n_items=items, n_order_types=orders,
                                     n_facilities=5, T=100, theta=100, p_stock=.5, csl=.9,
                                     arrival_rate=.9, max_order_size=7, city_selection="random",
                                     name=name, seed=number)
                inst.save(folder.parent, name=folder.name)
            inst = Instance.load(folder)
            actual_size = (inst.n_regions, inst.n_items, inst.n_order_types)
            if actual_size != SCALES.get(tier, (10, 20, 26)) or (inst.n_facilities, inst.T) != (5, 10000):
                raise ValueError(f"unexpected dimensions for {name}")
            distinct = {item for basket in inst.order_types for item in basket}
            if len(set(inst.order_types)) != inst.n_order_types:
                raise ValueError(f"order types are repeated in {name}")
            paths[name] = folder
            dimensions.append(dict(tier=tier, instance=name, origin=origin, path=str(folder),
                                   generator_seed=number, regions=inst.n_regions,
                                   items=inst.n_items, items_in_orders=len(distinct), order_types=inst.n_order_types,
                                   mean_basket_size=statistics.mean(map(len, inst.order_types)),
                                   facilities=5, horizon=inst.T, max_order_size=7,
                                   instance_sha256=replay.digest({f: replay.sha256(folder / f) for f in files})))
    return paths, dimensions


def dlp_bound(path, cache):
    from static.src.base_algorithm.jasin_sinha.dlp import solve_dlp
    from static.src.scenarios.jasin_sinha import Instance

    if cache.exists():
        return read_json(cache)
    solution = solve_dlp(Instance.load(path), threads=1, output_flag=0)
    if solution.status != "optimal" or not math.isfinite(solution.optimal_cost) or solution.optimal_cost <= 0:
        raise ValueError(f"invalid DLP bound for {path.name}")
    result = dict(cost=solution.optimal_cost, seconds=solution.solve_time, status="optimal")
    atomic_json(cache, result)
    return result


def evaluate(key, codes, path, cache, timeout, presolve_cache_dir=None):
    import random
    import numpy as np
    from static.src.evolve_v7.evaluator import PresolveCache, evaluate_pair
    from static.src.scenarios.jasin_sinha import Instance

    if cache.exists():
        return read_json(cache)
    random.seed(0)
    np.random.seed(0)
    trace = cache.with_suffix(".jsonl")
    trace.unlink(missing_ok=True)
    result = evaluate_pair(codes["presolve"], codes["dispatch"], [Instance.load(path)], list(ARRIVAL_SEEDS),
                           name=key[:12], usage_gate=False, run_counterfactuals=False,
                           cache=PresolveCache(presolve_cache_dir) if presolve_cache_dir is not None else None,
                           timeout_seconds=timeout, trace_path=trace)
    if result.error or not math.isfinite(result.cost_real):
        raise RuntimeError(f"{path.name} {key[:12]}: {result.error}")
    with trace.open() as stream:
        simulations = [event for event in map(json.loads, stream) if event["type"] == "simulation"]
    if tuple(event["seed"] for event in simulations) != ARRIVAL_SEEDS:
        raise ValueError(f"incomplete replay for {path.name} {key[:12]}")
    row = dict(status="ok", cost=float(result.cost_real), tests=[
        dict(seed=event["seed"], cost=event["cost"], n_arrivals=event["n_arrivals"],
             presolve_time_sec=result.presolve_time_sec, dispatch_time_sec=event["elapsed_sec"])
        for event in simulations])
    atomic_json(cache, row)
    return row


def summarize(output, selected, results, bounds, paths):
    tests = []
    for spec in selected:
        for name in paths:
            row = results.get((spec["code_key"], name))
            if row is None:
                continue
            tests.extend(dict(**spec, tier=name.split("_")[0], instance=name, status="ok",
                              dlp=bounds.get(name, {}).get("cost"), **test) for test in row["tests"])
    summaries = []
    for spec in selected:
        for tier in ("basic", *SCALES):
            rows = [r for r in tests if r["method"] == spec["method"] and r["generation"] == spec["generation"]
                    and r["tier"] == tier and r["status"] == "ok" and r["dlp"]]
            valid = len(rows) == len(INSTANCE_SEEDS) * len(ARRIVAL_SEEDS)
            gap = lambda row: 100 * (row["cost"] / row["dlp"] - 1)
            summaries.append(dict(**spec, tier=tier, complete_cases=len(rows),
                                  mean_test_cost=statistics.mean(r["cost"] for r in rows) if valid else None,
                                  mean_cost_over_dlp=statistics.mean(r["cost"] / r["dlp"] for r in rows) if valid else None,
                                  mean_excess_regret_pct=statistics.mean(map(gap, rows)) if valid else None,
                                  min_excess_regret_pct=min(map(gap, rows)) if valid else None,
                                  max_excess_regret_pct=max(map(gap, rows)) if valid else None))
    if tests:
        replay.write_csv(output / "tests.csv", tests, list(tests[0]))
    replay.write_csv(output / "node_summary.csv", summaries, list(summaries[0]))
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=1800, help="seconds per policy-instance batch of 10 seeds")
    args = parser.parse_args()
    if args.workers < 1 or args.timeout < 1:
        parser.error("workers and timeout must be positive")
    output = args.output.resolve()
    (output / "cache").mkdir(parents=True, exist_ok=True)
    with RunLock(output):
        selected, code_pairs = select_winners()
        paths, dimensions = generate_instances()
        protocol = dict(selection="cost winners on original basic_081–085 × 111/222",
                        nodes=NODES, arrival_seeds=ARRIVAL_SEEDS, simulator_source_sha256=replay.source_fingerprint(),
                        candidate_code_sha256=sorted(code_pairs),
                        instance_dimensions=dimensions, timeout_sec=args.timeout,
                        no_counterfactuals=True)
        signature = replay.digest(protocol)
        protocol_path = output / "protocol.json"
        if protocol_path.exists() and read_json(protocol_path)["signature"] != signature:
            raise ValueError("the proposed protocol differs from cached results; use a new output directory")
        atomic_json(protocol_path, dict(**protocol, signature=signature))
        atomic_json(output / "selected_candidates.json", selected)
        replay.write_csv(output / "instance_dimensions.csv", dimensions, list(dimensions[0]))
        print(f"{len(selected)} checkpoint entries, {len(code_pairs)} distinct P/D pairs, "
              f"{len(paths)} instances × {len(ARRIVAL_SEEDS)} arrival seeds, "
              f"{len(code_pairs)*len(paths)*len(ARRIVAL_SEEDS)} local simulations", flush=True)
        bounds, results = {}, {}
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
            ordered_paths = sorted(paths.items(), key=lambda pair: ("max", "high", "basic").index(pair[0].split("_")[0]))
            tasks = {pool.submit(dlp_bound, path, output / "cache" / f"dlp-{name}.json"): ("dlp", None, name)
                     for name, path in paths.items()}
            tasks.update({pool.submit(evaluate, key, codes, path, output / "cache" / f"{key}-{name}.json", args.timeout):
                          ("eval", key, name) for name, path in ordered_paths for key, codes in code_pairs.items()})
            for future in as_completed(tasks):
                kind, key, name = tasks[future]
                result = future.result()
                if kind == "dlp":
                    bounds[name] = result
                else:
                    results[(key, name)] = result
                summarize(output, selected, results, bounds, paths)
                print(kind, name, key[:10] if key else "", result["status"],
                      round(result["cost"], 4) if result["cost"] is not None else result["error"], flush=True)
        atomic_json(output / "dlp_bounds.json", bounds)
        print("Results:", output, flush=True)


if __name__ == "__main__":
    main()
