"""Re-evaluate static main-table policies on the 120/600-type instance panels."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import run_benchmark as historical

from experiments.v7_679_paper.evaluation import simulation_metrics
from experiment_store import RunLock, read_json

TIERS = {"high": 120, "max": 600}
AMIL = ("amil_nu_0", "amil_nu_001", "amil_nu_01", "amil_nu_1")
EXTRA_BASELINES = ("dilate", "forceopen", "independent", "myopic_ma", "zhao_myopic_pair")
PAPER = ("v7_00679", "myopic_js", "zhao_myopic", "dpfc", "amil", "hdpo_h3", "ppo_g12")
UNAVAILABLE = {"hdpo_h3": "checkpoint_input_dim_mismatch", "ppo_g12": "missing_original_inference"}
STANDALONE = tuple(historical.AGENT_FILES)
BASELINES = ("dpfc", "myopic_js", "zhao_myopic", *EXTRA_BASELINES)
METHODS = (*STANDALONE, *historical.V7_DIRS, *BASELINES, *AMIL, *UNAVAILABLE)


def paths_for(tier):
    root = historical.STATIC / "data/instances/scale-5x10" / tier
    return {f"{tier}_{i:03d}": root / f"{tier}_{i:03d}" for i in historical.NUMBERS}


def bounds_for(tier, paths):
    result_dir = historical.RUNS / (
        "02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/"
        "cross-model-study/population-test-regret-expanded"
    ) / tier
    protocol = read_json(result_dir / "protocol.json")
    bounds = read_json(result_dir / "dlp_bounds.json")
    if tuple(protocol["arrival_seeds"]) != historical.ARRIVAL_SEEDS or bounds.keys() != paths.keys():
        raise ValueError("DLP archive and replay panel differ")
    for name, path in paths.items():
        assert read_json(path / "meta.json")["n_order_types"] == TIERS[tier]
        assert all(historical.sha(path / f) == h for f, h in protocol["instances"][name].items())
    return bounds


def out_path(root, tier, name, method, seed):
    return root / "results" / f"{tier}-{name}-{method}-{seed}.json"


def failure(root, tier, name, method, seeds, exc):
    classification = "memory_error" if isinstance(exc, MemoryError) else "evaluation_error"
    for seed in seeds:
        dst = out_path(root, tier, name, method, seed)
        if not dst.exists() or read_json(dst)["status"] != "ok":
            historical.atomic_json(dst, dict(panel=tier, instance=name, algorithm_id=method,
                                        arrival_seed=seed, status=classification,
                                        error=f"{type(exc).__name__}: {exc}"))


@lru_cache(maxsize=10)
def instance(path):
    return historical.Instance.load(path)


def evaluate_policy(root, tier, path, bound, method, seeds, build, offline_solve):
    inst = instance(path)
    for seed in seeds:
        name = path.name
        dst = out_path(root, tier, name, method, seed)
        if dst.exists() and read_json(dst)["status"] == "ok":
            continue
        try:
            start = time.perf_counter()
            dispatch = build()
            offline_build = time.perf_counter() - start
            elapsed_ns, cpu_ns = 0, 0
            next_period = 0
            progress = root / "progress" / dst.name
            start = time.perf_counter()

            def timed(q, j, S, rng, t):
                nonlocal elapsed_ns, cpu_ns, next_period
                if method in STANDALONE and t >= next_period:
                    historical.atomic_json(progress, dict(period=t, wall_s=time.perf_counter()-start,
                                                           pid=os.getpid()))
                    next_period = t + 500
                cpu_start = time.thread_time_ns()
                begin = time.perf_counter_ns()
                assignment = dispatch(q, j, S, rng, t)
                elapsed_ns += time.perf_counter_ns()-begin
                cpu_ns += time.thread_time_ns()-cpu_start
                return assignment

            sim = historical.simulate(inst, timed, policy_name=method, pass_period=True, record_orders=True,
                                      arrival_seed=seed, policy_seed=historical.stable_policy_seed(seed, method))
            sim_sec = time.perf_counter() - start
            if not math.isfinite(sim.total_cost) or not sim.n_arrivals:
                raise ValueError("invalid simulation output")
            metrics = simulation_metrics(sim, inst)
            row = dict(panel=tier, instance=name, arrival_seed=seed, algorithm_id=method, status="ok",
                       total_cost=float(sim.total_cost), dlp_cost=bound, regret_vs_dlp=sim.total_cost/bound,
                       arrivals=sim.n_arrivals, units=sim.n_units, offline_presolve_s=offline_solve,
                       offline_build_s=offline_build, offline_total_s=offline_solve+offline_build,
                       online_dispatch_s=elapsed_ns/1e9, online_cpu_s=cpu_ns/1e9,
                       online_ms_per_order=elapsed_ns/(sim.n_arrivals*1e6), simulator_wall_s=sim_sec,
                       elapsed_wall_s=offline_solve+offline_build+sim_sec, source="scale120_600_replay",
                       split_order_rate_any=metrics["split_order_rate_any"],
                       mean_real_fc_per_order=metrics["real_fc_per_order"],
                       fictitious_unit_rate=metrics["fictitious_unit_rate"])
            historical.atomic_json(dst, row)
            if method in STANDALONE:
                historical.atomic_json(progress, dict(period=int(inst.T), wall_s=sim_sec, pid=os.getpid()))
        except Exception as exc:
            failure(root, tier, name, method, (seed,), exc)


def run_task(root, tier, path, bound, method, seeds):
    historical.set_worker_solver()
    inst = instance(path)
    if method == "amil":
        from static.src.base_algorithm.amil_makhdoumi_wei.method_lp import solve_method_lp
        from static.src.base_algorithm.amil_makhdoumi_wei.policies import make_amil_policy
        try:
            start = time.perf_counter()
            solution = solve_method_lp(inst, threads=1, output_flag=0)
            offline_solve = time.perf_counter() - start
        except Exception as exc:
            for variant in AMIL:
                failure(root, tier, path.name, variant, seeds, exc)
            return
        for variant, nu in zip(AMIL, (0.0, 0.01, 0.1, 1.0), strict=True):
            evaluate_policy(root, tier, path, bound, variant, seeds,
                            lambda nu=nu: make_amil_policy(solution, conservative_prob=nu), offline_solve)
        return
    try:
        if method in historical.LOCKED_CODES:
            build, offline_solve = historical.prepare(method, inst)
        else:
            prepared = historical.prepare_algorithm(method, inst, solver_threads=1)
            offline_solve = prepared.offline_solve_sec + prepared.offline_policy_build_sec
            build = lambda: prepared.dispatcher
    except Exception as exc:
        failure(root, tier, path.name, method, seeds, exc)
        return
    evaluate_policy(root, tier, path, bound, method, seeds, build, offline_solve)


def prepare_root(root):
    for name in ("results", "progress"):
        (root / name).mkdir(parents=True, exist_ok=True)
    protocol = {
        "arrival_seeds": historical.ARRIVAL_SEEDS,
        "order_type_counts": TIERS,
        "bounds": {},
        "instances": {},
        "methods": METHODS,
        "unavailable": UNAVAILABLE,
        "policies": {},
        "timing": {"online": "wall seconds around dispatch only", "solver_threads": 1,
                   "parallel": True, "per_trajectory_wall_limit_sec": None},
        "amil_selection": "minimum mean regret on canonical E1; choose one fixed variant across panels",
    }
    for tier in TIERS:
        paths = paths_for(tier)
        protocol["bounds"][tier] = bounds_for(tier, paths)
        protocol["instances"][tier] = {
            name: {f: historical.sha(path / f) for f in ("meta.json", "arrays.npz")}
            for name, path in paths.items()
        }
    for m, file in historical.AGENT_FILES.items():
        protocol["policies"][m] = {str(file.relative_to(historical.REPO)): historical.sha(file)}
    for m, path in historical.V7_DIRS.items():
        protocol["policies"][m] = {
            str(f.relative_to(historical.REPO)): historical.sha(f)
            for f in (path/"presolve.py", path/"dispatch.py")
        }
    from experiments.v7_679_paper.evaluation import _baseline_source_files
    for m in (*BASELINES, *AMIL):
        protocol["policies"][m] = {str(f.relative_to(historical.REPO)): historical.sha(f)
                                   for f in _baseline_source_files(m)}
    for path, h in historical.EXPECTED.items():
        assert historical.sha(path) == h, path
    simulator = historical.STATIC/"src/base_algorithm/jasin_sinha/simulator.py"
    protocol["simulator_sha256"] = historical.sha(simulator)
    file = root/"protocol.json"
    if file.is_file():
        assert read_json(file) == json.loads(json.dumps(protocol))
    else:
        historical.atomic_json(file, protocol)
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("max-agents", "high-agents", "baselines", "amil"))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    root = args.work_dir.resolve()
    with RunLock(root / "locks" / args.group):
        protocol = prepare_root(root)
        tasks = []
        tiers = (args.group.split("-", 1)[0],) if args.group.endswith("-agents") else tuple(TIERS)
        for tier in tiers:
            for name, path in paths_for(tier).items():
                bound = protocol["bounds"][tier][name]
                if args.group.endswith("-agents"):
                    tasks.extend((root, tier, path, bound, m, (seed,))
                                 for m in STANDALONE for seed in historical.ARRIVAL_SEEDS)
                elif args.group == "amil":
                    tasks.append((root, tier, path, bound, "amil", historical.ARRIVAL_SEEDS))
                else:
                    tasks.extend((root, tier, path, bound, m, historical.ARRIVAL_SEEDS)
                                 for m in (*historical.V7_DIRS, *BASELINES))
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
            pending = {pool.submit(run_task, *row): row for row in tasks}
            for i, future in enumerate(as_completed(pending), 1):
                future.result()
                print(f"{args.group}: {i}/{len(tasks)} tasks settled", flush=True)
        historical.atomic_json(root/f"{args.group}.json", dict(state="finished", tasks=len(tasks)))


if __name__ == "__main__":
    main()
