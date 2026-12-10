"""E4 frozen-presolve policies under a demand shift in the final 20%."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from static.src.base_algorithm.jasin_sinha.dlp import solve_dlp
from static.src.base_algorithm.jasin_sinha.simulator import simulate
from static.src.scenarios.jasin_sinha import Instance

from experiments.v7_679_paper.config import ARRIVAL_SEEDS, E4_DIR
from experiments.v7_679_paper.evaluation import (
    aggregate,
    algorithm_source_sha256,
    merge_resume,
    prepare_algorithm,
    read_csv,
    result_path,
    sha256_tree,
    simulation_metrics,
    stable_policy_seed,
    write_csv,
)
from experiments.v7_679_paper.schema import E4_EXTRA_FIELDS, SEED_RESULT_FIELDS


DEFAULT_ALGORITHMS = ("v7_00679", "dpfc", "dilate", "amil_nu_0")
SHOCKS = (
    "volume_up", "volume_down", "single_to_multi", "multi_to_single",
    "hot_item", "region_shift",
)


def _renormalize(lam: np.ndarray, target: float) -> tuple[np.ndarray, float]:
    lam = np.maximum(np.asarray(lam, dtype=float), 0.0)
    total = float(lam.sum())
    if total > 0:
        lam *= target / total
    return lam, 1.0 - target


def shock_demand(inst: Instance, shock: str) -> tuple[np.ndarray, float]:
    base = np.asarray(inst.lam, dtype=float)
    rate = float(base.sum())
    out = base.copy()
    sizes = np.array([len(q) for q in inst.order_types])
    if shock == "volume_up":
        return _renormalize(out, min(0.98, 1.3 * rate))
    if shock == "volume_down":
        return _renormalize(out, 0.7 * rate)
    if shock in {"single_to_multi", "multi_to_single"}:
        source = sizes == (1 if shock == "single_to_multi" else sizes.max())
        target = sizes == (sizes.max() if shock == "single_to_multi" else 1)
        for j in range(inst.n_regions):
            moved = 0.5 * float(out[source, j].sum())
            out[source, j] *= 0.5
            weights = out[target, j]
            if float(weights.sum()) <= 0:
                out[target, j] += moved / max(int(target.sum()), 1)
            else:
                out[target, j] += moved * weights / float(weights.sum())
        return _renormalize(out, rate)
    if shock == "hot_item":
        real_stock = np.asarray(inst.S, dtype=float)[1:].sum(axis=0)
        hot = int(np.argmin(real_stock))
        mask = np.array([hot in q for q in inst.order_types])
        out[mask, :] *= 2.5
        return _renormalize(out, rate)
    if shock == "region_shift":
        out[:, [0, -1]] = out[:, [-1, 0]]
        return _renormalize(out, rate)
    raise ValueError(shock)


def _draw(lam: np.ndarray, lam0: float, periods: int, rng: np.random.Generator) -> np.ndarray:
    probs = np.concatenate([[lam0], lam.ravel()])
    probs = probs / probs.sum()
    return rng.choice(len(probs), size=periods, p=probs).astype(np.int64) - 1


def arrival_stream(inst: Instance, shock: str, seed: int, shock_time: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    shock_lam, shock_lam0 = shock_demand(inst, shock)
    return np.concatenate([
        _draw(inst.lam, inst.lam0, shock_time, rng),
        _draw(shock_lam, shock_lam0, inst.T - shock_time, rng),
    ])


def _piecewise_dlp(inst: Instance, shock: str, shock_time: int) -> float:
    lam1, lam01 = shock_demand(inst, shock)
    w = shock_time / inst.T
    effective = dataclasses.replace(
        inst,
        lam=w * np.asarray(inst.lam) + (1.0 - w) * lam1,
        lam0=w * float(inst.lam0) + (1.0 - w) * lam01,
    )
    return float(solve_dlp(effective, output_flag=0, threads=1).optimal_cost)


def _piecewise_dlp_worker(path_text: str, shock: str) -> tuple[str, float]:
    inst = Instance.load(Path(path_text))
    return inst.meta["name"], _piecewise_dlp(inst, shock, int(round(0.8 * inst.T)))


def _evaluate_worker(task: dict) -> list[dict]:
    """One parallel unit: one instance/algorithm/shock and its pending streams."""
    path = Path(task["path"])
    entry = task["entry"]
    algorithm = task["algorithm"]
    shock = task["shock"]
    seeds = tuple(int(seed) for seed in task["arrival_seeds"])
    inst = Instance.load(path)
    shock_time = int(round(0.8 * inst.T))
    prepared = prepare_algorithm(algorithm, inst, solver_threads=1)
    instance_hash = sha256_tree(path)
    rows = []

    for seed in seeds:
        dispatch_sec = 0.0

        def timed(q, j, S, rng, t):
            nonlocal dispatch_sec
            start = time.perf_counter()
            allocation = prepared.dispatcher(q, j, S, rng, t)
            dispatch_sec += time.perf_counter() - start
            return allocation

        sim = simulate(
            inst, timed, policy_name=algorithm, pass_period=True,
            record_trace=True, record_orders=True,
            arrival_seed=seed,
            policy_seed=stable_policy_seed(seed, algorithm),
            arrival_stream=arrival_stream(inst, shock, seed, shock_time),
        )
        records = sim.order_records or []
        post = [record for record in records if int(record["t"]) >= shock_time]
        post_units = sum(int(record["n_items"]) for record in post)
        post_fict = sum(int(record["n_fict_units"]) for record in post)
        pre_cost = float(np.asarray(sim.per_period_cost)[:shock_time].sum())
        post_cost = float(np.asarray(sim.per_period_cost)[shock_time:].sum())
        key = (
            f"E4|{entry['name']}|{shock}|{algorithm}|{seed}|"
            f"{prepared.source_sha256}|{instance_hash}"
        )
        rows.append({
            "run_id": hashlib.sha256(key.encode()).hexdigest()[:20],
            "experiment": "E4", "scenario": entry["scenario"],
            "instance_name": entry["name"], "instance_seed": entry["instance_seed"],
            "arrival_seed": seed, "algorithm_id": algorithm,
            "algorithm_source": prepared.algorithm_source,
            "source_sha256": prepared.source_sha256,
            "instance_sha256": instance_hash,
            "horizon_periods": inst.T, "n_regions": inst.n_regions,
            "n_real_facilities": inst.n_facilities - 1,
            "n_items": inst.n_items,
            "max_order_size": max(map(len, inst.order_types)),
            "cost": sim.total_cost, "dlp_cost": task["dlp_cost"],
            "regret_vs_dlp": sim.total_cost / task["dlp_cost"],
            **simulation_metrics(sim, inst),
            "dispatch_total_sec": dispatch_sec,
            "dispatch_ms_per_order": 1000.0 * dispatch_sec / max(sim.n_arrivals, 1),
            "offline_solve_sec": prepared.offline_solve_sec,
            "offline_policy_build_sec": prepared.offline_policy_build_sec,
            "offline_total_sec": prepared.offline_total_sec,
            "status": "ok", "error_type": "",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "shock_type": shock, "shock_time": shock_time,
            "pre_cost": pre_cost, "post_cost": post_cost,
            "post_cost_per_order": post_cost / max(len(post), 1),
            "post_fictitious_unit_rate": post_fict / max(post_units, 1),
        })
    return rows


def run(
    *,
    algorithms: tuple[str, ...] = DEFAULT_ALGORITHMS,
    arrival_seeds: tuple[int, ...] = ARRIVAL_SEEDS,
    shocks: tuple[str, ...] = SHOCKS,
    processes: int = 1,
    resume: bool = False,
    dry_run: bool = False,
) -> list[dict]:
    manifest = json.loads((E4_DIR / "manifest.json").read_text(encoding="utf-8"))
    if dry_run:
        for shock in shocks:
            for entry in manifest["instances"]:
                for algorithm in algorithms:
                    print(f"E4 {shock} {entry['name']} {algorithm} seeds={len(arrival_seeds)}")
        return []

    out_dir = result_path("E4")
    raw_path = out_dir / "raw" / "seed_results.csv"
    rows = read_csv(raw_path) if resume else []
    source_hashes = {algorithm: algorithm_source_sha256(algorithm) for algorithm in algorithms}
    if resume:
        rows = [
            row for row in rows
            if row.get("algorithm_id") not in source_hashes
            or row.get("source_sha256") == source_hashes[row["algorithm_id"]]
        ]
    done = {
        (
            row.get("instance_name"), row.get("shock_type"),
            int(row.get("arrival_seed", -1)), row.get("algorithm_id"),
            row.get("source_sha256"), row.get("instance_sha256"),
        )
        for row in rows if row.get("status") == "ok"
    }
    instance_hashes = {
        entry["name"]: sha256_tree(Path(entry["path"]))
        for entry in manifest["instances"]
    }

    workers = max(1, int(processes))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        # Shocks are deliberately serial. Work within one shock is parallel.
        for shock_index, shock in enumerate(shocks, 1):
            pending_by_pair = {}
            for entry in manifest["instances"]:
                for algorithm in algorithms:
                    pending = tuple(
                        seed for seed in arrival_seeds
                        if (
                            entry["name"], shock, int(seed), algorithm,
                            source_hashes[algorithm], instance_hashes[entry["name"]],
                        ) not in done
                    )
                    if pending:
                        pending_by_pair[(entry["name"], algorithm)] = pending

            if not pending_by_pair:
                print(f"E4 shock [{shock_index}/{len(shocks)}] {shock} (complete)", flush=True)
                continue

            needed = [
                entry for entry in manifest["instances"]
                if any(name == entry["name"] for name, _ in pending_by_pair)
            ]
            dlp_futures = {
                pool.submit(_piecewise_dlp_worker, entry["path"], shock): entry["name"]
                for entry in needed
            }
            dlp = {}
            for future in as_completed(dlp_futures):
                name, value = future.result()
                dlp[name] = value

            futures = {}
            for entry in manifest["instances"]:
                for algorithm in algorithms:
                    pending = pending_by_pair.get((entry["name"], algorithm))
                    if pending:
                        task = {
                            "path": entry["path"], "entry": entry,
                            "algorithm": algorithm, "shock": shock,
                            "arrival_seeds": pending, "dlp_cost": dlp[entry["name"]],
                        }
                        futures[pool.submit(_evaluate_worker, task)] = (entry["name"], algorithm)

            completed = 0
            for future in as_completed(futures):
                candidate = future.result()
                rows = merge_resume(rows, candidate)
                write_csv(raw_path, rows, SEED_RESULT_FIELDS + E4_EXTRA_FIELDS)
                done.update(
                    (
                        row["instance_name"], row["shock_type"], int(row["arrival_seed"]),
                        row["algorithm_id"], row["source_sha256"], row["instance_sha256"],
                    )
                    for row in candidate
                )
                completed += 1
                name, algorithm = futures[future]
                print(
                    f"E4 shock [{shock_index}/{len(shocks)}] {shock}: "
                    f"{completed}/{len(futures)} {name} @ {algorithm} "
                    f"({len(candidate)} seed(s))",
                    flush=True,
                )

    report()
    return rows


def report() -> list[dict]:
    out_dir = result_path("E4")
    rows = read_csv(out_dir / "raw" / "seed_results.csv")
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["shock_type"], []).append(row)
    output = []
    for shock, group in sorted(grouped.items()):
        for item in aggregate(group):
            selected = [row for row in group if row["algorithm_id"] == item["algorithm_id"]]
            item.update(
                shock_type=shock,
                mean_post_cost=sum(float(row["post_cost"]) for row in selected) / len(selected),
                mean_post_cost_per_order=sum(float(row["post_cost_per_order"]) for row in selected) / len(selected),
                mean_post_fictitious_unit_rate=(
                    sum(float(row["post_fictitious_unit_rate"]) for row in selected) / len(selected)
                ),
            )
            output.append(item)
    write_csv(out_dir / "aggregate" / "shock_algorithm_summary.csv", output)
    return output
