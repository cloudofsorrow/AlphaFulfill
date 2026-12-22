"""Replay the four saved population curves on the main-table Basic panel."""

from __future__ import annotations

import argparse
import ast
import copy
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import sys
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from statistics import fmean

import compare_test_populations as replay
from compare_codex_batches import load_batches
import plot_population_test_regret as prior

from experiments.v7_679_paper.config import ARRIVAL_SEEDS
from experiments.v7_679_paper.evaluation import stable_policy_seed

ROOT = replay.ROOT
OUT = prior.OUT.with_name("population-test-regret-main-table")
TABLE = ROOT / "experiments/results/v7_679_paper/E1_main_table/raw/main_table_appended_seed_results.csv"
PANEL = {f"basic_{n:03d}": ROOT / f"static/data/instances/basic_test20/basic_{n:03d}" for n in range(81, 86)}
SEED_NAMES = {"astra_deepseek": "astra_00513", "deepseek_astra": "v7_00679",
              "human": "v7_00679", "codex": "codex"}
SCALE = prior.REVERSE / "analysis/cross-model-study/scale-5x10-population"


def read_main_table():
    rows = [r for r in prior.read_rows(TABLE) if r["panel"] == "basic" and r["status"] == "ok"]
    baseline = {(r["instance"], int(r["arrival_seed"])): r for r in rows if r["algorithm_id"] == "codex"}
    assert baseline.keys() == {(p, s) for p in PANEL for s in ARRIVAL_SEEDS}
    return rows, baseline


def load_codes(members, protocol):
    codes = {}
    codex_members, codex_jobs = load_batches(OUT, protocol, replay.digest(protocol))
    assert {r["code_key"] for r in codex_members} == {r["code_key"] for r in members if r["series"] == "codex"}
    codes.update({r["code_key"]: r["codes"] for r in codex_jobs.values()})
    for r in members:
        key = r["code_key"]
        if key in codes:
            continue
        directory = prior.HERE / r["archive"] / "code" / key
        if directory.is_dir():
            codes[key] = {stage: (directory / f"{stage}.py").read_text() for stage in ("presolve", "dispatch")}
    if set(codes) != {r["code_key"] for r in members}:
        run = prior.REVERSE / "runs/astra-deepseek-001"
        with (run / "events.jsonl").open() as source:
            commit = next(e["payload"] for line in source if (e := json.loads(line))["type"] == "checkpoint_committed"
                          and e["payload"]["iteration"] == 19 and e["payload"]["phase"] == "generation_complete")
        path = run / commit["path"]
        assert replay.sha256(path) == commit["sha256"]
        for individual in json.loads(path.read_text())["population"]:
            pair = replay.pair_codes(individual)
            codes[replay.digest(pair)] = pair
    assert set(codes) == {r["code_key"] for r in members}
    assert all(k == replay.digest(v) for k, v in codes.items())
    return codes


@lru_cache(maxsize=None)
def deterministic(code):
    """Conservatively reject recorded reuse where dispatch reads a random source."""
    tree = ast.parse(code)
    return not any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                   and n.id in {"rng", "random"} or
                   isinstance(n, ast.Attribute) and n.attr in {"random", "default_rng"}
                   for n in ast.walk(tree))


@lru_cache(maxsize=None)
def instance(name):
    from static.src.scenarios.jasin_sinha import Instance
    return Instance.load(PANEL[name])


def run_trial(code_key, codes, name, seed_name, reference):
    import numpy as np
    import scipy.optimize
    from static.src.base_algorithm.jasin_sinha.simulator import simulate
    from static.src.evolve_v7.evaluator import PresolveCache
    from static.src.evolve_v7.interface import make_dispatcher

    normal_linprog = scipy.optimize.linprog

    def single_thread_linprog(*args, **kwargs):
        kwargs["options"] = {**(kwargs.get("options") or {}), "threads": 1}
        return normal_linprog(*args, **kwargs)

    scipy.optimize.linprog = single_thread_linprog
    warnings.filterwarnings("ignore", message="Unrecognized options detected:.*threads")
    random.seed(0)
    np.random.seed(0)
    inst = instance(name)
    try:
        # Presolve is evaluated with the same artifact limit as the main table.
        cache = PresolveCache(OUT / "presolve_cache")
        result = cache.get_or_compute(codes["presolve"], inst)
        if not result.ok:
            raise RuntimeError(result.error)
        rows = []
        for seed in ARRIVAL_SEEDS:
            dispatch = make_dispatcher(codes["dispatch"], inst, result.artifact)
            sim = simulate(inst, dispatch, pass_period=True, record_orders=True, arrival_seed=seed,
                           policy_seed=stable_policy_seed(seed, seed_name))
            assert sim.n_arrivals == int(reference[seed]["arrivals"])
            assert sim.n_units == int(reference[seed]["units"])
            if not math.isfinite(sim.total_cost):
                raise ValueError("nonfinite cost")
            rows.append(dict(seed=seed, cost=sim.total_cost, arrivals=sim.n_arrivals))
        return dict(status="ok", rows=rows, source="main_table_replay")
    except Exception as exc:
        return dict(status="failed", rows=[], error=f"{type(exc).__name__}: {exc}")
    finally:
        scipy.optimize.linprog = normal_linprog


def safe_main_cache(main_rows, baseline, members, codes):
    reuse = {}
    by_code = defaultdict(set)
    for r in members:
        by_code[r["code_key"]].add(SEED_NAMES[r["series"]])
    if (SCALE / "tests.csv").is_file():
        old = json.loads((SCALE / "protocol.json").read_text())
        assert tuple(old["arrival_seeds"]) == ARRIVAL_SEEDS
        for row in old["instance_dimensions"]:
            if row["tier"] == "basic":
                files = {f: replay.sha256(PANEL[row["instance"]] / f) for f in ("meta.json", "arrays.npz")}
                assert replay.digest(files) == row["instance_sha256"]
        nested = defaultdict(dict)
        for r in prior.read_rows(SCALE / "tests.csv"):
            key = r["code_key"]
            if r["tier"] != "basic" or key not in by_code or not deterministic(codes[key]["dispatch"]):
                continue
            name, seed = r["instance"], int(r["seed"])
            ref = baseline[name, seed]
            assert int(r["n_arrivals"]) == int(ref["arrivals"])
            assert math.isclose(float(r["dlp"]), float(ref["dlp_cost"]), rel_tol=1e-12)
            datum = dict(seed=seed, cost=float(r["cost"]), arrivals=int(r["n_arrivals"]))
            assert seed not in nested[key, name] or nested[key, name][seed] == datum
            nested[key, name][seed] = datum
        for (key, name), trial in nested.items():
            if trial.keys() == set(ARRIVAL_SEEDS):
                for seed_name in by_code[key]:
                    reuse[key, name, seed_name] = dict(status="ok", rows=list(trial.values()),
                                                        source="prior_population_basic_5x10")
    # Match the archived main-table rows to the original policy snapshots.
    anchors = {
        "codex": next(r["code_key"] for r in members if r["candidate_id"] == "g07-terminal_fast"),
        "astra_00513": next(r["code_key"] for r in members
                           if r["series"] == "astra_deepseek" and r["candidate_id"] == "513"),
    }
    # The published V7 code is reused only when its full P/D code hash matches.
    v7 = ROOT / "static/src/base_algorithm/our_method_e1"
    key = replay.digest({k: (v7 / f"{k}.py").read_text() for k in ("presolve", "dispatch")})
    if key in codes:
        anchors["v7_00679"] = key
    for method, key in anchors.items():
        for name in PANEL:
            rows = [dict(seed=int(r["arrival_seed"]), cost=float(r["total_cost"]), arrivals=int(r["arrivals"]))
                    for r in main_rows if r["instance"] == name and r["algorithm_id"] == method]
            assert {r["seed"] for r in rows} == set(ARRIVAL_SEEDS)
            reuse[key, name, method] = dict(status="ok", rows=rows, source="main_table")
    return reuse


def write_table(output, members, results, baseline):
    from plot_population_main_table import render
    candidate_rows, test_rows = [], []
    groups = defaultdict(list)
    for r in members:
        key = r["code_key"]
        seed_name = SEED_NAMES[r["series"]]
        done = [results.get((key, name, seed_name)) for name in PANEL]
        if any(d and d["status"] == "failed" for d in done):
            status = "failed"
        else:
            status = "ok" if all(done) else "pending"
        ratios = []
        for name, result in zip(PANEL, done, strict=True):
            if not result or result["status"] != "ok":
                continue
            for row in result["rows"]:
                bound = float(baseline[name, row["seed"]]["dlp_cost"])
                ratios.append(row["cost"] / bound)
                test_rows.append(dict(series=r["series"], generation=r["generation"], candidate_id=r["candidate_id"],
                                      code_key=key, instance=name, dlp=bound, **row,
                                      regret=ratios[-1], source=result["source"]))
        if status == "ok":
            assert len(ratios) == 50
        row = dict(series=r["series"], generation=int(r["generation"]), candidate_id=r["candidate_id"], code_key=key,
                   status=status, completed_cases=len(ratios), mean_regret=fmean(ratios) if status == "ok" else None,
                   error=next((x["error"] for x in done if x and x["status"] == "failed"), ""))
        candidate_rows.append(row)
        groups[row["series"], row["generation"]].append(row)
    points = []
    for (series, g), rows in sorted(groups.items()):
        ok = [r for r in rows if r["status"] == "ok"]
        pending = sum(r["status"] == "pending" for r in rows)
        best = min(ok, key=lambda r: (r["mean_regret"], r["candidate_id"])) if ok and not pending else None
        points.append(dict(series=series, generation=g, mean_regret=best["mean_regret"] if best else None,
                           candidate_id=best["candidate_id"] if best else None, population_size=len(rows),
                           successful=len(ok), failed=len(rows)-len(ok)-pending, pending=pending))
    for filename, rows in [("candidate_regret_audit.csv", candidate_rows), ("seed_results.csv", test_rows),
                           ("generation_best_regret.csv", points)]:
        if rows:
            tmp = output / (filename + ".tmp")
            with tmp.open("w", newline="") as fp:
                writer = csv.DictWriter(fp, list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            tmp.replace(output / filename)
    if all(p["pending"] == 0 and p["mean_regret"] is not None for p in points):
        render(output, points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    replay_to(args.output.resolve(), args.workers)


def replay_to(output, workers):
    output.mkdir(parents=True, exist_ok=True)
    (output / "cache").mkdir(exist_ok=True)
    with replay.RunLock(output):
        memberships = prior.read_rows(OUT / "population_membership.csv")
        reference = json.loads((prior.ASTRA / "protocol.json").read_text())
        for f, h in reference["panel_files"].items():
            name, _ = f.split("/", 1)
            assert replay.sha256(PANEL[name].parent / f) == h
        main_rows, baseline = read_main_table()
        protocol = dict(panel=reference["panel_files"], seeds=ARRIVAL_SEEDS, policy_seed_names=SEED_NAMES,
                        archived_main_table_sha256=replay.sha256(TABLE),
                        replay_source_sha256=replay.source_fingerprint())
        codes = load_codes(memberships, protocol)
        replay.atomic_json(output / "protocol.json", protocol)
        reused = safe_main_cache(main_rows, baseline, memberships, codes)
        keys = {(r["code_key"], name, SEED_NAMES[r["series"]]) for r in memberships for name in PANEL}
        results = {}
        to_run = []
        for key in sorted(keys):
            cached = output / "cache" / ("-".join(key) + ".json")
            if key in reused:
                results[key] = reused[key]
            elif cached.exists():
                results[key] = json.loads(cached.read_text())
            else:
                to_run.append(key)
        print(f"{len(memberships)} candidate memberships, {len(keys)} policy-instance jobs; "
              f"{len(results)} reused, {len(to_run)} to evaluate", flush=True)
        write_table(output, memberships, results, baseline)
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
            tasks = {pool.submit(run_trial, key, codes[key], name, policy,
                                 {s: baseline[name, s] for s in ARRIVAL_SEEDS}): (key, name, policy)
                     for key, name, policy in to_run}
            for i, task in enumerate(as_completed(tasks), 1):
                key = tasks[task]
                value = task.result()
                replay.atomic_json(output / "cache" / ("-".join(key) + ".json"), value)
                results[key] = value
                if i % 30 == 0 or i == len(tasks):
                    print(f"completed {i}/{len(tasks)} new jobs", flush=True)
                    write_table(output, memberships, results, baseline)
        write_table(output, memberships, results, baseline)


if __name__ == "__main__":
    main()
