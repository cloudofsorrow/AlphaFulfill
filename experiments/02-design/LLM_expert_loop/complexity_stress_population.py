"""Evaluate every surviving candidate on the fixed 5-instance, 10-seed panels."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import math
import multiprocessing as mp
from pathlib import Path
import random
from statistics import fmean

import complexity_stress_expert as stress
from experiment_store import RunLock, atomic_json, read_json
from static.src.utils.process_timeout import with_process_timeout


OUTPUT = stress.OUTPUT.with_name("scale-5x10-population")
TIERS = ("basic", *stress.SCALES)


def populations():
    members, code_pairs = [], {}
    for label, (source, method) in stress.SOURCES.items():
        expected = {int(row["generation"]): int(row["population_size"])
                    for row in stress.records(source / "generation_best_cost.csv") if row["method"] == method
                    and int(row["generation"]) in stress.NODES and row["status"] == "ok"}
        counts, seen = Counter(), set()
        for row in stress.records(source / "candidates.csv"):
            generation = int(row["generation"])
            if row["method"] != method or generation not in stress.NODES:
                continue
            candidate = int(row["candidate_id"])
            if (generation, candidate) in seen:
                raise ValueError(f"duplicate candidate {label} g{generation:03d} #{candidate}")
            seen.add((generation, candidate))
            key = row["code_key"]
            codes = {stage: (source / "code" / key / f"{stage}.py").read_text()
                     for stage in ("presolve", "dispatch")}
            if stress.replay.digest(codes) != key:
                raise ValueError(f"code digest mismatch for {label} g{generation:03d} #{candidate}")
            code_pairs[key] = codes
            counts[generation] += 1
            members.append(dict(method=label, generation=generation, candidate_id=candidate,
                                code_key=key, source=str(source)))
        if set(expected) != set(stress.NODES) or counts != expected:
            raise ValueError(f"incomplete population for {label}: {counts}, expected {expected}")
    return members, code_pairs


@with_process_timeout(timeout_param="timeout_seconds")
def presolve(code, instance_path, cache_dir, *, timeout_seconds):
    import numpy as np
    from static.src.evolve_v7.artifacts import DEFAULT_MAX_ARTIFACT_BYTES
    from static.src.evolve_v7.evaluator import PresolveCache
    from static.src.scenarios.jasin_sinha import Instance

    random.seed(0)
    np.random.seed(0)
    result = PresolveCache(cache_dir).get_or_compute(
        code, Instance.load(instance_path), max_artifact_bytes=DEFAULT_MAX_ARTIFACT_BYTES)
    if not result.ok:
        raise RuntimeError(result.error)


def seeds_complete(record):
    return (record["status"] == "ok" and tuple(row["seed"] for row in record["tests"]) == stress.ARRIVAL_SEEDS
            and all(math.isfinite(row["cost"]) for row in record["tests"]))


def evaluate_all(output, code_pairs, paths, workers, timeout):
    candidates_by_presolve = defaultdict(list)
    for key, pair in code_pairs.items():
        candidates_by_presolve[pair["presolve"]].append(key)
    total = len(paths) * len(code_pairs)
    results, failures = {}, {}
    tasks, ready = deque(), deque()
    reused = 0
    for name in sorted(paths, key=lambda name: -TIERS.index(name.split("_")[0])):
        for code, keys in candidates_by_presolve.items():
            missing = []
            for key in keys:
                filename = f"{key}-{name}.json"
                cached = output / "cache" / filename
                if cached.is_file():
                    record = read_json(cached)
                elif (stress.OUTPUT / "cache" / filename).is_file():
                    record = read_json(stress.OUTPUT / "cache" / filename)
                    reused += 1
                else:
                    missing.append(key)
                    continue
                if not seeds_complete(record):
                    raise ValueError(f"incomplete cached result for {filename}")
                results[key, name] = record
            if missing:
                tasks.append((name, code, missing))
    print(f"{total} policy-instance batches, {reused} from the previous panel, "
          f"{len(results)} cached in total, {len(tasks)} presolve groups queued", flush=True)

    def progress():
        complete_by_tier = Counter(name.split("_")[0] for _, name in results)
        atomic_json(output / "progress.json", dict(total=total, completed=len(results), failed=len(failures),
                                                   complete_by_tier=complete_by_tier))

    progress()
    last_report = len(results)
    cache_dir = output / "presolve_cache"
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        active = {}
        while tasks or ready or active:
            while len(active) < workers and (tasks or ready):
                if ready:
                    name, key = ready.popleft()
                    f = pool.submit(stress.evaluate, key, code_pairs[key], paths[name],
                                    output / "cache" / f"{key}-{name}.json", timeout, cache_dir)
                    active[f] = (name, [key], "dispatch")
                else:
                    name, code, keys = tasks.popleft()
                    f = pool.submit(presolve, code, paths[name], cache_dir, timeout_seconds=timeout)
                    active[f] = (name, keys, "presolve")
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for f in done:
                name, keys, stage = active.pop(f)
                try:
                    result = f.result()
                    if stage == "presolve":
                        ready.extend((name, key) for key in keys)
                    else:
                        results[keys[0], name] = result
                except Exception as exc:
                    for key in keys:
                        failures[key, name] = f"{stage}: {exc}"
                    print(f"{stage} failed on {name} for {len(keys)} code pairs: {exc}", flush=True)
            if len(results) - last_report >= 15:
                progress()
                last_report = len(results)
                print(f"{len(results)}/{total} policy-instance batches finished, {len(failures)} failed", flush=True)
    progress()
    return results, failures


def summarize(output, members, paths, bounds, results, failures):
    cases, candidates, groups = [], [], defaultdict(list)
    for member in members:
        key = member["code_key"]
        for tier in TIERS:
            rows, errors = [], []
            for name in paths:
                if not name.startswith(f"{tier}_"):
                    continue
                if (key, name) in failures:
                    errors.append(f"{name}: {failures[key, name]}")
                if (key, name) in results:
                    rows.extend(dict(**member, tier=tier, instance=name, dlp=bounds[name]["cost"], **row)
                                for row in results[key, name]["tests"])
            cases.extend(rows)
            complete = len(rows) == len(stress.INSTANCE_SEEDS) * len(stress.ARRIVAL_SEEDS)
            summary = dict(**member, tier=tier, status="ok" if complete else "failed",
                           complete_cases=len(rows), error=" | ".join(errors),
                           mean_test_cost=fmean(r["cost"] for r in rows) if complete else None,
                           mean_cost_over_dlp=fmean(r["cost"] / r["dlp"] for r in rows) if complete else None,
                           mean_excess_regret_pct=fmean(100 * (r["cost"] / r["dlp"] - 1) for r in rows)
                           if complete else None)
            candidates.append(summary)
            groups[member["method"], member["generation"], tier].append(summary)
    winners = []
    for (method, generation, tier), rows in groups.items():
        good = [row for row in rows if row["status"] == "ok"]
        best = min(good, key=lambda row: (row["mean_test_cost"], row["candidate_id"])) if good else {}
        winners.append(dict(method=method, generation=generation, tier=tier, population_size=len(rows),
                            successful_candidates=len(good), failed_candidates=len(rows) - len(good),
                            **{f: best.get(f) for f in ("candidate_id", "code_key", "mean_test_cost",
                                                       "mean_cost_over_dlp", "mean_excess_regret_pct")}))
    for name, rows in (("tests", cases), ("candidate_summary", candidates), ("node_summary", winners)):
        if rows:
            stress.replay.write_csv(output / f"{name}.csv", rows, list(rows[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    if min(args.workers, args.timeout) < 1:
        parser.error("workers and timeout must be positive")
    output = args.output.resolve()
    (output / "cache").mkdir(parents=True, exist_ok=True)
    with RunLock(output):
        members, code_pairs = populations()
        paths, dimensions = stress.generate_instances()
        previous = read_json(stress.OUTPUT / "protocol.json")
        expected = dict(arrival_seeds=list(stress.ARRIVAL_SEEDS), instance_dimensions=dimensions,
                        simulator_source_sha256=stress.replay.source_fingerprint(), no_counterfactuals=True)
        if any(previous[key] != value for key, value in expected.items()):
            raise ValueError("the fixed panel or simulator differs from the previous 5×10 evaluation")
        protocol = dict(**expected, members=members, metric="minimum per-candidate mean test cost within each tier")
        signature = stress.replay.digest(protocol)
        manifest = output / "protocol.json"
        if manifest.is_file() and read_json(manifest)["signature"] != signature:
            raise ValueError("the population protocol differs from the existing output")
        atomic_json(manifest, dict(**protocol, signature=signature))
        stress.replay.write_csv(output / "instance_dimensions.csv", dimensions, list(dimensions[0]))
        bounds = read_json(stress.OUTPUT / "dlp_bounds.json")
        print(f"{len(members)} population entries, {len(code_pairs)} distinct code pairs, "
              f"{len(paths)} instances × {len(stress.ARRIVAL_SEEDS)} seeds, {args.workers} workers", flush=True)
        results, failures = evaluate_all(output, code_pairs, paths, args.workers, args.timeout)
        summarize(output, members, paths, bounds, results, failures)
        if failures:
            raise SystemExit(f"Results at {output}; {len(failures)} policy-instance failures")
        print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    main()
