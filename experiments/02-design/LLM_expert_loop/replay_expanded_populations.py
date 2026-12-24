"""Replay complete saved populations on Basic and on the 120/600-basket panels."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import math
import multiprocessing as mp
from pathlib import Path
import random
from shutil import copy2
from statistics import fmean
import warnings

import compare_test_populations as replay
from compare_codex_batches import DISPATCH_ADAPTER, NO_PRESOLVE
from complexity_stress_expert import dlp_bound
from expand_scale_order_types import COUNTS, INSTANCE_IDS, SCALE
from experiment_store import RunLock, atomic_json, read_json, sha256
from experiments.v7_679_paper.config import ARRIVAL_SEEDS
from experiments.v7_679_paper.evaluation import stable_policy_seed
import replay_population_main_table as basic

ROOT = replay.ROOT
OUTPUT = basic.OUT.with_name("population-test-regret-expanded")
MINIMAL = ROOT / "experiments/01-capability/E-autonomous-agent-baseline/codex-context-minimal-patience3-001"
SEED_NAMES = {**basic.SEED_NAMES, "codex": "codex_minimal"}
PANEL_LABEL = {
    "basic": "Main-table Basic 081–085",
    "high": "High 081–085 · 120 order types",
    "max": "Max 081–085 · 600 order types",
}


def freeze_minimal(output, source):
    frozen = output / "inputs/codex-minimal"
    with RunLock(frozen):
        complete = frozen / "selected.json"
        if complete.is_file():
            return
        selected = (source / "final/evaluation_id.txt").read_text().strip()
        source_rows = sorted((source / "exploration/evaluations").glob("*/result.json"))
        for result in source_rows:
            record = read_json(result)
            policy = result.with_name("policy.py")
            assert sha256(policy) == record["policy_sha256"]
            dest = frozen / "evaluations" / result.parent.name
            dest.mkdir(parents=True, exist_ok=True)
            copy2(result, dest / "result.json")
            copy2(policy, dest / "policy.py")
        row = read_json(frozen / "evaluations" / selected / "result.json")
        assert sha256(source / "final/policy.py") == row["policy_sha256"]
        copy2(source / "final/REPORT.md", frozen / "REPORT.md")
        atomic_json(complete, dict(evaluation_id=selected, count=len(source_rows)))


def population(output, tier):
    old = basic.prior.read_rows(basic.OUT / "population_membership.csv")
    members = [row for row in old if row["series"] != "codex"]
    codes = {}
    if tier != "basic":
        for row in members:
            key = row["code_key"]
            if key not in codes:
                folder = basic.prior.HERE / row["archive"] / "code" / key
                codes[key] = {stage: (folder / f"{stage}.py").read_text()
                              for stage in ("presolve", "dispatch")}
                assert replay.digest(codes[key]) == key

    source = output / "inputs/codex-minimal"
    selected = read_json(source / "selected.json")
    counts = Counter()
    for result in sorted((source / "evaluations").glob("*/result.json")):
        row = read_json(result)
        assert row["panel"] == "basic_20" and row["seed"] == 111 and row["status"] == "completed"
        assert row["timeout_seconds"] == 600 and sha256(result.with_name("policy.py")) == row["policy_sha256"]
        label = row["label"]
        generation = int(label.split("-", 1)[0][1:])
        pair = dict(presolve=NO_PRESOLVE, dispatch=result.with_name("policy.py").read_text() + "\n" + DISPATCH_ADAPTER)
        key = replay.digest(pair)
        assert row["evaluation_id"] == result.parent.name
        counts[generation] += 1
        members.append(dict(series="codex", generation=str(generation), candidate_id=row["evaluation_id"],
                            code_key=key, label=label, train_cost=row["mean_cost"]))
        codes[key] = pair
    assert set(counts) == set(range(1, 23)) and sum(counts.values()) == selected["count"] == 54
    assert any(row["candidate_id"] == selected["evaluation_id"] for row in members)
    return members, codes


def panel_paths(tier):
    if tier == "basic":
        return basic.PANEL
    return {f"{tier}_{i:03d}": SCALE / tier / f"{tier}_{i:03d}" for i in INSTANCE_IDS}


@lru_cache(maxsize=15)
def load_instance(path):
    from static.src.scenarios.jasin_sinha import Instance
    return Instance.load(path)


@lru_cache(maxsize=15)
def arrivals(path, seed):
    import numpy as np
    from static.src.base_algorithm.jasin_sinha.simulator import _draw_arrival_stream

    inst = load_instance(path)
    stream = _draw_arrival_stream(inst, inst.T, np.random.default_rng(seed))
    present = stream[stream >= 0]
    sizes = np.asarray([len(basket) for basket in inst.order_types])
    return stream, len(present), int(sizes[present // inst.n_regions].sum())


def run_trial(codes, path, family, seeds, cache):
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
    try:
        random.seed(0)
        np.random.seed(0)
        inst = load_instance(path)
        artifact = None
        if codes["presolve"] != NO_PRESOLVE:
            result = PresolveCache(cache).get_or_compute(codes["presolve"], inst)
            if not result.ok:
                raise RuntimeError(result.error)
            artifact = result.artifact

        rows = []
        for seed in seeds:
            stream, n_arrivals, n_units = arrivals(path, seed)
            dispatch = make_dispatcher(codes["dispatch"], inst, artifact)
            sim = simulate(inst, dispatch, pass_period=True, arrival_stream=stream,
                           policy_seed=stable_policy_seed(seed, family))
            if (sim.n_arrivals, sim.n_units) != (n_arrivals, n_units) or not math.isfinite(sim.total_cost):
                raise ValueError("invalid replay cost or arrival stream")
            rows.append(dict(seed=seed, cost=sim.total_cost, arrivals=n_arrivals, units=n_units))
        return dict(status="ok", rows=rows)
    except Exception as exc:
        return dict(status="failed", rows=[], error=f"{type(exc).__name__}: {exc}")
    finally:
        scipy.optimize.linprog = normal_linprog


def archived_basic(paths):
    _, baseline = basic.read_main_table()
    old_protocol = read_json(basic.OUT / "protocol.json")
    for relative, checksum in old_protocol["panel"].items():
        name, filename = relative.split("/", 1)
        assert sha256(paths[name] / filename) == checksum
    raw = defaultdict(list)
    audits = {}
    for row in basic.prior.read_rows(basic.OUT / "seed_results.csv"):
        if row["series"] != "codex":
            raw[row["series"], row["generation"], row["candidate_id"]].append(row)
    for row in basic.prior.read_rows(basic.OUT / "candidate_regret_audit.csv"):
        if row["series"] != "codex":
            audits[row["series"], row["generation"], row["candidate_id"]] = row
    return ({name: float(baseline[name, ARRIVAL_SEEDS[0]]["dlp_cost"]) for name in paths}, raw, audits)


def write_results(output, tier, members, paths, bounds, outcomes, old_raw, old_audits, *,
                  final=False, partial_figure=False, seed_names=SEED_NAMES,
                  codex_label="Codex Minimal (g22 run)", four_runs_only=False):
    from plot_population_main_table import render

    candidates, seeds = [], []
    by_generation = defaultdict(list)
    for row in members:
        series, generation, cid, key = (row[k] for k in ("series", "generation", "candidate_id", "code_key"))
        identity = dict(series=series, generation=generation, candidate_id=cid, code_key=key)
        existing = old_audits.get((series, generation, cid))
        if existing is not None:
            observations = old_raw[series, generation, cid]
            assert existing["code_key"] == key
            seeds.extend({**r, "units": "", "source": "archived_basic"} for r in observations)
            status, error = existing["status"], existing["error"]
            ratios = [float(r["regret"]) for r in observations]
        else:
            ratios, errors, pending = [], [], 0
            parts = [(seed,) for seed in ARRIVAL_SEEDS] if series == "codex" else [ARRIVAL_SEEDS]
            for name in paths:
                dlp = bounds[name]
                for part in parts:
                    result = outcomes.get((key, name, seed_names[series], part))
                    if result is None:
                        pending += 1
                        continue
                    if result["status"] == "failed":
                        errors.append(f'{name}/{part[0]}: {result["error"]}')
                        continue
                    for trial in result["rows"]:
                        ratio = trial["cost"] / dlp
                        ratios.append(ratio)
                        seeds.append(dict(**identity, instance=name, dlp=dlp, **trial,
                                          regret=ratio, source="expanded_panel_replay"))
            status = "pending" if pending else "failed" if errors else "ok"
            error = " | ".join(dict.fromkeys(errors))
        if status == "ok":
            assert len(ratios) == len(paths) * len(ARRIVAL_SEEDS)
        entry = dict(**identity, label=row.get("label", ""), train_cost=row.get("train_cost", ""),
                     status=status, completed_cases=len(ratios), mean_regret=fmean(ratios) if status == "ok" else None,
                     error=error)
        candidates.append(entry)
        by_generation[series, int(generation)].append(entry)
    points = []
    for (series, generation), population in sorted(by_generation.items()):
        valid = [r for r in population if r["status"] == "ok"]
        best = min(valid, key=lambda r: (r["mean_regret"], r["candidate_id"])) if valid else None
        points.append(dict(series=series, generation=generation, mean_regret=best["mean_regret"] if best else None,
                           candidate_id=best["candidate_id"] if best else None, population_size=len(population),
                           successful=len(valid), failed=sum(r["status"] == "failed" for r in population),
                           pending=sum(r["status"] == "pending" for r in population)))
    if partial_figure:
        render(output, points, panel_label=PANEL_LABEL[tier], codex_label=codex_label,
               codex_zero_based=True, partial=True, four_runs_only=four_runs_only)
        return
    for name, rows in (("candidate_regret_audit.csv", candidates), ("seed_results.csv", seeds),
                       ("generation_best_regret.csv", points)):
        if not rows:
            continue
        dest = output / name
        tmp = dest.with_suffix(".tmp")
        replay.write_csv(tmp, rows, list(rows[-1]) if name == "seed_results.csv" else list(rows[0]))
        tmp.replace(dest)
    if final:
        assert all(not r["pending"] for r in points)
        render(output, points, panel_label=PANEL_LABEL[tier], codex_label=codex_label,
               codex_zero_based=True, four_runs_only=four_runs_only)


def result_path(folder, key, name, family, part):
    return folder / f"{name}-{family}-{key}-{part[0]}.json"


def preview(tier, output):
    directory = output / tier
    saved = read_json(directory / "protocol.json")
    members, paths = saved["populations"], panel_paths(tier)
    bounds = read_json(directory / "dlp_bounds.json")
    _, old_raw, old_audits = archived_basic(paths) if tier == "basic" else (None, {}, {})
    outcomes = {}
    for row in members:
        series, key = row["series"], row["code_key"]
        if tier == "basic" and series != "codex":
            continue
        family = SEED_NAMES[series]
        parts = [(seed,) for seed in ARRIVAL_SEEDS] if series == "codex" else [ARRIVAL_SEEDS]
        for name in paths:
            for part in parts:
                task = key, name, family, part
                if task in outcomes:
                    continue
                path = result_path(directory / "replays", *task)
                if path.is_file():
                    outcomes[task] = read_json(path)
    write_results(directory, tier, members, paths, bounds, outcomes, old_raw, old_audits,
                  partial_figure=True)
    print(f"{tier}: plotted settled generations from {len(outcomes)} saved tasks", flush=True)


def evaluate(tier, output, workers, retry_failed):
    directory = output / tier
    with RunLock(directory):
        paths = panel_paths(tier)
        for path in paths.values():
            if tier != "basic" and load_instance(path).n_order_types != COUNTS[tier][1]:
                raise ValueError(f"incorrect order catalog: {path}")
        members, codes = population(output, tier)
        protocol = dict(tier=tier, arrival_seeds=ARRIVAL_SEEDS, policy_seed_names=SEED_NAMES,
                        paths={name: str(path) for name, path in paths.items()},
                        instances={name: {f: sha256(path / f) for f in ("meta.json", "arrays.npz")}
                                   for name, path in paths.items()}, populations=members,
                        source=replay.source_fingerprint())
        descriptor = directory / "protocol.json"
        if descriptor.exists() and replay.digest(read_json(descriptor)) != replay.digest(protocol):
            raise ValueError(f"inputs changed for {directory}")
        atomic_json(descriptor, protocol)
        bounds_dir, tasks_dir = directory / "dlp", directory / "replays"
        for folder in (bounds_dir, tasks_dir):
            folder.mkdir(exist_ok=True)
        # Spawn fresh workers so native solvers are isolated from the parent and each other.
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            if tier == "basic":
                bounds, old_raw, old_audits = archived_basic(paths)
            else:
                old_raw, old_audits = {}, {}
                pending = {pool.submit(dlp_bound, path, bounds_dir / f"{name}.json"): name
                           for name, path in paths.items()}
                bounds = {}
                for job in as_completed(pending):
                    name = pending[job]
                    bounds[name] = job.result()["cost"]
                    print(f"DLP {name}: {bounds[name]:.6f}", flush=True)
            atomic_json(directory / "dlp_bounds.json", bounds)
            tasks = {}
            for row in members:
                series, key = row["series"], row["code_key"]
                if tier == "basic" and series != "codex":
                    continue
                family = SEED_NAMES[series]
                parts = [(seed,) for seed in ARRIVAL_SEEDS] if series == "codex" else [ARRIVAL_SEEDS]
                for name, path in paths.items():
                    for part in parts:
                        tasks.setdefault((key, name, family, part), path)
            # Run long Codex work alongside other populations; spread work across every generation.
            groups = defaultdict(list)
            for task, path in tasks.items():
                groups[task[2]].append((task, path))
            ordered = []
            for items in groups.values():
                random.Random(111).shuffle(items)
            while any(groups.values()):
                for items in groups.values():
                    if items:
                        ordered.append(items.pop())
            outputs, pending = {}, {}
            for task, path in ordered:
                key, name, family, part = task
                filename = result_path(tasks_dir, key, name, family, part)
                if filename.is_file():
                    previous = read_json(filename)
                    if previous["status"] == "ok" or not retry_failed:
                        outputs[task] = previous
                        continue
                future = pool.submit(run_trial, codes[key], path, family, part, directory / "presolve_cache")
                pending[future] = task, filename
            total = len(tasks)

            def save_progress():
                failed = sum(r["status"] == "failed" for r in outputs.values())
                atomic_json(directory / "progress.json", dict(
                    tier=tier, state="finished" if len(outputs) == total else "running", total=total,
                    completed=len(outputs), failed=failed,
                    successful_trajectories=sum(len(r["rows"]) for r in outputs.values()),
                    members=len(members), workers=workers))
                print(f"{tier}: {len(outputs)}/{total} tasks, {failed} failures", flush=True)

            save_progress()
            for future in as_completed(pending):
                task, filename = pending[future]
                record = future.result()
                atomic_json(filename, record)
                outputs[task] = record
                if len(outputs) % 25 == 0:
                    save_progress()
                if len(outputs) % 250 == 0:
                    write_results(directory, tier, members, paths, bounds, outputs, old_raw, old_audits)
            write_results(directory, tier, members, paths, bounds, outputs, old_raw, old_audits, final=True)
            save_progress()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tier", choices=("prepare", *PANEL_LABEL))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--minimal", type=Path, default=MINIMAL)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--preview", action="store_true", help="draw settled generations from saved replay results")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.preview:
        if args.tier == "prepare":
            parser.error("--preview requires a test panel")
        preview(args.tier, output)
    else:
        freeze_minimal(output, args.minimal)
        if args.tier != "prepare":
            evaluate(args.tier, output, args.workers, args.retry_failed)


if __name__ == "__main__":
    main()
