"""Extend the original Codex Basic four-run figure with its completed continuation."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from pathlib import Path
import random

from compare_codex_batches import DISPATCH_ADAPTER, NO_PRESOLVE
from experiment_store import RunLock, atomic_json, read_json, sha256
import replay_expanded_populations as expanded
import replay_population_main_table as basic


SOURCE = expanded.ROOT / "experiments/01-capability/E-autonomous-agent-baseline/codex-original-patience3-001"
OUTPUT = basic.OUT.with_name("population-test-regret-original-codex")
SEEDS = expanded.ARRIVAL_SEEDS


def codex_population(source, audit):
    members, codes = [], {}
    for record in sorted((source / "exploration/evaluations").glob("*/result.json")):
        row = read_json(record)
        policy = record.with_name("policy.py")
        assert row["status"] == "completed" and row["panel"] == "basic_20"
        assert row["seed"] == 111 and row["timeout_seconds"] == 600
        assert sha256(policy) == row["policy_sha256"] and record.parent.name == row["evaluation_id"]
        pair = dict(presolve=NO_PRESOLVE,
                    dispatch=policy.read_text() + "\n" + DISPATCH_ADAPTER)
        key = expanded.replay.digest(pair)
        generation = str(int(row["label"].split("-", 1)[0][1:]))
        members.append(dict(series="codex", generation=generation, candidate_id=row["evaluation_id"],
                            code_key=key, label=row["label"], train_cost=row["mean_cost"]))
        codes[key] = pair
    counts = Counter(int(r["generation"]) for r in members)
    assert set(counts) == set(range(1, audit["final_generation"] + 1))
    assert len(members) == audit["evaluation_count"]
    assert sum(counts[g] for g in range(1, 8)) == audit["inherited_evaluations"]
    winner = min(members, key=lambda r: r["train_cost"])
    assert winner["candidate_id"] == audit["selected_evaluation_id"]
    assert sha256(source / "final/policy.py") == audit["selected_policy_sha256"]
    return members, codes


def attach_inherited(members, raw, audits, bounds, paths):
    read = basic.prior.read_rows
    archived = {r["candidate_id"]: r for r in read(basic.OUT / "candidate_regret_audit.csv")
                if r["series"] == "codex"}
    trajectories = defaultdict(list)
    for row in read(basic.OUT / "seed_results.csv"):
        if row["series"] == "codex":
            trajectories[row["candidate_id"]].append(row)
    inherited = [m for m in members if int(m["generation"]) <= 7]
    assert {m["label"] for m in inherited} == set(archived)
    for m in inherited:
        label = m["label"]
        old = archived[label]
        assert old["code_key"] == m["code_key"] and old["generation"] == m["generation"]
        rows = trajectories[label]
        assert {(r["instance"], int(r["seed"])) for r in rows} == {
            (name, seed) for name in paths for seed in SEEDS
        }
        assert len(rows) == 50 and all(float(r["dlp"]) == bounds[r["instance"]] for r in rows)
        identity = (m["series"], m["generation"], m["candidate_id"])
        raw[identity] = [dict(r, candidate_id=m["candidate_id"]) for r in rows]
        audits[identity] = old


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    with RunLock(output):
        paths = basic.PANEL
        bounds, raw, audits = expanded.archived_basic(paths)
        run_audit = read_json(source / "exploration/final_audit.json")
        codex, codes = codex_population(source, run_audit)
        attach_inherited(codex, raw, audits, bounds, paths)
        old = basic.prior.read_rows(basic.OUT / "population_membership.csv")
        members = [row for row in old if row["series"] != "codex"] + codex
        protocol = dict(tier="basic", policy_seed_names=basic.SEED_NAMES, arrival_seeds=SEEDS,
                        instances={name: {f: sha256(path / f) for f in ("meta.json", "arrays.npz")}
                                   for name, path in paths.items()}, dlp_bounds=bounds,
                        source_run=str(source), training_audit=run_audit, populations=members)
        descriptor = output / "protocol.json"
        if descriptor.exists() and expanded.replay.digest(read_json(descriptor)) != expanded.replay.digest(protocol):
            raise ValueError("Basic panel or continuation changed")
        atomic_json(descriptor, protocol)
        cache = output / "replays"
        cache.mkdir(exist_ok=True)
        family = basic.SEED_NAMES["codex"]
        continuation = [m for m in codex if int(m["generation"]) > 7]
        tasks = list({(m["code_key"], name, family, (seed,)) for m in continuation
                      for name in paths for seed in SEEDS})
        tasks.sort()
        random.Random(111).shuffle(tasks)
        outcomes = {}
        total = len(tasks)
        label = f"Codex original (g{run_audit['final_generation']:02d} run)"

        def publish(*, final=False, preview=False):
            expanded.write_results(output, "basic", members, paths, bounds, outcomes, raw, audits,
                                   final=final, partial_figure=preview, seed_names=basic.SEED_NAMES,
                                   codex_label=label, four_runs_only=True)

        def progress(state):
            failures = sum(row["status"] != "ok" for row in outcomes.values())
            atomic_json(output / "progress.json", dict(state=state, completed=len(outcomes),
                        total=total, failed=failures, inherited_trajectories=1000))
            print(f"Original Codex: {len(outcomes)}/{total} new Basic tests, {failures} failed", flush=True)

        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
            pending = {}
            for task in tasks:
                key, name, _, seeds = task
                file = expanded.result_path(cache, *task)
                if file.is_file():
                    row = read_json(file)
                    if row["status"] == "ok":
                        outcomes[task] = row
                        continue
                future = pool.submit(expanded.run_trial, codes[key], paths[name], family, seeds,
                                     output / "presolve_cache")
                pending[future] = task, file
            progress("running")
            publish(preview=True)
            for future in as_completed(pending):
                task, file = pending[future]
                outcomes[task] = future.result()
                atomic_json(file, outcomes[task])
                if len(outcomes) % 100 == 0:
                    progress("running")
        publish(final=True)
        progress("finished")


if __name__ == "__main__":
    main()
