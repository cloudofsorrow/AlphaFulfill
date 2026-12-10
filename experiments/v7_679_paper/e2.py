"""E2 scale grid runner and long-form report."""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from static.src.base_algorithm.jasin_sinha.dlp import solve_dlp
from static.src.scenarios.jasin_sinha import Instance

from experiments.v7_679_paper.config import ARRIVAL_SEEDS, E2_DIR
from experiments.v7_679_paper.evaluation import (
    aggregate, algorithm_source_sha256, environment_manifest,
    evaluate_stationary, merge_resume, read_csv, result_path, sha256_tree,
    write_csv, write_manifest,
)
from experiments.v7_679_paper.schema import SEED_RESULT_FIELDS


DEFAULT_ALGORITHMS = ("v7_00679", "dpfc", "dilate", "amil_nu_0")


def _metric_dlp_worker(path_text: str) -> tuple[str, float]:
    inst = Instance.load(Path(path_text))
    return inst.meta["name"], float(solve_dlp(inst, output_flag=0, threads=1).optimal_cost)


def _evaluate_worker(task: dict) -> list[dict]:
    path = Path(task["path"])
    inst = Instance.load(path)
    return evaluate_stationary(
        experiment="E2", scenario=task["scenario"], inst=inst,
        instance_path=path, instance_seed=int(task["instance_seed"]),
        algorithm_id=task["algorithm"],
        arrival_seeds=tuple(int(seed) for seed in task["arrival_seeds"]),
        dlp_cost=float(task["dlp_cost"]), solver_threads=1,
    )


def run(
    *,
    algorithms: tuple[str, ...] = DEFAULT_ALGORITHMS,
    arrival_seeds: tuple[int, ...] = ARRIVAL_SEEDS,
    scenario_filter: str | None = None,
    processes: int = 1,
    resume: bool = False,
    dry_run: bool = False,
) -> list[dict]:
    manifest_path = E2_DIR / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit("E2 instances are not generated; run generate --experiment E2")
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))["instances"]
    if scenario_filter:
        entries = [entry for entry in entries if scenario_filter in entry["scenario"]]
    if dry_run:
        for entry in entries:
            for algorithm in algorithms:
                print(f"E2 {entry['name']} {algorithm} seeds={len(arrival_seeds)}")
        return []

    out_dir = result_path("E2")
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
            row.get("instance_name"), int(row.get("arrival_seed", -1)),
            row.get("algorithm_id"), row.get("source_sha256"), row.get("instance_sha256"),
        )
        for row in rows if row.get("status") == "ok"
    }
    instance_hashes = {
        entry["name"]: sha256_tree(Path(entry["path"])) for entry in entries
    }
    batches: dict[int, list[dict]] = defaultdict(list)
    for entry in entries:
        batches[int(entry["instance_seed"])].append(entry)

    workers = max(1, int(processes))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        # Complete one entire instance-seed slice before the next. Therefore
        # each checkpoint is balanced across all 18 scale scenarios.
        for batch_index, instance_seed in enumerate(sorted(batches), 1):
            batch_entries = batches[instance_seed]
            pending_by_pair = {}
            for entry in batch_entries:
                for algorithm in algorithms:
                    pending = tuple(
                        seed for seed in arrival_seeds
                        if (
                            entry["name"], int(seed), algorithm,
                            source_hashes[algorithm], instance_hashes[entry["name"]],
                        ) not in done
                    )
                    if pending:
                        pending_by_pair[(entry["name"], algorithm)] = pending

            if not pending_by_pair:
                print(
                    f"E2 instance seed [{batch_index}/{len(batches)}] {instance_seed} (complete)",
                    flush=True,
                )
                continue

            needed = [
                entry for entry in batch_entries
                if any(name == entry["name"] for name, _ in pending_by_pair)
            ]
            dlp_futures = {
                pool.submit(_metric_dlp_worker, entry["path"]): entry["name"]
                for entry in needed
            }
            dlp = {}
            for future in as_completed(dlp_futures):
                name, value = future.result()
                dlp[name] = value

            futures = {}
            for entry in batch_entries:
                for algorithm in algorithms:
                    pending = pending_by_pair.get((entry["name"], algorithm))
                    if pending:
                        task = {
                            "path": entry["path"], "scenario": entry["scenario"],
                            "instance_seed": entry["instance_seed"], "algorithm": algorithm,
                            "arrival_seeds": pending, "dlp_cost": dlp[entry["name"]],
                        }
                        futures[pool.submit(_evaluate_worker, task)] = (entry["name"], algorithm)

            completed = 0
            for future in as_completed(futures):
                candidate = future.result()
                rows = merge_resume(rows, candidate)
                write_csv(raw_path, rows, SEED_RESULT_FIELDS)
                done.update(
                    (
                        row["instance_name"], int(row["arrival_seed"]), row["algorithm_id"],
                        row["source_sha256"], row["instance_sha256"],
                    )
                    for row in candidate
                )
                completed += 1
                name, algorithm = futures[future]
                print(
                    f"E2 seed [{batch_index}/{len(batches)}] {instance_seed}: "
                    f"{completed}/{len(futures)} {name} @ {algorithm} "
                    f"({len(candidate)} seed(s))",
                    flush=True,
                )

    config = {
        "algorithms": list(algorithms), "arrival_seeds": list(arrival_seeds),
        "scenario_filter": scenario_filter, "processes": workers,
        "instance_manifest": str(manifest_path.resolve()),
    }
    write_manifest(out_dir, environment_manifest(sys.argv, config))
    return rows


def report(scenario_filter: str | None = None) -> list[dict]:
    out_dir = result_path("E2")
    rows = read_csv(out_dir / "raw" / "seed_results.csv")
    if scenario_filter:
        rows = [row for row in rows if scenario_filter in row["scenario"]]
    logical_keys = [
        (row["scenario"], row["instance_name"], row["arrival_seed"], row["algorithm_id"])
        for row in rows if row.get("status") == "ok"
    ]
    if len(logical_keys) != len(set(logical_keys)):
        raise RuntimeError("E2 raw results contain duplicate logical run keys")
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["scenario"], []).append(row)
    output = []
    for scenario, group in sorted(grouped.items()):
        for item in aggregate(group):
            selected = [row for row in group if row["algorithm_id"] == item["algorithm_id"]]
            item.update(
                scenario=scenario,
                n_instances=len({row["instance_seed"] for row in selected}),
                n_arrival_seeds=len({row["arrival_seed"] for row in selected}),
                n_unique_pairs=len({
                    (row["instance_seed"], row["arrival_seed"]) for row in selected
                }),
            )
            output.append(item)
    write_csv(out_dir / "aggregate" / "scenario_algorithm_summary.csv", output)
    return output
