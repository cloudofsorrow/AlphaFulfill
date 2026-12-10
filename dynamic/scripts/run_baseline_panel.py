"""Run the dynamic paper baselines in parallel and export paired results."""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "dynamic"), str(ROOT)]

from experiment_store import RunLock, atomic_json, read_json, sha256, snapshot_panel, verify_run
from src.evolve_2sevolve.adaptation_runner import summarize_benchmark
from src.evolve_2sevolve.algorithm_adapters import BASELINE_NAMES
from src.scenarios.benchmark import TIERS, benchmark_recipe, resolve_base_names

BASE_DIR = ROOT / "static/data/instances/basic_set"
MODES = ("frozen", "represolve")
DEFAULT_BASES = [f"basic_{i:03d}" for i in range(81, 91)]


def write_text(path, content):
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def write_csv(path, header, rows):
    temp = path.with_name(f".{path.name}.tmp")
    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    temp.replace(path)


def run_scenario(out, plan, job):
    base, tier, change_seed = job
    name = f"{base}__{tier}__change_{change_seed}"
    shard = out / "scenarios" / name
    shard.mkdir(parents=True, exist_ok=True)
    for attempt in sorted(shard.glob("attempt-*"), reverse=True):
        status = attempt / "status.json"
        if status.is_file() and read_json(status)["state"] == "completed" and verify_run(attempt)["ok"]:
            return name, attempt
    attempt = shard / f"attempt-{uuid4().hex}"
    if "our_method" in plan:
        algorithms = [f"v7dir:{out / 'policies/our_method'}"]
    else:
        algorithms = [f"base:{name}" for name in plan["algorithms"]]
    cmd = [
        sys.executable, str(ROOT / "scripts/run_dynamic.py"), "run_v7_dynamic", "--benchmark",
        "--base-instances-dir", str(out / "static_bases"), "--base-instances", base,
        "--tiers", tier, "--change-seeds", str(change_seed),
        "--order-seeds", *map(str, plan["order_seeds"]),
        "--algorithms", *algorithms, "--modes", ",".join(plan["modes"]),
        "--segment-len", str(plan["segment_len"]), "--estimate-window", str(plan["estimate_window"]),
        "--estimator", plan["estimator"], "--prior-strength", str(plan["prior_strength"]),
        "--presolve-timeout", str(plan["presolve_timeout"]),
        "--solver-threads", str(plan["solver_threads"]), "--output-dir", str(attempt),
    ]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with attempt.with_suffix(".log").open("w", encoding="utf-8") as log:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    check = verify_run(attempt)
    if not check["ok"]:
        raise RuntimeError(f"{attempt}: {check['errors']}")
    return name, attempt


def export(out, reports, plan, total):
    costs, metrics, records, references = {}, {}, {}, {}
    rows = []
    failed_updates = 0
    for scenario, attempt in sorted(reports.items()):
        report = read_json(attempt / "report.json")
        benchmark = report["benchmark"]
        record = benchmark["instances"][scenario]
        records[scenario] = record
        references[scenario] = benchmark["reference_costs"][scenario]
        for algo in plan["algorithms"]:
            for mode in plan["modes"]:
                raw = report["costs"][algo][mode][scenario]
                counters = report["metrics"][algo][mode][scenario]
                costs.setdefault(algo, {}).setdefault(mode, {})[scenario] = {
                    s: c if c is not None else float("inf") for s, c in raw.items()
                }
                metrics.setdefault(algo, {}).setdefault(mode, {})[scenario] = counters
                for seed, cost in raw.items():
                    ref = references[scenario][seed]
                    counts = counters[seed]
                    updates = report["updates"][algo][mode][scenario][seed]
                    n_failed_updates = sum(not u["ok"] for u in updates)
                    failed_updates += n_failed_updates
                    rows.append([
                        record["base_name"], record["benchmark_tier"], scenario,
                        record["seed_change"], seed, algo, mode,
                        cost if counts else None, ref,
                        cost / ref if counts and ref and ref > 0 else None,
                        counts["fictitious_units"] / counts["units"] if counts and counts["units"] else None,
                        *(counts.get(k) if counts else None for k in
                          ("arrivals", "units", "fictitious_units", "split_orders", "boxes", "offline_sec_total")),
                        counts is None, n_failed_updates, record["trajectory_sha256"],
                        str(attempt.relative_to(out) / "report.json"),
                    ])
    write_csv(out / "scenario_results.csv", [
        "base", "tier", "scenario", "change_seed", "order_seed", "algorithm", "mode",
        "total_cost", "reference_cost", "normalized_cost", "virtual_unit_rate", "orders",
        "units", "virtual_units", "split_orders", "boxes", "offline_sec", "failed",
        "failed_updates", "trajectory_sha256", "report",
    ], rows)
    summary = summarize_benchmark(costs, metrics, records, references)
    finished = len(reports) == total
    summary_rows = []
    md = [
        "# Dynamic experimental methods" if "our_method" in plan else "# Dynamic baselines", "",
        f"{len(reports)}/{total} scenarios complete. Order seeds {plan['order_seeds']}.",
        "Cost index 100 corresponds to Myopic JS Frozen. Lower is better for both metrics.",
    ]
    for tier in plan["tiers"]:
        if tier not in summary:
            continue
        cell = summary[tier]
        md.extend(["", f"## {tier} ({cell['n_instances']} scenarios)", "",
                   "| Baseline | Cost index Frozen | Cost index Represolve | Virtual units Frozen | Virtual units Represolve |",
                   "|---|---:|---:|---:|---:|"])
        for algo, modes in cell["algorithms"].items():
            labels = []
            for key, scale, suffix in (("normalized_cost", 100, ""), ("fictitious_unit_rate", 100, "%")):
                for mode in MODES:
                    val = modes[mode][key]
                    labels.append(f"{val * scale:.2f}{suffix}" if val is not None else "N/A")
            md.append(f"| {algo} | {' | '.join(labels)} |")
            for mode, row in modes.items():
                summary_rows.append([tier, algo, mode, row["normalized_cost"],
                                     row["fictitious_unit_rate"], row["n_runs"], row["n_failed"]])
    write_csv(out / "summary.csv", ["tier", "algorithm", "mode", "normalized_cost",
                                   "virtual_unit_rate", "runs", "failures"], summary_rows)
    write_text(out / "summary.md", "\n".join(md) + "\n")
    atomic_json(out / "summary.json", dict(complete=finished, completed_scenarios=len(reports),
                total_scenarios=total, evaluation_rows=len(rows), failed_updates=failed_updates,
                reference="myopic_js:frozen", tiers=summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--bases", nargs="+", default=DEFAULT_BASES)
    parser.add_argument("--tiers", nargs="+", choices=TIERS, default=list(TIERS))
    parser.add_argument("--change-seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--order-seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--our-method-against", type=Path,
                        help="Run our_method in its own output using this baseline panel's plan and static snapshots.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    for values in (args.change_seeds, args.order_seeds):
        if min(values) < 0 or len(set(values)) != len(values):
            parser.error("seeds must be unique and nonnegative")
    if len(set(args.tiers)) != len(args.tiers):
        parser.error("tiers must be unique")
    out = args.out.resolve()
    plan = dict(bases=resolve_base_names(BASE_DIR, args.bases), tiers=args.tiers,
                change_seeds=args.change_seeds, order_seeds=args.order_seeds,
                algorithms=list(BASELINE_NAMES), modes=list(MODES), recipe=benchmark_recipe(),
                segment_len=500, estimate_window=1000, estimator="blend", prior_strength=50,
                presolve_timeout=10, solver_threads=1)
    base_dir = BASE_DIR
    if args.our_method_against is not None:
        baseline_dir = args.our_method_against.resolve()
        if out == baseline_dir or baseline_dir in out.parents:
            parser.error("experimental methods require a separate result directory")
        plan = read_json(baseline_dir / "plan.json")
        if plan["recipe"] != benchmark_recipe() or "our_method" in plan:
            parser.error("expected an original baseline panel with the current generator recipe")
        base_dir = baseline_dir / "static_bases"
        resolve_base_names(base_dir, plan["bases"])
        source = ROOT / "static/src/base_algorithm/our_method"
        provenance = read_json(source / "provenance.json")
        hashes = provenance["sha256"]
        if provenance["individual_id"] != 435 or any(sha256(source / name) != digest for name, digest in hashes.items()):
            parser.error("our_method must match the recorded original Human expert individual 435")
        plan.update(algorithms=["v7dir_our_method"], baseline_panel=str(baseline_dir),
                    our_method=provenance)
    jobs = list(product(plan["bases"], plan["tiers"], plan["change_seeds"]))
    with RunLock(out):
        plan_path = out / "plan.json"
        if plan_path.exists():
            if read_json(plan_path) != plan:
                raise ValueError("existing panel plan differs")
        else:
            snapshot_panel(base_dir, out / "static_bases", names=set(plan["bases"]))
            if "our_method" in plan:
                from shutil import copyfile
                policy = out / "policies/our_method"
                policy.mkdir(parents=True)
                for name in (*hashes, "provenance.json"):
                    copyfile(source / name, policy / name)
            atomic_json(plan_path, plan, exclusive=True)
        reports, errors = {}, {}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            tasks = {pool.submit(run_scenario, out, plan, job): job for job in jobs}
            for future in as_completed(tasks):
                try:
                    name, attempt = future.result()
                except Exception as exc:
                    errors[str(tasks[future])] = str(exc)
                    print(f"Scenario worker failed {tasks[future]}: {exc}", flush=True)
                    continue
                reports[name] = attempt
                print(f"{len(reports)}/{len(jobs)} scenarios complete: {name}", flush=True)
                if len(reports) == 1 or len(reports) % 5 == 0:
                    export(out, reports, plan, len(jobs))
        export(out, reports, plan, len(jobs))
        atomic_json(out / "worker_errors.json", errors)
        if errors:
            raise SystemExit(f"{len(errors)} scenario workers failed. Rerun the same command to retry.")


if __name__ == "__main__":
    main()
