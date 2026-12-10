#!/usr/bin/env python3
"""Evaluate individuals of one or more v7 runs on all ``eval_algorithm``
metrics and write a CSV table.

Default: one row per (run, final-population individual), sorted by
individual id within each run.  With ``--all-generations``: the union of
every end-of-generation population (rebuilt by evolve_survivors_replay.py,
the same survivor set used by evolve_tree_report.py), sorted by test regret
*descending* within each run, with a ``gens_survived`` column counting how
many generation-end selections the individual survived.

Metrics are averaged over the given seeds on the held-out test set
(basic_081..100) — same engine as ``eval_algorithm.py``.  Individuals are
evaluated in parallel worker processes (the simulator is pure Python, so
threads do not help).

Usage:
    .venv/bin/python static/scripts/eval/eval_population_csv.py \
        static/runs/v7/<run1> [static/runs/v7/<run2> ...] \
        [--all-generations] [--seeds 111 202 303] [--processes 8] \
        [--out report/population_metrics.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from static.scripts.eval.eval_algorithm import DEFAULT_SEEDS, evaluate  # noqa: E402
from static.scripts.evolve_survivors_replay import replay  # noqa: E402

BASE_COLS = [
    "run", "individual_id", "origin", "generation",
    "train_cost", "train_regret",
    "regret_test_dlp", "split_order_rate", "packages_per_order",
    "multi_item_consolidation_rate",
    "spillover_unit_rate", "spillover_premium_per_order",
    "dispatch_ms_per_order", "presolve_sec_per_instance",
]


def _eval_one(task: tuple[str, int, list[int], dict]) -> dict:
    """Worker: evaluate one individual, return a flat CSV row."""
    run_dir_s, ind_id, seeds, extra = task
    run_dir = Path(run_dir_s)
    metrics = evaluate(run_dir, ind_id, seeds=seeds, concurrency=1, verbose=False)
    meta = json.loads(
        (run_dir / "individuals" / f"{ind_id:05d}" / "result.json").read_text(encoding="utf-8")
    )
    result = meta.get("result") or {}
    sp = metrics["spillover"]
    rt = metrics["runtime"]
    row = {
        "run": run_dir.name,
        "individual_id": ind_id,
        "origin": meta.get("origin", "?"),
        "generation": meta.get("generation"),
        "train_cost": result.get("cost_real"),
        "train_regret": result.get("regret"),
        "regret_test_dlp": metrics["regret_vs_dlp"],
        "split_order_rate": metrics["split_order_rate"],
        "packages_per_order": metrics["packages_per_order"],
        "multi_item_consolidation_rate": metrics["multi_item_consolidation_rate"],
        "spillover_unit_rate": sp["unit_rate"],
        "spillover_premium_per_order": sp["premium_per_order"],
        "dispatch_ms_per_order": rt["dispatch_ms_per_order"],
        "presolve_sec_per_instance": rt["presolve_sec_per_instance"],
        **extra,
    }
    for size, v in metrics["split_rate_by_order_size"].items():
        row[f"split_rate_size_{size}"] = v["split_rate"]
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--all-generations", action="store_true",
                        help="evaluate the union of all end-of-generation "
                             "populations (survivor replay), not just the final one")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    out = args.out
    if out is None:
        name = "population_metrics_all_generations.csv" if args.all_generations else "population_metrics.csv"
        out = REPO_ROOT / "report" / name

    tasks = []
    for run_dir in args.run_dirs:
        if args.all_generations:
            rep = replay(run_dir)
            if not rep["final_match"]:
                raise SystemExit(f"{run_dir.name}: survivor replay failed validation, aborting")
            generations = rep["generations"]
            pop_ids = sorted({i for gen in generations for i in gen})
            survived = {i: sum(i in gen for gen in generations) for i in pop_ids}
            print(f"{run_dir.name}: {len(pop_ids)} survivors over "
                  f"{len(generations)} generations", flush=True)
            tasks.extend((str(run_dir), i, args.seeds, {"gens_survived": survived[i]}) for i in pop_ids)
        else:
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            pop_ids = sorted(p["id"] for p in summary.get("population") or [])
            print(f"{run_dir.name}: final population {pop_ids}", flush=True)
            tasks.extend((str(run_dir), i, args.seeds, {}) for i in pop_ids)

    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.processes) as pool:
        futures = {pool.submit(_eval_one, t): t for t in tasks}
        for fut in as_completed(futures):
            run_dir_s, ind_id = futures[fut][0], futures[fut][1]
            rows.append(fut.result())
            print(f"  [{len(rows)}/{len(tasks)}] {Path(run_dir_s).name} #{ind_id:05d} done", flush=True)

    if args.all_generations:  # by test regret, descending, within each run
        rows.sort(key=lambda r: (r["run"], -(r["regret_test_dlp"] or float("inf"))))
    else:
        rows.sort(key=lambda r: (r["run"], r["individual_id"]))
    sizes = sorted({k for r in rows for k in r if k.startswith("split_rate_size_")})
    cols = list(BASE_COLS)
    if args.all_generations:
        cols.insert(cols.index("generation") + 1, "gens_survived")
    cols += sizes

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items() if k in cols})
    print(f"wrote {out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
