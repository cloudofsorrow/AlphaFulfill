#!/usr/bin/env python3
"""Evaluate archived, executable candidates on a fixed three-instance sample.

The candidate roster is written before evaluation starts. Evaluation delegates
to AlphaFulfill's existing managed comparison script and keeps each run's
artifacts isolated under this output directory.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_STATS = HERE / "output"
DEFAULT_OUT = HERE / "test_evaluation"
# Deterministic spread across basic_081..100; chosen seeds are repeated for each.
SAMPLE = ["basic_081", "basic_090", "basic_100"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stats-dir", type=Path, default=DEFAULT_STATS)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seeds", type=int, nargs="+", default=[111, 202, 303])
    ap.add_argument("--train-slack-percent", type=float, default=0.0,
                    help="relative margin above worst final-survivor train cost; default 0")
    ap.add_argument("--processes", type=int, default=8,
                    help="parallel policy evaluation workers per run")
    ap.add_argument("--python", default=sys.executable,
                    help="Python interpreter with AlphaFulfill dependencies installed")
    ap.add_argument("--resume", action="store_true",
                    help="reuse the frozen candidate roster and skip completed run evaluations")
    args = ap.parse_args()
    repo = REPO.resolve()
    stats_dir, out = args.stats_dir.resolve(), args.out_dir.resolve()
    roster_path = stats_dir / "candidate_roster.csv"
    if not roster_path.is_file():
        raise SystemExit(f"candidate roster not found: {roster_path}; run extract_evolve_stats.py first")
    roster = list(csv.DictReader(roster_path.open(encoding="utf-8", newline="")))
    eligible = []
    all_valid = []
    for row in roster:
        if not row.get("train_cost") or row.get("error") not in ("", "None", "null"):
            continue
        run_dir = Path(row["run_dir"])
        ident = int(row["id"])
        sub = run_dir / "individuals" / f"{ident:05d}"
        if (sub / "presolve.py").is_file() and (sub / "dispatch.py").is_file():
            all_valid.append({"run_dir": str(run_dir), "model": row["model"],
                             "arm": row["arm"], "individual_id": ident,
                             "generation": row.get("generation"),
                             "origin": row.get("origin"),
                             "train_cost": float(row["train_cost"])})
    # Keep historically good candidates whose train cost is no worse than the
    # worst member of the final surviving population (plus optional slack).
    # This models the scalar-cost eligibility boundary used for selection.
    all_valid = list({(x["run_dir"], x["individual_id"]): x for x in all_valid}.values())
    thresholds = {}
    for run in sorted({x["run_dir"] for x in all_valid}):
        summary = json.loads((Path(run) / "summary.json").read_text(encoding="utf-8"))
        final_pop = summary.get("population", []) or []
        final_costs = []
        final_ids = set()
        for item in final_pop:
            result = item.get("result", item)
            try:
                value = float(result.get("cost_real", result.get("cost")))
                if value == value and abs(value) != float("inf"):
                    final_costs.append(value); final_ids.add(int(item["id"]))
            except (TypeError, ValueError, KeyError):
                pass
        if not final_costs:
            continue
        cutoff = max(final_costs) * (1.0 + args.train_slack_percent / 100.0)
        thresholds[run] = {"cutoff": cutoff, "final_population_ids": sorted(final_ids),
                           "final_population_size": len(final_ids),
                           "worst_final_train_cost": max(final_costs)}
    for x in all_valid:
        t = thresholds.get(x["run_dir"])
        if not t:
            continue
        if x["train_cost"] <= t["cutoff"] or x["individual_id"] in t["final_population_ids"]:
            eligible.append({**x, "train_filter_threshold": t["cutoff"],
                             "final_population_member": x["individual_id"] in t["final_population_ids"]})
    eligible.sort(key=lambda x: (x["model"], x["arm"], x["run_dir"], x["individual_id"]))
    out.mkdir(parents=True, exist_ok=True)
    roster_out = out / "candidate_roster_for_test.json"
    if any(out.iterdir()) and not args.resume:
        raise SystemExit(f"output directory is not empty: {out}; use --resume or a new output directory")
    locked = json.loads(roster_out.read_text(encoding="utf-8")) if args.resume and roster_out.exists() else None
    if locked:
        if locked.get("instances") != SAMPLE or locked.get("seeds") != args.seeds:
            raise SystemExit("resume settings differ from the locked candidate roster")
        eligible = locked["candidates"]
        thresholds = locked.get("per_run_thresholds", thresholds)
    else:
        roster_out.write_text(json.dumps({"instances": SAMPLE, "seeds": args.seeds,
                                          "filter": "train_cost <= worst final-population member cost",
                                          "train_slack_percent": args.train_slack_percent,
                                          "per_run_thresholds": thresholds,
                                          "all_valid_candidate_count": len(all_valid),
                                          "candidates": eligible}, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    (out / "filter_summary.json").write_text(json.dumps({
        "all_valid_candidates": len(all_valid), "eligible_candidates": len(eligible),
        "excluded_candidates": len(all_valid)-len(eligible),
        "reduction_fraction": (len(all_valid)-len(eligible))/len(all_valid) if all_valid else None,
        "rule": "train_cost <= worst final-population member cost",
        "train_slack_percent": args.train_slack_percent,
        "per_run_thresholds": thresholds,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "candidate_roster_for_test.csv").write_text(
        "run_dir,model,arm,individual_id,generation,origin,train_cost\n" +
        "\n".join(",".join('"'+str(x[k]).replace('"','""')+'"' for k in
                            ("run_dir","model","arm","individual_id","generation","origin","train_cost"))
                 for x in eligible) + "\n", encoding="utf-8")
    print(f"locked candidate roster: {len(eligible)}/{len(all_valid)} eligible candidates across {len(set(x['run_dir'] for x in eligible))} runs")

    panel = out / "inputs" / "basic_test20_sample3"
    panel.mkdir(parents=True, exist_ok=True)
    source_panel = repo / "static/data/instances/basic_test20"
    for name in SAMPLE:
        src = source_panel / name
        if not src.is_dir():
            raise SystemExit(f"missing test instance directory: {src}")
        dst = panel / name
        if not dst.exists():
            shutil.copytree(src, dst)
    groups = {}
    for row in eligible:
        groups.setdefault(row["run_dir"], []).append(row["individual_id"])
    script = repo / "static/scripts/eval/compare_individuals_baselines.py"
    logs = out / "logs"; logs.mkdir(exist_ok=True)
    for n, (run, ids) in enumerate(sorted(groups.items()), 1):
        run_path = Path(run)
        dest = out / "runs" / f"{n:03d}-{run_path.name}-{run_path.parent.name}"
        existing = json.loads((dest / "status.json").read_text(encoding="utf-8")) if (dest / "status.json").is_file() else {}
        if existing.get("state") == "completed":
            print(f"[{n}/{len(groups)}] already completed: {dest}", flush=True)
            continue
        if dest.exists():
            retry = 2
            while dest.with_name(dest.name + f"-retry{retry:02d}").exists(): retry += 1
            dest = dest.with_name(dest.name + f"-retry{retry:02d}")
        cmd = [args.python, str(script), "--run-dir", str(run_path),
               "--individual-ids", *map(str, ids), "--baselines", "myopic_js",
               "--suite", f"basic3={panel}", "--seeds", *map(str,args.seeds),
               "--processes", str(args.processes), "--out-dir", str(dest)]
        print(f"[{n}/{len(groups)}] evaluating {len(ids)} policies from {run_path}", flush=True)
        log_path = logs / f"{n:03d}.log"
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run(cmd, cwd=repo, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            print(f"FAILED: see {log_path}", flush=True)
        else:
            print(f"done: {dest}", flush=True)


if __name__ == "__main__":
    main()
