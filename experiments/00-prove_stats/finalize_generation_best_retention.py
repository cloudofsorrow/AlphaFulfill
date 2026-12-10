#!/usr/bin/env python3
"""Report how often each generation's sampled test-best individual is dropped by that generation's survivor selection."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def jread(p: Path, default=None):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def read_csv(p: Path):
    if not p.exists():
        return []
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p: Path, rows):
    if not rows:
        p.write_text("", encoding="utf-8")
        return
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stats-dir", type=Path, default=here / "output")
    ap.add_argument("--sample-evaluation-dir", type=Path,
                    default=here / "test_evaluation-filtered-20261105")
    ap.add_argument("--expanded-evaluation-dir", type=Path,
                    default=here / "test_evaluation-unretained-threshold-20261105")
    ap.add_argument("--run-dir", action="append", required=True,
                    help="one selected completed two-stage run; repeat once per model")
    args = ap.parse_args()
    stats, sample, expanded = args.stats_dir.resolve(), args.sample_evaluation_dir.resolve(), args.expanded_evaluation_dir.resolve()
    selected_runs = [str(Path(x).resolve()) for x in args.run_dir]

    archive = jread(stats / "candidate_roster.json", []) or []
    archive_by_run = defaultdict(list)
    for x in archive:
        if x.get("run_dir") in selected_runs and x.get("arm") == "two-stage":
            archive_by_run[x["run_dir"]].append(x)

    filtered = jread(sample / "candidate_roster_threshold_all.json", {}) or {}
    eligible_by_run = defaultdict(set)
    for x in filtered.get("candidates", []):
        if x.get("run_dir") in selected_runs and x.get("arm") == "two-stage":
            eligible_by_run[x["run_dir"]].add(int(x["individual_id"]))

    costs = {}
    for x in read_csv(sample / "candidate_test_costs.csv"):
        if x.get("run_dir") not in selected_runs or x.get("arm") != "two-stage":
            continue
        try:
            costs[(x["run_dir"], int(x["individual_id"]))] = float(x["test_mean_cost_3_instances"])
        except (KeyError, TypeError, ValueError):
            continue
    for d in sorted((expanded / "runs").glob("*")):
        manifest = jread(d / "manifest.json", {}) or {}
        if manifest.get("kind") != "policy_comparison":
            continue
        a = manifest.get("arguments", {}) or {}
        run = str(Path(a.get("run_dir", "")).resolve())
        if run not in selected_runs:
            continue
        ids = [int(i) for i in a.get("individual_ids", [])]
        by_algo = defaultdict(list)
        for row in read_csv(d / "instance_summary.csv"):
            try:
                by_algo[row["algorithm"]].append(float(row["mean_cost"]))
            except (KeyError, TypeError, ValueError):
                continue
        for ident in ids:
            vals = by_algo.get(f"v7_{ident:05d}", [])
            if len(vals) == 3:
                costs[(run, ident)] = sum(vals) / 3

    round_rows = []
    summary_rows = []
    for run in selected_runs:
        people = archive_by_run.get(run, [])
        if not people:
            raise SystemExit(f"no archived individuals for selected run: {run}")
        run_path = Path(run)
        summary = jread(run_path / "summary.json", {}) or {}
        n_rounds = int(summary.get("iteration", 0))
        survivors_by_generation = {}
        for checkpoint in sorted((run_path / "checkpoints").glob("*.json")):
            snapshot = jread(checkpoint, {}) or {}
            if snapshot.get("checkpoint_phase") == "generation_complete":
                survivors_by_generation[int(snapshot.get("iteration", 0))] = {
                    int(x["id"]) for x in snapshot.get("population", [])
                }
        # Event logs can retain survivor IDs after old checkpoint files have
        # been pruned from disk.
        events_paths = [run_path / "events.jsonl", run_path / "parent_evidence" / "events.jsonl"]
        for events_path in events_paths:
            if not events_path.exists():
                continue
            for line in events_path.read_text(encoding="utf-8").splitlines():
                try:
                    event = json.loads(line)
                    payload = event.get("payload", {})
                    if event.get("type") == "checkpoint_committed" and payload.get("phase") == "generation_complete":
                        survivors_by_generation[int(payload["iteration"])] = {
                            int(i) for i in payload.get("population_ids", [])
                        }
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue
        meta = people[0]
        missed = retained = observed = unobserved = 0
        for generation in range(1, n_rounds + 1):
            generated = [x for x in people if int(x.get("generation") or 0) == generation]
            eligible = [x for x in generated if int(x["id"]) in eligible_by_run.get(run, set())]
            tested = [(costs[(run, int(x["id"]))], int(x["id"])) for x in eligible
                      if (run, int(x["id"])) in costs]
            survivors_known = generation in survivors_by_generation
            survivors = survivors_by_generation.get(generation, set())
            if tested and survivors_known:
                best_cost, best_id = min(tested)
                in_survivors = best_id in survivors
                missed += int(not in_survivors)
                retained += int(in_survivors)
                observed += 1
                outcome = "generation_best_dropped" if not in_survivors else "generation_best_retained"
            else:
                if tested:
                    best_cost, best_id = min(tested)
                else:
                    best_cost, best_id = None, None
                in_survivors = None
                unobserved += 1
                outcome = "missing_survivor_checkpoint" if not survivors_known else "no_candidate_tested_after_training_screen"
            round_rows.append({"run_dir":run,"model":meta["model"],"prompt_arm":meta.get("prompt_arm"),
                               "generation":generation,"process_individual_count":len(generated),
                               "training_eligible_count":len(eligible),"test_cost_observed_count":len(tested),
                               "generation_test_best_id":best_id,"generation_test_best_cost":best_cost,
                               "retained_population_size":len(survivors),
                               "generation_test_best_in_current_survivors":in_survivors,
                               "current_survivor_ids":json.dumps(sorted(survivors)),"round_outcome":outcome})
        summary_rows.append({"run_dir":run,"model":meta["model"],"prompt_arm":meta.get("prompt_arm"),
                             "total_evolution_rounds_denominator":n_rounds,
                             "rounds_generation_best_dropped_by_survivor_selection":missed,
                             "rounds_generation_best_retained_by_survivor_selection":retained,
                             "round_level_drop_rate_lower_bound":missed/n_rounds if n_rounds else None,
                             "round_level_drop_rate_upper_bound":(missed+unobserved)/n_rounds if n_rounds else None,
                             "rounds_with_tested_eligible_candidate":observed,
                             "rounds_unobserved_total":unobserved,
                             "rounds_without_survivor_checkpoint":sum(g not in survivors_by_generation for g in range(1,n_rounds+1)),
                             "training_screen":"historical train cost <= worst final-population train cost; all final members evaluated",
                             "interpretation":"unknown rounds remain in denominator; bounds account for training-screen misses and missing survivor checkpoints"})

    out = expanded
    write_csv(out / "generation_best_retention_by_round.csv", round_rows)
    write_csv(out / "generation_best_retention_summary.csv", summary_rows)
    lines=["# Per-generation test-best retention", "",
           "For each evolution generation, select the lowest test-cost newly generated individual among the training-screened candidates. Count one event if this individual is absent from that generation's completed survivor checkpoint. The denominator is every evolution round in the run. Initial generation 0 is excluded.",
           "Historical candidates pass the training-cost screen only when their training cost is no worse than the worst final-population training cost; all final members are evaluated. A round with no tested candidate or no survivor checkpoint remains in the denominator as unknown; the table shows bounds for the drop rate.", "",
           "| Model | Generation best dropped / total rounds | Drop-rate bounds | Tested rounds |",
           "|---|---:|---:|---:|"]
    for x in summary_rows:
        lines.append(f"| {x['model']} | {x['rounds_generation_best_dropped_by_survivor_selection']} / {x['total_evolution_rounds_denominator']} | {x['round_level_drop_rate_lower_bound']:.2%}–{x['round_level_drop_rate_upper_bound']:.2%} | {x['rounds_with_tested_eligible_candidate']} / {x['total_evolution_rounds_denominator']} |")
    (out / "generation_best_retention_summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(f"wrote {len(round_rows)} generation rows for {len(summary_rows)} runs")


if __name__ == "__main__":
    main()
