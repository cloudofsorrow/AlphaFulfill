#!/usr/bin/env python3
"""Compute the two-stage individual-level unretained rate.

Numerator: non-final, training-eligible individuals whose sampled test cost is
strictly lower than the worst (highest-cost) member of that run's final
population. Denominator: every archived individual in that two-stage run.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def read_csv(path: Path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def is_final(x):
    v = x.get("final_population_member")
    return v is True or str(v).strip().lower() in {"true", "1", "yes"}


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stats-dir", type=Path, default=here / "output")
    ap.add_argument("--sample-evaluation-dir", type=Path,
                    default=here / "test_evaluation-filtered-20261105")
    ap.add_argument("--threshold-evaluation-dir", type=Path,
                    default=here / "test_evaluation-unretained-threshold-20261105")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="defaults to threshold-evaluation-dir")
    ap.add_argument("--all-runs", action="store_true",
                    help="include every run instead of only the newest run per model")
    ap.add_argument("--exclude-run", action="append", default=[],
                    help="exclude a run (repeatable), e.g. an unfinished latest run")
    args = ap.parse_args()
    stats, sample, expanded = args.stats_dir.resolve(), args.sample_evaluation_dir.resolve(), args.threshold_evaluation_dir.resolve()
    out = (args.out_dir or expanded).resolve()

    # Denominator comes from the entire extracted archive, before train/code filters.
    archive = read_json(stats / "candidate_roster.json", []) or []
    all_by_run = defaultdict(dict)
    run_meta = {}
    for x in archive:
        if x.get("arm") != "two-stage" or x.get("model") not in {"gpt-5.5", "gpt-6.1-sol"}:
            continue
        run, ident = x["run_dir"], int(x["id"])
        all_by_run[run][ident] = x
        run_meta[run] = {"model": x["model"], "prompt_arm": x.get("prompt_arm"),
                         "config_signature": x.get("config_signature")}

    selected_latest = {}
    latest_only = not args.all_runs
    if latest_only:
        latest_by_model = {}
        for run, meta in run_meta.items():
            if run in set(args.exclude_run):
                continue
            summary_path = Path(run) / "summary.json"
            stamp = summary_path.stat().st_mtime if summary_path.exists() else 0
            current = latest_by_model.get(meta["model"])
            if current is None or stamp > current[0]:
                latest_by_model[meta["model"]] = (stamp, run)
        selected_latest = {model: item[1] for model, item in latest_by_model.items()}
        selected_runs = set(selected_latest.values())
        all_by_run = {run: members for run, members in all_by_run.items() if run in selected_runs}
        run_meta = {run: meta for run, meta in run_meta.items() if run in selected_runs}

    # Keep the locked training-filtered set; its final-population members are all included.
    threshold_roster = read_json(sample / "candidate_roster_threshold_all.json", {}) or {}
    eligible_by_run = defaultdict(dict)
    for x in threshold_roster.get("candidates", []):
        if x.get("arm") == "two-stage" and x.get("model") in {"gpt-5.5", "gpt-6.1-sol"}:
            eligible_by_run[x["run_dir"]][int(x["individual_id"])] = x

    # Reuse already completed costs from the earlier sampled evaluation.
    costs = {}
    for x in read_csv(sample / "candidate_test_costs.csv"):
        if x.get("model") in {"gpt-5.5", "gpt-6.1-sol"} and x.get("arm") == "two-stage":
            try:
                costs[(x["run_dir"], int(x["individual_id"]))] = float(x["test_mean_cost_3_instances"])
            except (TypeError, ValueError):
                pass

    # Add newly completed managed comparisons. Each row is averaged over the
    # 3 sampled instances; the comparison tool has already averaged the 3 seeds.
    for d in sorted((expanded / "runs").glob("*")):
        manifest = read_json(d / "manifest.json", {}) or {}
        if manifest.get("kind") != "policy_comparison":
            continue
        a = manifest.get("arguments", {}) or {}
        run = a.get("run_dir")
        ids = [int(i) for i in a.get("individual_ids", [])]
        result_rows = read_csv(d / "instance_summary.csv") if (d / "instance_summary.csv").exists() else []
        by_algo = defaultdict(list)
        for row in result_rows:
            try:
                by_algo[row["algorithm"]].append(float(row["mean_cost"]))
            except (KeyError, TypeError, ValueError):
                continue
        for ident in ids:
            vals = by_algo.get(f"v7_{ident:05d}", [])
            if len(vals) == 3:
                costs[(run, ident)] = sum(vals) / 3

    per_run = []
    model_groups = defaultdict(list)
    for run, members in sorted(all_by_run.items()):
        meta = run_meta[run]
        eligible = eligible_by_run.get(run, {})
        final_ids = {ident for ident, x in eligible.items() if is_final(x)}
        final_costs = [costs[(run, ident)] for ident in final_ids if (run, ident) in costs]
        all_final_tested = bool(final_ids) and len(final_costs) == len(final_ids)
        worst_final = max(final_costs) if all_final_tested else None
        eligible_historical = {ident: x for ident, x in eligible.items() if ident not in final_ids}
        tested_historical = {ident: costs[(run, ident)] for ident in eligible_historical if (run, ident) in costs}
        unretained_ids = sorted(ident for ident, cost in tested_historical.items()
                                if worst_final is not None and cost < worst_final)
        row = {"run_dir": run, "model": meta["model"], "arm": "two-stage",
               "prompt_arm": meta["prompt_arm"],
               "all_process_individuals_denominator": len(members),
               "train_eligible_candidates": len(eligible),
               "train_eligible_historical_candidates": len(eligible_historical),
               "historical_candidates_tested": len(tested_historical),
               "final_population_size": len(final_ids),
               "final_population_all_tested": all_final_tested,
               "worst_final_population_test_cost": worst_final,
               "unretained_historical_individual_count": len(unretained_ids),
               "unretained_individual_ids": json.dumps(unretained_ids),
               "all_unselected_individuals_denominator": len(members) - len(final_ids),
               "unretained_rate_over_all_process_individuals": len(unretained_ids) / len(members) if members else None,
               "unretained_rate_among_unselected_individuals": len(unretained_ids) / (len(members)-len(final_ids)) if len(members)>len(final_ids) else None,
               "missing_eligible_historical_tests": len(eligible_historical) - len(tested_historical)}
        per_run.append(row)
        model_groups[meta["model"]].append(row)

    summary = []
    for model, group in sorted(model_groups.items()):
        denom = sum(x["all_process_individuals_denominator"] for x in group)
        unselected_denom = sum(x["all_unselected_individuals_denominator"] for x in group)
        num = sum(x["unretained_historical_individual_count"] for x in group)
        summary.append({"model": model, "arm": "two-stage",
                        "unretained_historical_individuals": num,
                        "all_process_individuals_denominator": denom,
                        "unretained_individual_rate": num / denom if denom else None,
                        "all_unselected_individuals_denominator": unselected_denom,
                        "unretained_rate_among_unselected_individuals": num / unselected_denom if unselected_denom else None,
                        "train_eligible_candidates": sum(x["train_eligible_candidates"] for x in group),
                        "eligible_historical_candidates_tested": sum(x["historical_candidates_tested"] for x in group),
                        "eligible_historical_candidates_total": sum(x["train_eligible_historical_candidates"] for x in group),
                        "unmeasured_candidates_excluded_by_train_threshold_or_missing_train_result": denom - sum(x["train_eligible_candidates"] for x in group),
                        "runs": len(group),
                        "interpretation": "conservative screened rate; numerator tests only historical candidates at or better than worst final training cost; denominator includes all archived individuals"})

    write_csv(out / "unretained_individual_rate_by_run.csv", per_run)
    write_csv(out / "unretained_individual_rate_by_model.csv", summary)
    lines = ["# Two-stage unretained-individual rate", "",
             "Definition: numerator counts non-final historical individuals whose test cost beats the worst (highest-cost) member of the final population. Denominator counts every archived individual in the run. Historical candidates are screened by training cost: only candidates no worse than the worst final-population training cost are tested, while the final population is always tested. Thus this is a conservative rate over the full process population.", "",
             ("Only the newest run per model is included, selected by `summary.json` modification time. Selected runs: " + "; ".join(f"{m}: `{r}`" for m, r in sorted(selected_latest.items())) + ".") if latest_only else "All archived runs for the selected models are included.", "",
             ("Excluded unfinished runs: " + "; ".join(f"`{r}`" for r in args.exclude_run) + ".") if args.exclude_run else "",
             "Costs use basic_081, basic_090, basic_100, averaged over seeds 111, 202, 303.", "",
             "| Model | Better unselected / all process | Rate | Better unselected / all unselected | Rate among unselected | Eligible history tested / total |",
             "|---|---:|---:|---:|---:|---:|"]
    for x in summary:
        lines.append(f"| {x['model']} | {x['unretained_historical_individuals']} / {x['all_process_individuals_denominator']} | {x['unretained_individual_rate']:.4%} | {x['unretained_historical_individuals']} / {x['all_unselected_individuals_denominator']} | {x['unretained_rate_among_unselected_individuals']:.4%} | {x['eligible_historical_candidates_tested']} / {x['eligible_historical_candidates_total']} |")
    (out / "unretained_individual_rate_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote rate for {len(per_run)} runs; summaries: {out/'unretained_individual_rate_by_model.csv'}")


if __name__ == "__main__":
    main()
