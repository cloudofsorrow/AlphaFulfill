"""E3 v7-679 ancestry reconstruction and common-instance re-evaluation."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from static.src.base_algorithm.jasin_sinha.dlp import solve_dlp
from static.src.scenarios.jasin_sinha import Instance

from experiments.v7_679_paper.config import ARRIVAL_SEEDS, E1_DIR, RUN_DIR
from experiments.v7_679_paper.evaluation import (
    aggregate, evaluate_stationary, read_csv, result_path, write_csv,
)
from experiments.v7_679_paper.schema import E3_EXTRA_FIELDS, SEED_RESULT_FIELDS


LINEAGE = (19, 30, 50, 94, 131, 174, 268, 312, 435, 652, 679)
MUTATION_LABELS = {
    19: "initial static cost-minimizing target rates",
    30: "capacity-aware Lagrangian fluid rates",
    50: "shadow-price-calibrated target rates",
    94: "multi-scenario stochastic shadow prices",
    131: "dispatch shadow-cap scale alignment",
    174: "sample-average LP duals with stored shadow cap",
    268: "tighter opportunity cap and horizon decoding",
    312: "exact assignment-pattern fluid LP",
    435: "scenario-augmented pattern LP and horizon contract",
    652: "simplified aggregate LP and bounded beam search",
    679: "full fallback-fee cap and one-scenario simplification",
}


def _metadata(individual_id: int) -> dict:
    path = RUN_DIR / "individuals" / f"{individual_id:05d}" / "result.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    parents = data.get("parent_ids") or []
    return {
        "individual_id": individual_id,
        "parent_id": parents[0] if parents else "",
        "generation": data.get("generation", ""),
        "origin": data.get("origin", ""),
        "mutation_label": MUTATION_LABELS[individual_id],
        "historical_cost": data.get("result", {}).get("cost_real"),
        "historical_regret": data.get("result", {}).get("regret"),
        "historical_dispatch_sec": data.get("result", {}).get("dispatch_time_sec"),
        "historical_presolve_sec": data.get("result", {}).get("presolve_time_sec"),
    }


def run(
    *, arrival_seeds: tuple[int, ...] = ARRIVAL_SEEDS,
    resume: bool = False, dry_run: bool = False,
) -> list[dict]:
    del resume  # E3 is small enough to rewrite atomically after every full run.
    entries = json.loads((E1_DIR / "manifest.json").read_text(encoding="utf-8"))["instances"]
    if dry_run:
        for entry in entries:
            for individual_id in LINEAGE:
                print(f"E3 {entry['name']} v7_{individual_id:05d} seeds={len(arrival_seeds)}")
        return []
    rows = []
    dlp_cache = {}
    for entry in entries:
        path = Path(entry["path"])
        inst = Instance.load(path)
        dlp_cache[entry["name"]] = float(solve_dlp(inst, output_flag=0).optimal_cost)
        for individual_id in LINEAGE:
            meta = _metadata(individual_id)
            candidate = evaluate_stationary(
                experiment="E3", scenario=entry["scenario"], inst=inst,
                instance_path=path, instance_seed=int(entry["instance_seed"]),
                algorithm_id=f"v7_{individual_id:05d}", arrival_seeds=arrival_seeds,
                individual_id=individual_id, dlp_cost=dlp_cache[entry["name"]],
            )
            for row in candidate:
                row.update({key: meta[key] for key in E3_EXTRA_FIELDS if key in meta})
                row["delta_cost"] = ""
                row["delta_cost_ratio"] = ""
            rows.extend(candidate)
            print(f"E3 {entry['name']} @ {individual_id}", flush=True)

    keyed = {(r["instance_name"], r["arrival_seed"], int(r["individual_id"])): r for r in rows}
    for row in rows:
        parent = row.get("parent_id")
        if parent == "":
            continue
        parent_row = keyed.get((row["instance_name"], row["arrival_seed"], int(parent)))
        if parent_row:
            delta = float(row["cost"]) - float(parent_row["cost"])
            row["delta_cost"] = delta
            row["delta_cost_ratio"] = delta / float(parent_row["cost"])

    out_dir = result_path("E3")
    write_csv(out_dir / "raw" / "seed_results.csv", rows, SEED_RESULT_FIELDS + E3_EXTRA_FIELDS)
    write_csv(out_dir / "raw" / "historical_trajectory.csv", [_metadata(i) for i in LINEAGE])
    report()
    return rows


def report() -> list[dict]:
    out_dir = result_path("E3")
    rows = read_csv(out_dir / "raw" / "seed_results.csv")
    keyed = {
        (row["instance_name"], row["arrival_seed"], int(row["individual_id"])): row
        for row in rows
    }
    summary = aggregate(rows)
    metadata = {f"v7_{i:05d}": _metadata(i) for i in LINEAGE}
    for row in summary:
        row.update(metadata[row["algorithm_id"]])
    write_csv(out_dir / "aggregate" / "lineage_summary.csv", summary)
    by_id = {int(row["individual_id"]): row for row in summary}
    trajectory = []
    for individual_id in LINEAGE:
        row = by_id[individual_id]
        parent_id = row["parent_id"]
        parent = by_id.get(int(parent_id)) if parent_id != "" else None
        standard_cost = float(row["mean_cost"])
        historical_cost = float(row["historical_cost"])
        standard_delta = standard_cost - float(parent["mean_cost"]) if parent else ""
        historical_delta = historical_cost - float(parent["historical_cost"]) if parent else ""
        # Recompute from paired child/parent costs rather than trusting legacy
        # delta columns, whose original sign convention was parent-child.
        paired_ratios = []
        if parent:
            for child_row in rows:
                if int(child_row["individual_id"]) != individual_id:
                    continue
                parent_row = keyed.get(
                    (child_row["instance_name"], child_row["arrival_seed"], int(parent_id))
                )
                if parent_row:
                    paired_ratios.append(
                        (float(child_row["cost"]) - float(parent_row["cost"]))
                        / float(parent_row["cost"])
                    )
        paired_mean = statistics.fmean(paired_ratios) if paired_ratios else ""
        paired_sd = statistics.stdev(paired_ratios) if len(paired_ratios) > 1 else 0.0 if paired_ratios else ""
        paired_half = 1.96 * paired_sd / math.sqrt(len(paired_ratios)) if paired_ratios else ""
        trajectory.append({
            "individual_id": individual_id,
            "parent_id": parent_id,
            "generation": row["generation"],
            "mutation_label": row["mutation_label"],
            "historical_cost": historical_cost,
            "historical_delta_cost": historical_delta,
            "historical_delta_ratio": historical_delta / float(parent["historical_cost"]) if parent else "",
            "standard_test_mean_cost": standard_cost,
            "standard_test_delta_cost": standard_delta,
            "standard_test_delta_ratio": standard_delta / float(parent["mean_cost"]) if parent else "",
            "paired_mean_delta_ratio": paired_mean,
            "paired_ci95_low": paired_mean - paired_half if paired_ratios else "",
            "paired_ci95_high": paired_mean + paired_half if paired_ratios else "",
        })
    write_csv(out_dir / "tables" / "cost_trajectory.csv", trajectory)
    return summary
