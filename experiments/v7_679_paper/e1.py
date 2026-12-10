"""E1 complete baseline panel on the fixed canonical N5 instances."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from static.src.scenarios.jasin_sinha import Instance

from experiments.v7_679_paper.config import ARRIVAL_SEEDS, E1_ALGORITHMS, E1_DIR
from experiments.v7_679_paper.evaluation import (
    aggregate,
    environment_manifest,
    evaluate_stationary,
    merge_resume,
    read_csv,
    result_path,
    write_csv,
    write_manifest,
)
from experiments.v7_679_paper.schema import SEED_RESULT_FIELDS


def run(
    *,
    algorithms: tuple[str, ...] = E1_ALGORITHMS,
    arrival_seeds: tuple[int, ...] = ARRIVAL_SEEDS,
    resume: bool = False,
    dry_run: bool = False,
) -> list[dict]:
    manifest = json.loads((E1_DIR / "manifest.json").read_text(encoding="utf-8"))
    tasks = [
        (entry, algorithm)
        for entry in manifest["instances"]
        for algorithm in algorithms
    ]
    if dry_run:
        for entry, algorithm in tasks:
            print(f"E1 {entry['name']} {algorithm} seeds={len(arrival_seeds)}")
        return []

    out_dir = result_path("E1")
    raw_path = out_dir / "raw" / "seed_results.csv"
    existing = read_csv(raw_path) if resume else []
    done = {row["run_id"] for row in existing if row.get("status") == "ok"}
    rows = list(existing)
    for index, (entry, algorithm) in enumerate(tasks, 1):
        path = Path(entry["path"])
        inst = Instance.load(path)
        candidate = evaluate_stationary(
            experiment="E1",
            scenario=entry["scenario"],
            inst=inst,
            instance_path=path,
            instance_seed=int(entry["instance_seed"]),
            algorithm_id=algorithm,
            arrival_seeds=arrival_seeds,
        )
        candidate = [row for row in candidate if row["run_id"] not in done]
        rows = merge_resume(rows, candidate)
        write_csv(raw_path, rows, SEED_RESULT_FIELDS)
        print(f"[{index}/{len(tasks)}] {entry['name']} @ {algorithm}", flush=True)

    config = {
        "algorithms": list(algorithms),
        "arrival_seeds": list(arrival_seeds),
        "instance_manifest": str((E1_DIR / "manifest.json").resolve()),
    }
    write_manifest(out_dir, environment_manifest(sys.argv, config))
    write_csv(out_dir / "aggregate" / "algorithm_summary.csv", aggregate(rows))
    return rows


def report() -> list[dict]:
    out_dir = result_path("E1")
    rows = read_csv(out_dir / "raw" / "seed_results.csv")
    summary = aggregate(rows)
    write_csv(out_dir / "aggregate" / "algorithm_summary.csv", summary)
    if summary:
        columns = (
            "algorithm_id", "mean_cost", "mean_regret_vs_dlp",
            "mean_offline_total_sec", "mean_dispatch_ms_per_order",
            "mean_split_order_rate_any", "mean_real_fc_per_order",
            "mean_fictitious_unit_rate",
        )
        write_csv(out_dir / "tables" / "main_table.csv", summary, columns)
        amil = [r for r in summary if r["algorithm_id"].startswith("amil_nu_")]
        if amil:
            selected = min(amil, key=lambda r: float(r["mean_regret_vs_dlp"]))
            (out_dir / "aggregate" / "amil_selection.json").write_text(
                json.dumps(
                    {
                        "selection_rule": "minimum mean regret_vs_dlp on E1 5x10",
                        "algorithm_id": selected["algorithm_id"],
                        "mean_regret_vs_dlp": selected["mean_regret_vs_dlp"],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
    return summary
