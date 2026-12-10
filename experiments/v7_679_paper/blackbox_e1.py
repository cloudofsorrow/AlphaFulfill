"""Evaluate frozen PPO-G12 and HDPO-H3 checkpoints on the paired E1 grid."""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path

from static.src.base_algorithm.hdpo_fc.policy_hdpo import make_hdpo_policy
from static.src.base_algorithm.jasin_sinha.simulator import simulate
from static.src.base_algorithm.ppo_fc.policy_order import make_order_policy
from static.src.scenarios.jasin_sinha import Instance

from experiments.v7_679_paper.config import ARRIVAL_SEEDS, E1_DIR, REPO_ROOT
from experiments.v7_679_paper.evaluation import simulation_metrics, stable_policy_seed


CHECKPOINTS = {
    "ppo_g12": REPO_ROOT / "static/data/models/ppo_fc/dbg_g12_lrdecay/checkpoint_best.pt",
    "hdpo_h3": REPO_ROOT / "static/data/models/hdpo_fc/run_h3/checkpoint_best.pt",
}
OUT = REPO_ROOT / "experiments/results/v7_679_paper/E1_main_table/blackbox"
FIELDS = (
    "algorithm_id", "instance_seed", "arrival_seed", "cost", "regret_vs_dlp",
    "dispatch_ms_per_order", "split_order_rate_any", "real_fc_per_order",
    "fictitious_unit_rate", "n_arrivals",
)


def main() -> None:
    manifest = json.loads((E1_DIR / "manifest.json").read_text(encoding="utf-8"))
    with (OUT.parent / "raw/seed_results.csv").open(newline="", encoding="utf-8") as handle:
        reference = list(csv.DictReader(handle))
    dlp = {
        int(row["instance_seed"]): float(row["dlp_cost"])
        for row in reference if row["algorithm_id"] == "myopic_js"
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "seed_results.csv"
    done = set()
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            done = {
                (row["algorithm_id"], int(row["instance_seed"]), int(row["arrival_seed"]))
                for row in csv.DictReader(handle)
            }
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if path.stat().st_size == 0:
            writer.writeheader()
        for algorithm_id, checkpoint in CHECKPOINTS.items():
            for entry in manifest["instances"]:
                instance_seed = int(entry["instance_seed"])
                pending = [seed for seed in ARRIVAL_SEEDS if (algorithm_id, instance_seed, seed) not in done]
                if not pending:
                    continue
                inst = Instance.load(Path(entry["path"]))
                factory = make_hdpo_policy if algorithm_id == "hdpo_h3" else make_order_policy
                policy = factory(inst, checkpoint_path=str(checkpoint))
                for arrival_seed in pending:
                    dispatch_sec = 0.0

                    def timed(q, j, S, rng, t):
                        nonlocal dispatch_sec
                        start = time.perf_counter()
                        allocation = policy(q, j, S, rng, t)
                        dispatch_sec += time.perf_counter() - start
                        return allocation

                    sim = simulate(
                        inst, timed, policy_name=algorithm_id, pass_period=True,
                        record_orders=True, arrival_seed=int(arrival_seed),
                        policy_seed=stable_policy_seed(int(arrival_seed), algorithm_id),
                    )
                    metrics = simulation_metrics(sim, inst)
                    writer.writerow({
                        "algorithm_id": algorithm_id,
                        "instance_seed": instance_seed,
                        "arrival_seed": arrival_seed,
                        "cost": sim.total_cost,
                        "regret_vs_dlp": sim.total_cost / dlp[instance_seed],
                        "dispatch_ms_per_order": 1000 * dispatch_sec / max(sim.n_arrivals, 1),
                        "split_order_rate_any": metrics["split_order_rate_any"],
                        "real_fc_per_order": metrics["real_fc_per_order"],
                        "fictitious_unit_rate": metrics["fictitious_unit_rate"],
                        "n_arrivals": sim.n_arrivals,
                    })
                    handle.flush()
                print(f"{algorithm_id} instance={instance_seed}: {len(pending)} streams done", flush=True)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    summary = {}
    for name in CHECKPOINTS:
        group = [row for row in rows if row["algorithm_id"] == name]
        summary[name] = {
            "n_runs": len(group),
            **{
                field: statistics.fmean(float(row[field]) for row in group)
                for field in FIELDS[3:-1]
            },
        }
    (OUT / "summary.json").write_text(json.dumps({
        "grid": "E1, instance seeds 41001..41005 x 10 arrival seeds",
        "checkpoints": {k: str(v) for k, v in CHECKPOINTS.items()},
        "summary": summary,
    }, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
