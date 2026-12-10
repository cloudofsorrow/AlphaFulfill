"""Shared preparation, simulation, metrics, and persistence for E1--E4."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from static.src.base_algorithm.benchmark import prepare_baseline
from static.src.base_algorithm.jasin_sinha.dlp import solve_dlp
from static.src.base_algorithm.jasin_sinha.simulator import SimResult, simulate
from static.src.evolve_v7.interface import make_dispatcher, run_presolve

from experiments.v7_679_paper.config import (
    BASE_ALGORITHM_DIR,
    INDIVIDUAL_DIR,
    INDIVIDUAL_ID,
    RESULT_ROOT,
)
from experiments.v7_679_paper.schema import SEED_RESULT_FIELDS


@dataclass(frozen=True)
class PreparedAlgorithm:
    algorithm_id: str
    dispatcher: object
    algorithm_source: str
    source_sha256: str
    offline_solve_sec: float
    offline_policy_build_sec: float

    @property
    def offline_total_sec(self) -> float:
        return self.offline_solve_sec + self.offline_policy_build_sec


def sha256_files(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def sha256_tree(path: Path) -> str:
    return sha256_files(sorted(p for p in path.rglob("*") if p.is_file()))


def stable_policy_seed(arrival_seed: int, algorithm_id: str) -> int:
    raw = hashlib.sha256(f"{arrival_seed}:{algorithm_id}".encode()).digest()
    return int.from_bytes(raw[:8], "big") % (2**32 - 1)


def _baseline_source_files(algorithm_id: str) -> list[Path]:
    base = BASE_ALGORITHM_DIR
    if algorithm_id.startswith("amil"):
        folder = base / "amil_makhdoumi_wei"
    elif algorithm_id.startswith("zhao"):
        folder = base / "zhao_wang_xin"
    elif algorithm_id in {"dilate", "forceopen", "myopic_ma"}:
        folder = base / "ma"
    else:
        folder = base / "jasin_sinha"
    return sorted(folder.glob("*.py"))


def algorithm_source_sha256(algorithm_id: str, *, individual_id: int = INDIVIDUAL_ID) -> str:
    """Hash an algorithm without running its (potentially expensive) presolve."""
    if algorithm_id.startswith("v7_"):
        sub = INDIVIDUAL_DIR
        return sha256_files([sub / "presolve.py", sub / "dispatch.py"])
    return sha256_files(_baseline_source_files(algorithm_id))


def prepare_algorithm(
    algorithm_id: str,
    inst,
    *,
    individual_id: int = INDIVIDUAL_ID,
    solver_threads: int = 0,
) -> PreparedAlgorithm:
    if algorithm_id.startswith("v7_"):
        sub = INDIVIDUAL_DIR
        pre_code = (sub / "presolve.py").read_text(encoding="utf-8")
        dis_code = (sub / "dispatch.py").read_text(encoding="utf-8")
        start = time.perf_counter()
        result = run_presolve(pre_code, inst, max_artifact_bytes=64_000_000)
        solve_sec = time.perf_counter() - start
        if not result.ok:
            raise RuntimeError(f"v7-{individual_id} presolve failed: {result.error}")
        start = time.perf_counter()
        dispatcher = make_dispatcher(dis_code, inst, result.artifact)
        build_sec = time.perf_counter() - start
        return PreparedAlgorithm(
            algorithm_id=algorithm_id,
            dispatcher=dispatcher,
            algorithm_source=str(sub.resolve()),
            source_sha256=algorithm_source_sha256(algorithm_id, individual_id=individual_id),
            offline_solve_sec=solve_sec,
            offline_policy_build_sec=build_sec,
        )

    prepared = prepare_baseline(algorithm_id, inst, threads=solver_threads)
    source_files = _baseline_source_files(algorithm_id)
    return PreparedAlgorithm(
        algorithm_id=algorithm_id,
        dispatcher=prepared.dispatcher,
        algorithm_source=",".join(str(p.resolve()) for p in source_files),
        source_sha256=algorithm_source_sha256(algorithm_id, individual_id=individual_id),
        offline_solve_sec=prepared.offline_solve_sec,
        offline_policy_build_sec=prepared.offline_policy_build_sec,
    )


def simulation_metrics(sim: SimResult, inst) -> dict[str, float | int]:
    records = sim.order_records or []
    arrivals = max(sim.n_arrivals, 1)
    units = max(sim.n_units, 1)
    real_boxes = sum(
        int(rec["n_boxes"]) - int(int(rec["n_fict_units"]) > 0)
        for rec in records
    )
    multi = [rec for rec in records if int(rec["n_items"]) >= 2]
    consolidation = (
        sum(int(rec["n_boxes"]) == 1 for rec in multi) / len(multi) if multi else 0.0
    )
    initial_real = float(np.asarray(inst.S, dtype=float)[1:].sum())
    final_real = float(np.asarray(sim.final_inventory, dtype=float)[1:].sum())
    return {
        "n_arrivals": sim.n_arrivals,
        "n_units": sim.n_units,
        "split_order_rate_any": sim.n_split_orders / arrivals,
        "packages_per_order_all": sim.n_boxes / arrivals,
        "real_fc_per_order": real_boxes / arrivals,
        "multi_item_consolidation_rate": consolidation,
        "fictitious_unit_rate": sim.n_fictitious_units / units,
        "fictitious_order_rate": sum(int(r["n_fict_units"]) > 0 for r in records) / arrivals,
        "ending_inventory_rate": final_real / initial_real if initial_real > 0 else math.nan,
    }


def evaluate_stationary(
    *,
    experiment: str,
    scenario: str,
    inst,
    instance_path: Path,
    instance_seed: int,
    algorithm_id: str,
    arrival_seeds: tuple[int, ...],
    individual_id: int = INDIVIDUAL_ID,
    dlp_cost: float | None = None,
    solver_threads: int = 0,
) -> list[dict]:
    if dlp_cost is None:
        metric_solution = solve_dlp(inst, output_flag=0)
        dlp_cost = float(metric_solution.optimal_cost)
    prepared = prepare_algorithm(
        algorithm_id, inst, individual_id=individual_id,
        solver_threads=solver_threads,
    )
    instance_hash = sha256_tree(instance_path)
    max_order_size = max(map(len, inst.order_types))
    rows = []

    for arrival_seed in arrival_seeds:
        dispatch_sec = 0.0

        def timed(q, j, S, rng, t):
            nonlocal dispatch_sec
            start = time.perf_counter()
            allocation = prepared.dispatcher(q, j, S, rng, t)
            dispatch_sec += time.perf_counter() - start
            return allocation

        sim = simulate(
            inst,
            timed,
            policy_name=algorithm_id,
            pass_period=True,
            record_orders=True,
            arrival_seed=int(arrival_seed),
            policy_seed=stable_policy_seed(int(arrival_seed), algorithm_id),
        )
        now = datetime.now(timezone.utc).isoformat()
        run_key = (
            f"{experiment}|{scenario}|{inst.meta['name']}|{arrival_seed}|"
            f"{algorithm_id}|{prepared.source_sha256}|{instance_hash}"
        )
        row = {
            "run_id": hashlib.sha256(run_key.encode()).hexdigest()[:20],
            "experiment": experiment,
            "scenario": scenario,
            "instance_name": inst.meta["name"],
            "instance_seed": int(instance_seed),
            "arrival_seed": int(arrival_seed),
            "algorithm_id": algorithm_id,
            "algorithm_source": prepared.algorithm_source,
            "source_sha256": prepared.source_sha256,
            "instance_sha256": instance_hash,
            "horizon_periods": int(inst.T),
            "n_regions": int(inst.n_regions),
            "n_real_facilities": int(inst.n_facilities - 1),
            "n_items": int(inst.n_items),
            "max_order_size": int(max_order_size),
            "cost": float(sim.total_cost),
            "dlp_cost": dlp_cost,
            "regret_vs_dlp": float(sim.total_cost / dlp_cost),
            **simulation_metrics(sim, inst),
            "dispatch_total_sec": dispatch_sec,
            "dispatch_ms_per_order": 1000.0 * dispatch_sec / max(sim.n_arrivals, 1),
            "offline_solve_sec": prepared.offline_solve_sec,
            "offline_policy_build_sec": prepared.offline_policy_build_sec,
            "offline_total_sec": prepared.offline_total_sec,
            "status": "ok",
            "error_type": "",
            "created_at": now,
        }
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict], fieldnames: tuple[str, ...] | list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(fieldnames or rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def merge_resume(existing: list[dict], new_rows: list[dict]) -> list[dict]:
    merged = {row["run_id"]: row for row in existing}
    merged.update({row["run_id"]: row for row in new_rows})
    return sorted(
        merged.values(),
        key=lambda r: (
            r.get("scenario", ""), r.get("instance_name", ""),
            r.get("algorithm_id", ""), int(r.get("arrival_seed", 0)),
        ),
    )


def environment_manifest(command: list[str], config: dict) -> dict:
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "config": config,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "numpy": np.__version__,
        },
    }


def aggregate(rows: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        if row.get("status") == "ok":
            grouped.setdefault(row["algorithm_id"], []).append(row)
    numeric = (
        "cost", "regret_vs_dlp", "offline_total_sec", "dispatch_ms_per_order",
        "split_order_rate_any", "packages_per_order_all", "real_fc_per_order",
        "multi_item_consolidation_rate", "fictitious_unit_rate",
        "fictitious_order_rate", "ending_inventory_rate",
    )
    out = []
    for algorithm_id, group in sorted(grouped.items()):
        result = {"algorithm_id": algorithm_id, "n_runs": len(group)}
        for field in numeric:
            values = [float(r[field]) for r in group]
            mean = statistics.fmean(values)
            sd = statistics.stdev(values) if len(values) > 1 else 0.0
            result[f"mean_{field}"] = mean
            result[f"sd_{field}"] = sd
            result[f"ci95_low_{field}"] = mean - 1.96 * sd / math.sqrt(len(values))
            result[f"ci95_high_{field}"] = mean + 1.96 * sd / math.sqrt(len(values))
        out.append(result)
    return out


def write_manifest(out_dir: Path, manifest: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def result_path(experiment: str) -> Path:
    names = {
        "E1": "E1_main_table", "E2": "E2_scaling",
        "E3": "E3_lineage", "E4": "E4_late_shift",
    }
    return RESULT_ROOT / names[experiment]
