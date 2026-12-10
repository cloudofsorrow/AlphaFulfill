"""Generate the fixed paper-style instances used by E1, E2, and E4."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
from scipy.stats import norm

from static.src.scenarios.jasin_sinha import make_instance, standardize_city_df, standardize_facility_df

from experiments.v7_679_paper.config import (
    E1_DIR,
    E2_DIR,
    E2_HORIZONS,
    E2_MAX_ORDER_SIZES,
    E2_REAL_FACILITY_COUNTS,
    E2_REGION_COUNTS,
    E4_DIR,
    INSTANCE_SEEDS,
    MA_DATA,
)


def _read_headerless(path: Path, names: list[str]) -> pd.DataFrame:
    first = path.read_text(encoding="utf-8-sig").split(",", 1)[0].strip().lower()
    if first in {"city", "facility", "name"}:
        return pd.read_csv(path)
    return pd.read_csv(path, header=None, names=names)


def _cities(full: bool) -> pd.DataFrame:
    filename = "cities.csv" if full else "cities_warmup.csv"
    frame = _read_headerless(
        MA_DATA / filename,
        ["name", "state", "lat", "lon", "population"],
    )
    return standardize_city_df(frame)


def _facilities(full: bool, n_real: int) -> pd.DataFrame:
    filename = "fulfillment_centers.csv" if full else "fulfillment_centers_warmup.csv"
    frame = _read_headerless(
        MA_DATA / filename,
        ["name", "state", "lat", "lon"],
    )
    frame = standardize_facility_df(frame)
    if n_real > len(frame):
        raise ValueError(f"requested {n_real} real FCs, only {len(frame)} available")
    return frame.iloc[:n_real].reset_index(drop=True)


def _digest_tree(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(p for p in path.rglob("*") if p.is_file()):
        digest.update(str(child.relative_to(path)).encode())
        digest.update(child.read_bytes())
    return digest.hexdigest()


def _save(inst, base: Path, experiment: str, scenario: str, seed: int) -> dict:
    inst.meta.update(
        experiment=experiment,
        scenario=scenario,
        instance_seed=int(seed),
        generator="experiments.v7_679_paper.instances",
        fixed_instance=True,
    )
    path = inst.save(base, name=inst.meta["name"])
    return {
        "experiment": experiment,
        "scenario": scenario,
        "instance_seed": int(seed),
        "name": inst.meta["name"],
        "path": str(path.resolve()),
        "sha256": _digest_tree(path),
        "horizon_periods": int(inst.T),
        "n_regions": int(inst.n_regions),
        "n_real_facilities": int(inst.n_facilities - 1),
        "n_items": int(inst.n_items),
        "max_order_size": max(map(len, inst.order_types)),
    }


def _make(
    *,
    name: str,
    seed: int,
    horizon: int,
    n_regions: int,
    n_real_facilities: int,
    n_items: int,
    max_order_size: int,
):
    full = n_regions > 10 or n_real_facilities > 5
    cities = _cities(full).sort_values("population", ascending=False).head(n_regions).reset_index(drop=True)
    facilities = _facilities(full, n_real_facilities)
    return make_instance(
        n_items=n_items,
        n_regions=n_regions,
        n_facilities=n_real_facilities + 1,
        n_order_types=5 * max_order_size if n_items <= 20 else 10 * max_order_size,
        T=horizon,
        theta=1,
        p_stock=0.75,
        csl=float(norm.cdf(0.5)),
        max_order_size=max_order_size,
        arrival_rate=1.0,
        cities=cities,
        facilities=facilities,
        facility_strategy="csv",
        order_size_strategy="dirichlet",
        lambda_strategy="dirichlet",
        inventory_strategy="binomial",
        name=name,
        seed=seed,
    )


def generate_e1(seeds: tuple[int, ...] = INSTANCE_SEEDS) -> list[dict]:
    rows = []
    scenario = "canonical_10city_5fc_20item_n5"
    for seed in seeds:
        name = f"{scenario}_s{seed}"
        inst = _make(
            name=name,
            seed=seed,
            horizon=10_000,
            n_regions=10,
            n_real_facilities=5,
            n_items=20,
            max_order_size=5,
        )
        rows.append(_save(inst, E1_DIR, "E1", scenario, seed))
    _write_manifest(E1_DIR, rows)
    return rows


def generate_e2(seeds: tuple[int, ...] = INSTANCE_SEEDS) -> list[dict]:
    """Generate the complete planned scale grid; reports may select a subset."""
    rows = []
    # Main 99-city x horizon x q_max grid.
    for seed in seeds:
        for horizon in E2_HORIZONS:
            for qmax in E2_MAX_ORDER_SIZES:
                scenario = f"large_99city_10fc_100item_h{horizon}_n{qmax}"
                inst = _make(
                    name=f"{scenario}_s{seed}", seed=seed, horizon=horizon,
                    n_regions=99, n_real_facilities=10, n_items=100,
                    max_order_size=qmax,
                )
                rows.append(_save(inst, E2_DIR, "E2", scenario, seed))
        # City sweep at a fixed central setting.
        for regions in E2_REGION_COUNTS:
            scenario = f"city_sweep_{regions}city_5fc_20item_h10000_n5"
            inst = _make(
                name=f"{scenario}_s{seed}", seed=seed, horizon=10_000,
                n_regions=regions, n_real_facilities=5, n_items=20,
                max_order_size=5,
            )
            rows.append(_save(inst, E2_DIR, "E2", scenario, seed))
        # Facility sweep at a fixed central setting.
        for n_real in E2_REAL_FACILITY_COUNTS:
            scenario = f"facility_sweep_10city_{n_real}fc_20item_h10000_n5"
            inst = _make(
                name=f"{scenario}_s{seed}", seed=seed, horizon=10_000,
                n_regions=10, n_real_facilities=n_real, n_items=20,
                max_order_size=5,
            )
            rows.append(_save(inst, E2_DIR, "E2", scenario, seed))
    _write_manifest(E2_DIR, rows)
    return rows


def generate_e4(seeds: tuple[int, ...] = INSTANCE_SEEDS) -> list[dict]:
    """E4 stores base instances; piecewise demand variants are run-time views."""
    rows = []
    scenario = "late_shift_10city_5fc_20item_h10000_n5"
    for seed in seeds:
        inst = _make(
            name=f"{scenario}_s{seed}", seed=seed, horizon=10_000,
            n_regions=10, n_real_facilities=5, n_items=20,
            max_order_size=5,
        )
        rows.append(_save(inst, E4_DIR, "E4", scenario, seed))
    _write_manifest(E4_DIR, rows)
    return rows


def _write_manifest(base: Path, rows: list[dict]) -> None:
    base.mkdir(parents=True, exist_ok=True)
    (base / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "instances": rows}, indent=2),
        encoding="utf-8",
    )


def generate(experiment: str, seeds: tuple[int, ...] = INSTANCE_SEEDS) -> dict[str, list[dict]]:
    key = experiment.upper()
    out = {}
    if key in {"ALL", "E1", "E3"}:
        out["E1"] = generate_e1(seeds)
    if key in {"ALL", "E2"}:
        out["E2"] = generate_e2(seeds)
    if key in {"ALL", "E4"}:
        out["E4"] = generate_e4(seeds)
    if key not in {"ALL", "E1", "E2", "E3", "E4"}:
        raise ValueError(f"unknown experiment {experiment!r}")
    return out

