#!/usr/bin/env python3
"""Generate common-model reconstructions of the papers' native test settings.

These instances use the authors' warm-up city/facility CSVs and reported model
parameters, but deliberately use this repository's common Instance format and
RNG.  They are suitable for controlled algorithm comparison, not for claiming
bit-for-bit reproduction of the papers' published tables.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from static.src.scenarios.jasin_sinha import make_instance  # noqa: E402


DEFAULT_OUT = REPO_ROOT / "static/data/paper_native_instances"
MA_ROOT = REPO_ROOT / "baselines/multi_item_e_commerce_fulfillment"
AMIL_ROOT = REPO_ROOT / (
    "baselines/multi-item-order-fulfillment_AA_AM_YW/ORDER_FULFILLMENT/Data"
)


def _make(profile: str, seed: int):
    if profile == "ma_warmup_n5":
        root, horizon, max_size = MA_ROOT, 10_000, 5
    elif profile == "amil_iid_n2":
        root, horizon, max_size = AMIL_ROOT, 1_000, 2
    elif profile == "amil_iid_n5":
        root, horizon, max_size = AMIL_ROOT, 1_000, 5
    else:
        raise ValueError(profile)
    name = f"{profile}_s{seed:04d}"
    # Both public repositories store headerless CSVs.  Pass normalized frames
    # explicitly so the common scenario factory does not mistake row 1 for a
    # header.
    city_path = root / "cities_warmup.csv"
    facility_path = root / "fulfillment_centers_warmup.csv"
    city_first = city_path.read_text(encoding="utf-8-sig").split(",", 1)[0].lower()
    fac_first = facility_path.read_text(encoding="utf-8-sig").split(",", 1)[0].lower()
    cities = pd.read_csv(city_path) if city_first == "city" else pd.read_csv(
        city_path, header=None,
        names=["name", "state", "lat", "lon", "population"],
    )
    facilities = pd.read_csv(facility_path) if fac_first == "facility" else pd.read_csv(
        facility_path, header=None,
        names=["name", "state", "lat", "lon"],
    )
    cities = cities.rename(columns={
        "City": "name", "State": "state", "Latitude": "lat",
        "Longitude": "lon", "Population": "population",
    })
    facilities = facilities.rename(columns={
        "Facility": "name", "State": "state", "Latitude": "lat",
        "Longitude": "lon",
    })
    inst = make_instance(
        n_items=20,
        n_regions=10,
        n_facilities=6,  # five real FCs plus dummy facility 0
        n_order_types=5 * max_size,
        T=horizon,
        theta=1,
        p_stock=0.75,
        csl=float(norm.cdf(0.5)) if profile.startswith("ma_") else 0.5,
        max_order_size=max_size,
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
    inst.meta["paper_profile"] = profile
    inst.meta["paper_setting_note"] = (
        "Common-model reconstruction using authors' CSVs and reported parameters; "
        "not the authors' original RNG stream."
    )
    return inst


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", nargs="+", default=[
        "ma_warmup_n5", "amil_iid_n2", "amil_iid_n5"
    ])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for profile in args.profiles:
        for seed in args.seeds:
            inst = _make(profile, seed)
            path = inst.save(args.out_dir, name=inst.meta["name"])
            manifest.append({"profile": profile, "seed": seed, "path": str(path)})
            print(path)
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
