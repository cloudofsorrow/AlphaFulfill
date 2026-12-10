"""Generate a new static panel with the model settings of one saved reference.

The caller chooses disjoint seeds and a fresh output directory for each split.
This does not automatically declare any split to be a sealed paper test set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from static.src.scenarios.jasin_sinha import Instance, make_instance  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True,
                        help="saved instance supplying model/geography parameters")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--name-prefix", type=str, default="panel")
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("--seeds contains duplicates")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error(f"output panel is not empty: {args.out_dir}")
    reference = Instance.load(args.reference)
    meta = reference.meta
    if not meta.get("cities") or not meta.get("facilities"):
        parser.error("reference meta.json must contain cities and facilities")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for seed in args.seeds:
        name = f"{args.name_prefix}_s{seed}"
        instance = make_instance(
            n_items=reference.n_items,
            n_regions=reference.n_regions,
            n_facilities=reference.n_facilities,
            n_order_types=reference.n_order_types,
            T=int(meta.get("base_T", reference.T)),
            theta=int(meta.get("theta", 1)),
            p_stock=float(meta["p_stock"]),
            csl=float(meta["csl"]),
            max_order_size=int(meta["max_order_size"]),
            arrival_rate=float(meta["arrival_rate"]),
            fictitious_penalty=float(meta.get("fictitious_penalty", 2.0)),
            cities=pd.DataFrame(meta["cities"]),
            facilities=pd.DataFrame(meta["facilities"]),
            city_selection=str(meta.get("city_selection", "top")),
            order_size_strategy=str(meta["order_size_strategy"]),
            lambda_strategy=str(meta["lambda_strategy"]),
            inventory_strategy=str(meta["inventory_strategy"]),
            name=name,
            seed=seed,
        )
        saved = instance.save(args.out_dir, name=name)
        items.append({
            "name": name,
            "seed": seed,
            "meta_sha256": _sha256(saved / "meta.json"),
            "arrays_sha256": _sha256(saved / "arrays.npz"),
        })
        print(saved)
    manifest = {
        "reference": str(args.reference.resolve()),
        "reference_meta_sha256": _sha256(args.reference / "meta.json"),
        "reference_arrays_sha256": _sha256(args.reference / "arrays.npz"),
        "instances": items,
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
