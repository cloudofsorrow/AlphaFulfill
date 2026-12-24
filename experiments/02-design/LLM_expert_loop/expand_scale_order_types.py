"""Extend the High and Max basket catalogs while retaining the old instances."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np

from experiment_store import sha256
from static.src.scenarios.jasin_sinha import (
    DEFAULT_SIZE_WEIGHTS, Instance, _build_inventory_poisson, _build_lambda,
    _draw_order_types,
)

SCALE = ROOT / "static/data/instances/scale-5x10"
COUNTS = {"high": (78, 120), "max": (260, 600)}
INSTANCE_IDS = range(81, 86)


def expanded(source: Path, old_count: int, new_count: int) -> Instance:
    instance = Instance.load(source)
    info = instance.meta
    assert instance.n_order_types == old_count
    assert (info["order_size_strategy"], info["lambda_strategy"], info["inventory_strategy"]) == (
        "fixed", "fixed", "poisson",
    )
    seed, max_size = info["seed"], info["max_order_size"]
    stocking_rng = np.random.default_rng(seed)
    old_catalog = _draw_order_types(stocking_rng, instance.n_items, old_count, max_size, DEFAULT_SIZE_WEIGHTS)
    orders = _draw_order_types(np.random.default_rng(seed), instance.n_items, new_count, max_size,
                              DEFAULT_SIZE_WEIGHTS)
    assert old_catalog == instance.order_types == orders[:old_count]
    assert len(orders) == len(set(orders)) == new_count
    lam, lam0 = _build_lambda(stocking_rng, orders, instance.region_pop, info["arrival_rate"])
    # Reuse the original stocking random stream; safety-stock quantities follow the updated demand.
    inventory = _build_inventory_poisson(
        stocking_rng, instance.n_items, instance.n_facilities, instance.n_regions,
        orders, lam, instance.d, instance.T, info["p_stock"], info["csl"],
    )
    metadata = {k: v for k, v in info.items() if k not in {"n_order_types", "order_types", "lam0"}}
    metadata.update(order_catalog_parent=info["name"] + "_old",
                    previous_n_order_types=old_count,
                    parent_arrays_sha256=sha256(source / "arrays.npz"))
    return replace(instance, n_order_types=new_count, order_types=orders, lam=lam, lam0=lam0,
                   S=inventory, meta=metadata)


def main():
    with TemporaryDirectory(prefix=".catalog-", dir=SCALE) as build:
        staged = []
        for tier, (old_count, new_count) in COUNTS.items():
            for seed in INSTANCE_IDS:
                path = SCALE / tier / f"{tier}_{seed:03d}"
                old = path.with_name(path.name + "_old")
                if old.exists() and path.exists():
                    assert Instance.load(old).n_order_types == old_count
                    assert Instance.load(path).n_order_types == new_count
                    print(f"{path.name}: {old_count} → {new_count} (already present)")
                    continue
                source = old if old.exists() else path
                new = expanded(source, old_count, new_count)
                stage = new.save(Path(build), name=path.name)
                check = Instance.load(stage)
                previous = Instance.load(source)
                assert check.order_types[:old_count] == previous.order_types
                assert all(np.array_equal(getattr(check, k), getattr(previous, k))
                           for k in ("b", "c", "d", "region_pop"))
                assert np.allclose(check.lam.sum(axis=0), previous.lam.sum(axis=0), atol=1e-12)
                staged.append((path, old, stage, old_count, new_count))
        for path, old, stage, old_count, new_count in staged:
            if not old.exists():
                path.rename(old)
            stage.rename(path)
            print(f"{path.name}: {old_count} → {new_count}; previous instance at {old.name}")


if __name__ == "__main__":
    main()
