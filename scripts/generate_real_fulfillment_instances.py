"""Build the three fixed-geography instances from the tables in the project brief."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from static.src.scenarios.jasin_sinha import (  # noqa: E402
    DEFAULT_SIZE_WEIGHTS,
    LEGACY_SIZE_MASS,
    Instance,
    _build_costs,
)
from static.src.utils.geo import distance_matrix  # noqa: E402

SCENARIOS = (
    ("cn_cainiao", "中国 · 菜鸟", 300, 50, 60_000, 125_594, 37),
    ("us_amazon", "美国 · Amazon", 387, 200, 90_000, 90_000, 10),
    ("jp_rakuten", "日本 · 乐天", 793, 10, 9_159, 9_159, 10),
)
ARRIVAL_RATE = 0.9
P_STOCK = 0.5
CSL = 0.9
PENALTY = 2.0


def table_rows(document, title, kind, expected):
    """Read the inline appendix tables, preserving the listed row order."""
    tables = re.findall(r"<summary>([^<]+)</summary>(.*?)</details>", document, re.S)
    matching = [body for caption, body in tables if caption.startswith(title) and kind in caption]
    if len(matching) != 1:
        raise ValueError(f"expected one appendix table for {title} {kind}")
    lines = [line for line in matching[0].splitlines() if line.startswith("|")]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]
    if len(rows) != expected or len({row[0] for row in rows}) != expected:
        raise ValueError(f"{title} {kind}: expected {expected} rows with distinct IDs")
    return rows


def geography(document, name, title, n_regions, n_warehouses):
    cities = [
        dict(id=code, name=city, area=area, lat=float(lat), lon=float(lon),
             population=int(pop.replace(",", "")))
        for code, city, area, lat, lon, pop in table_rows(document, title, "需求区", n_regions)
    ]
    facilities = []
    city_ids = {city["id"] for city in cities}
    for row in table_rows(document, title, "仓点", n_warehouses):
        if name == "cn_cainiao":
            code, city, lat, lon, region = row
            fields = dict(demand_region_id=region)
        elif name == "us_amazon":
            code, city, area, lat, lon, region, facility_type = row
            fields = dict(area=area, demand_region_id=region, facility_type=facility_type)
        else:
            code, city, lat, lon, address, geocode = row
            fields = dict(address=address, reverse_geocode=geocode)
        if fields.get("demand_region_id") and fields["demand_region_id"] not in city_ids:
            raise ValueError(f"warehouse {code} refers to an unknown region")
        facilities.append(dict(id=code, name=city, lat=float(lat), lon=float(lon), **fields))
    for node in [*cities, *facilities]:
        if not (-90 <= node["lat"] <= 90 and -180 <= node["lon"] <= 180):
            raise ValueError(f"invalid coordinates for {node['id']}")
    if any(city["population"] <= 0 for city in cities):
        raise ValueError(f"{title} has a nonpositive population")
    return cities, facilities


def extended_weights(base, max_size):
    """Continue the existing 1–7 weights with a halving tail for larger baskets."""
    return np.array([base.get(size, base[7] * 0.5 ** (size - 7))
                     for size in range(1, max_size + 1)])


def draw_baskets(rng, n_items, n_orders, max_size, equal_size_counts):
    if n_orders < max_size:
        raise ValueError("need at least one order type of each basket size")
    if equal_size_counts:
        counts = np.full(max_size, n_orders // max_size, dtype=int)
        counts[:n_orders % max_size] += 1
    else:
        weights = extended_weights(DEFAULT_SIZE_WEIGHTS, max_size)
        quotas = (n_orders - max_size) * weights / weights.sum()
        counts = 1 + quotas.astype(int)
        remainder = n_orders - counts.sum()
        counts[np.argsort(-(quotas % 1), kind="stable")[:remainder]] += 1

    # Partition a permutation across the initial baskets to maximize SKU coverage.
    # Fill the remaining quotas with unique, independently sampled baskets.
    unused_skus = rng.permutation(n_items)
    assigned = 0
    orders_by_size = [[] for _ in counts]
    for size in range(max_size, 0, -1):
        baskets = orders_by_size[size - 1]
        used = set()
        while len(baskets) < counts[size - 1]:
            items = unused_skus[assigned:assigned + size].tolist()
            assigned += len(items)
            if not items:
                items = rng.choice(n_items, size=size, replace=False).tolist()
            elif len(items) < size:
                while len(items) < size:
                    item = int(rng.integers(n_items))
                    if item not in items:
                        items.append(item)
            basket = tuple(sorted(items))
            if basket not in used:
                used.add(basket)
                baskets.append(basket)
    expected_coverage = min(n_items, int(np.dot(counts, np.arange(1, max_size + 1))))
    if assigned != expected_coverage:
        raise ValueError("basket quotas did not cover the expected number of SKUs")
    return [basket for group in orders_by_size for basket in group], counts


def initial_inventory(rng, item_prob, population_share, distances, horizon):
    """Legacy stocking and safety stock with separable order and region probabilities."""
    n_facilities, n_regions = distances.shape
    n_items = len(item_prob)
    stocked = rng.random((n_facilities, n_items)) < P_STOCK
    missing = np.flatnonzero(~stocked.any(axis=0))
    stocked[rng.integers(n_facilities, size=len(missing)), missing] = True
    # For each region, scan warehouses in increasing distance and assign
    # each SKU to its nearest warehouse that carries it.
    served_share = np.zeros((n_facilities, n_items))
    nearest_first = np.argsort(distances, axis=0, kind="stable")
    for region in range(n_regions):
        unassigned = np.ones(n_items, dtype=bool)
        for facility in nearest_first[:, region]:
            assigned = unassigned & stocked[facility]
            served_share[facility, assigned] += population_share[region]
            unassigned[assigned] = False
            if not unassigned.any():
                break
    mean = horizon * item_prob * served_share
    return np.vstack([np.full(n_items, np.inf), np.ceil(mean + norm.ppf(CSL) * np.sqrt(mean))])


def create_instance(document, scenario, seed, horizon, source_hash, *, order_types=None, suffix=""):
    name, title, n_regions, n_warehouses, n_items, n_orders, max_size = scenario
    if order_types is not None:
        n_orders = order_types
    cities, facilities = geography(document, name, title, n_regions, n_warehouses)
    population = np.array([city["population"] for city in cities], dtype=float)
    population_share = population / population.sum()
    dist = distance_matrix(
        np.array([(f["lat"], f["lon"]) for f in facilities]),
        np.array([(c["lat"], c["lon"]) for c in cities]),
    )
    d = np.vstack([np.full(n_regions, 2.0 * dist.max()), dist])
    rng = np.random.default_rng(seed)
    equal_size_counts = name != "cn_cainiao"
    baskets, size_counts = draw_baskets(rng, n_items, n_orders, max_size, equal_size_counts)
    size_mass = extended_weights(LEGACY_SIZE_MASS, max_size)
    size_mass /= size_mass.sum()
    order_prob = np.repeat(ARRIVAL_RATE * size_mass / size_counts, size_counts)
    lam = order_prob[:, None] * population_share[None, :]
    item_prob = np.zeros(n_items)
    for basket, prob in zip(baskets, order_prob):
        item_prob[list(basket)] += prob
    S = initial_inventory(rng, item_prob, population_share, dist, horizon)
    c, b = _build_costs(d, 1, PENALTY)
    return Instance(
        n_items=n_items, n_regions=n_regions, n_facilities=n_warehouses + 1,
        n_order_types=n_orders, T=horizon, order_types=baskets, lam=lam,
        lam0=1.0 - ARRIVAL_RATE, S=S, c=np.broadcast_to(c, (n_warehouses + 1, n_items, n_regions)),
        b=b, d=d, region_pop=population,
        meta=dict(
            name=name + suffix, source="four_fulfillment_instances.md", source_sha256=source_hash,
            cities=cities, facilities=facilities, seed=seed, base_T=horizon, theta=1,
            arrival_rate=ARRIVAL_RATE, p_stock=P_STOCK, csl=CSL, fictitious_penalty=PENALTY,
            max_order_size=max_size, city_selection="fixed_document_order",
            facility_strategy="fixed_document_order", distance_unit="mile",
            order_size_strategy="equal_counts" if equal_size_counts else "extended_default_weights",
            order_size_counts=size_counts.tolist(), order_size_probability=size_mass.tolist(),
            active_skus=int(np.count_nonzero(item_prob)),
            lambda_strategy="population_share_times_order_probability",
            inventory_strategy="legacy_poisson_separable",
            cost_storage="c_per_facility_region",
        ),
    )


def write_geography(folder, instance):
    for filename, records in [("demand_regions.csv", instance.meta["cities"]),
                              ("warehouses.csv", instance.meta["facilities"])]:
        with (folder / filename).open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "static/data/real_fulfillment_instances/four_fulfillment_instances.md")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "static/data/real_fulfillment_instances")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=10_000)
    parser.add_argument("--order-types", type=int, help="override the number of combinations in each scenario")
    parser.add_argument("--suffix", default="", help="suffix appended to each instance name")
    args = parser.parse_args()
    destination = args.out_dir.resolve()
    if destination.exists():
        parser.error(f"output already exists: {destination}")
    if args.horizon <= 0:
        parser.error("--horizon must be positive")
    if args.order_types is not None and args.order_types < max(s[-1] for s in SCENARIOS):
        parser.error("--order-types must allow at least one basket of each size")
    if not re.fullmatch(r"[a-zA-Z0-9_-]*", args.suffix):
        parser.error("--suffix may contain only letters, digits, underscores and hyphens")
    source = args.source.read_bytes()
    source_hash = hashlib.sha256(source).hexdigest()
    document = source.decode("utf-8")
    with TemporaryDirectory(prefix=".real-fulfillment-", dir=destination.parent) as staging:
        panel = Path(staging) / "instances"
        manifest = {"source": str(args.source), "source_sha256": source_hash, "instances": []}
        for scenario in SCENARIOS:
            instance = create_instance(document, scenario, args.seed, args.horizon, source_hash,
                                       order_types=args.order_types, suffix=args.suffix)
            folder = instance.save(panel, name=instance.meta["name"], compact_costs=True)
            write_geography(folder, instance)
            manifest["instances"].append(dict(
                name=folder.name, seed=args.seed, horizon=args.horizon, regions=instance.n_regions,
                real_warehouses=instance.n_facilities - 1, skus=instance.n_items,
                order_types=instance.n_order_types, max_basket_size=max(map(len, instance.order_types)),
                active_skus=instance.meta["active_skus"],
            ))
            print(folder.name, flush=True)
            del instance
        (panel / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        panel.rename(destination)


if __name__ == "__main__":
    main()
