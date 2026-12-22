"""Synthetic problem instance generator for Jasin & Sinha (2015) §5.1 + EC.3.

The paper randomly samples:
- |I| items, |Q| order types of size 1..7
- arrival probabilities λ^q_j ∝ population(j), uniform across orders of the same size
- per-facility stocking with Bernoulli(p_stock); initial inventory = expected
  demand of the nearest cities for that item + a CSL-based safety stock
- a fictitious facility 0 with infinite stock and inflated cost

Cost parameters follow the linear-regression fit reported in §5.1:
    cost(n,k,j) = 8.759 + 0.423·n + 0.000541·n·d_kj
=>  b_{k,j} = 8.759
    c_{k,i,j} = 0.423 + 0.000541·d_kj

------------------------------------------------------------------------
Modular design (2026-05-21 refactor)
------------------------------------------------------------------------
Each sub-component (cities, facilities, order-types, λ, inventory, costs)
can be controlled independently via ``make_instance(..., strategy=...)``
parameters, and city / facility data can be passed in directly as
DataFrames for plug-and-play geography replacement (e.g. Chinese cities).

Backward compatibility: default arguments still produce the exact same
instance as before, so existing smoke tests and experiment scripts run
unchanged.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass, field
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

from static.src.utils.geo import distance_matrix


# Cost constants from the regression in §5.1 of Jasin & Sinha (2015)
FIXED_COST_REAL = 8.759
VAR_COST_INTERCEPT = 0.423
VAR_COST_PER_MILE = 0.000541


# --- Order size distribution -------------------------------------------------
# Paper cites Xu et al. (2009): ~65% of orders are 1-item; multi-item orders
# are mostly 2-3 items. We use this as a default size distribution when

# building order types of size 1..max_size. # TODO: 在这里决定订单类型分布
DEFAULT_SIZE_WEIGHTS = {1: 0.45, 2: 0.30, 3: 0.15, 4: 0.05, 5: 0.03, 6: 0.015, 7: 0.005}
# Legacy fixed mass used in the old _build_lambda (kept for backward compat)
LEGACY_SIZE_MASS = {1: 0.55, 2: 0.25, 3: 0.10, 4: 0.05, 5: 0.03, 6: 0.015, 7: 0.005}


@dataclass
class Instance:
    """A fully-specified instance of the EOF problem."""

    # Index sets (sizes)
    n_items: int            # |I|
    n_regions: int          # |J|
    n_facilities: int       # |K| (includes index 0 = fictitious facility)
    n_order_types: int      # |Q|
    T: int                  # selling-horizon length (paper sets θT total periods)

    # Decision data
    order_types: list[tuple[int, ...]]      # Q items per type, item indices
    lam: np.ndarray                          # (|Q|, |J|) per-period arrival prob
    lam0: float                              # prob. of no arrival in a period
    S: np.ndarray                            # (|K|, |I|) initial inventory; row 0 = +inf
    c: np.ndarray                            # (|K|, |I|, |J|) variable cost
    b: np.ndarray                            # (|K|, |J|) fixed cost
    d: np.ndarray                            # (|K|, |J|) facility-region distance
    region_pop: np.ndarray                   # (|J|,) demand weights

    # Provenance
    meta: dict = field(default_factory=dict)

    def total_arrival_prob(self) -> float:
        return self.lam.sum() + self.lam0

    # ------------------------------------------------------------------
    # Unified contract with dynamic InstanceView
    # ------------------------------------------------------------------
    # A static instance is the special case "at period 0 with nothing
    # observed": presolve code written against the dynamic contract
    # (periods_remaining / remaining_view) works unchanged on it.
    @property
    def period_index(self) -> int:
        return 0

    @property
    def horizon(self) -> int:
        return self.T

    @property
    def periods_remaining(self) -> int:
        return self.T

    def remaining_view(self) -> "Instance":
        return self

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(
        self, root_dir: Path | str, name: str | None = None, *, compact_costs: bool = False,
    ) -> Path:
        """Serialize instance to disk and write a business-card README.

        Returns the output directory path.
        """
        out_dir = Path(root_dir) / name
        out_dir.mkdir(parents=True, exist_ok=True)

        # A broadcast cost tensor repeats the same warehouse-region cost for each SKU.
        if compact_costs:
            if self.n_items > 1 and self.c.strides[1] != 0:
                raise ValueError("compact_costs requires costs broadcast across SKUs")
            costs = {"c_per_facility_region": self.c[:, 0, :]}
        else:
            costs = {"c": self.c}
        np.savez_compressed(
            out_dir / "arrays.npz",
            lam=self.lam,
            S=self.S,
            b=self.b,
            d=self.d,
            region_pop=self.region_pop,
            **costs,
        )

        # JSON-serializable metadata
        payload = {
            "n_items": self.n_items,
            "n_regions": self.n_regions,
            "n_facilities": self.n_facilities,
            "n_order_types": self.n_order_types,
            "T": self.T,
            "order_types": [list(q) for q in self.order_types],
            "lam0": float(self.lam0),
        }
        payload.update(self.meta)
        with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)

        # Business card
        _write_instance_card(out_dir, name, payload)
        return out_dir

    @classmethod
    def load(cls, instance_dir: Path | str) -> "Instance":
        """Load a previously saved instance."""
        dpath = Path(instance_dir)
        with open(dpath / "meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)

        with np.load(dpath / "arrays.npz") as ar:
            if "c" in ar.files:
                costs = ar["c"]
            else:
                per_route = ar["c_per_facility_region"]
                route_shape = (meta["n_facilities"], meta["n_regions"])
                if per_route.shape != route_shape:
                    raise ValueError(f"expected costs for {route_shape} warehouse-region pairs")
                costs = np.broadcast_to(
                    per_route[:, None, :],
                    (meta["n_facilities"], meta["n_items"], meta["n_regions"]),
                )
            return cls(
                n_items=meta["n_items"],
                n_regions=meta["n_regions"],
                n_facilities=meta["n_facilities"],
                n_order_types=meta["n_order_types"],
                T=meta["T"],
                order_types=[tuple(q) for q in meta["order_types"]],
                lam=ar["lam"],
                lam0=meta["lam0"],
                S=ar["S"],
                c=costs,
                b=ar["b"],
                d=ar["d"],
                region_pop=ar["region_pop"],
                meta=meta,
            )


# ---------------------------------------------------------------------------
# Nickname generator for default instance names
# ---------------------------------------------------------------------------
_ADJECTIVES = [
    "swift", "brave", "calm", "bright", "noble", "keen", "wild", "quiet",
    "bold", "gentle", "fierce", "loyal", "sharp", "grand", "humble",
]
_NOUNS = [
    "eagle", "fox", "bear", "wolf", "hawk", "deer", "owl", "lynx",
    "crane", "raven", "elk", "moose", "tiger", "panda", "koala",
]


def _generate_instance_name() -> str:
    adj = random.choice(_ADJECTIVES)
    noun = random.choice(_NOUNS)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{adj}-{noun}-{ts}"


# ---------------------------------------------------------------------------
# Business-card (README) writer
# ---------------------------------------------------------------------------
def _write_instance_card(out_dir: Path, name: str, meta: dict) -> None:
    cities = meta.get("cities", [])
    facilities = meta.get("facilities", [])
    city_names = [c.get("name", "?") for c in cities]
    fc_names = [f.get("name", "?") for f in facilities]

    lines = [
        f"# Instance: `{name}`",
        "",
        f"**Generated**: {meta.get('timestamp', datetime.now().isoformat())}",
        f"**Seed**: {meta.get('seed', 'N/A')}",
        "",
        "## Dimensions",
        "",
        f"| Parameter | Value |",
        f"|-----------|-------|",
        f"| Items (|I|) | {meta.get('n_items', '?')} |",
        f"| Regions (|J|) | {meta.get('n_regions', '?')} |",
        f"| Facilities (|K|) | {meta.get('n_facilities', '?')} (incl. fictitious) |",
        f"| Order types (|Q|) | {meta.get('n_order_types', '?')} |",
        f"| Horizon T | {meta.get('T', '?')} |",
        f"| Base T | {meta.get('base_T', '?')} |",
        f"| Theta | {meta.get('theta', '?')} |",
        "",
        "## Generation Strategies",
        "",
        f"| Strategy | Value |",
        f"|----------|-------|",
        f"| City selection | {meta.get('city_selection', '?')} |",
        f"| Order size | {meta.get('order_size_strategy', '?')} |",
        f"| Lambda | {meta.get('lambda_strategy', '?')} |",
        f"| Inventory | {meta.get('inventory_strategy', '?')} |",
        f"| Arrival rate | {meta.get('arrival_rate', '?')} |",
        f"| p_stock | {meta.get('p_stock', '?')} |",
        f"| CSL | {meta.get('csl', '?')} |",
        f"| Max order size | {meta.get('max_order_size', '?')} |",
        "",
        "## Cities Used",
        "",
        f"{', '.join(city_names) if city_names else '*N/A*'}",
        "",
        "## Facilities",
        "",
        f"{', '.join(fc_names) if fc_names else '*N/A*'}",
        "",
        "## Files",
        "",
        "- `arrays.npz` — serialized arrays (lam, S, costs, b, d, region_pop)",
        f"- `meta.json` — full metadata including order_types and provenance",
        f"- `README.md` — this file",
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


# ===========================================================================
# 1. City / facility data loaders  (plug-and-play)
# ===========================================================================

# Common column-name aliases so users can swap in Chinese / European data
# without renaming columns manually.
_NAME_ALIASES = {"name", "city", "City", "城市", "名称", "地名"}
_LAT_ALIASES = {"lat", "latitude", "Lat", "Latitude", "纬度", "y", "Y"}
_LON_ALIASES = {"lon", "lng", "longitude", "Lon", "Lng", "Longitude", "经度", "x", "X"}
_POP_ALIASES = {"population", "pop", "Population", "人口", "pop2020", "pop2023"}


def _find_col(df: pd.DataFrame, aliases: set[str]) -> str:
    """Return the first column name in *df* that matches any alias."""
    for col in df.columns:
        if col in aliases:
            return col
    available = ", ".join(df.columns)
    raise ValueError(f"No column matching {aliases} found. Available: {available}")


def standardize_city_df(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to canonical names [name, lat, lon, population].

    Accepts common aliases (English and Chinese) so that a DataFrame loaded
    from arbitrary CSV / GeoJSON can be used directly.
    """
    name_col = _find_col(df, _NAME_ALIASES)
    lat_col = _find_col(df, _LAT_ALIASES)
    lon_col = _find_col(df, _LON_ALIASES)
    pop_col = _find_col(df, _POP_ALIASES)
    out = df.rename(columns={
        name_col: "name",
        lat_col: "lat",
        lon_col: "lon",
        pop_col: "population",
    })[["name", "lat", "lon", "population"]].copy()
    out["lat"] = pd.to_numeric(out["lat"], errors="coerce")
    out["lon"] = pd.to_numeric(out["lon"], errors="coerce")
    out["population"] = pd.to_numeric(out["population"], errors="coerce")
    bad = out[["lat", "lon", "population"]].isna().any(axis=1)
    if bad.any():
        raise ValueError(f"{bad.sum()} rows have non-numeric lat/lon/population.")
    return out


def standardize_facility_df(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to canonical [name, lat, lon]."""
    name_col = _find_col(df, _NAME_ALIASES)
    lat_col = _find_col(df, _LAT_ALIASES)
    lon_col = _find_col(df, _LON_ALIASES)
    out = df.rename(columns={
        name_col: "name",
        lat_col: "lat",
        lon_col: "lon",
    })[["name", "lat", "lon"]].copy()
    out["lat"] = pd.to_numeric(out["lat"], errors="coerce")
    out["lon"] = pd.to_numeric(out["lon"], errors="coerce")
    bad = out[["lat", "lon"]].isna().any(axis=1)
    if bad.any():
        raise ValueError(f"{bad.sum()} rows have non-numeric lat/lon.")
    return out


def load_cities_from_csv(
    path: Path | str,
    n_regions: int | None = None,
    exclude: list[str] | None = None,
) -> pd.DataFrame:
    """Load city data from CSV and standardize.

    If *exclude* is provided, drop rows whose ``name`` column matches.
    If *n_regions* is provided, keep only the top-*n_regions* by population.
    """
    df = pd.read_csv(path)
    df = standardize_city_df(df)
    if exclude:
        df = df[~df["name"].isin(exclude)].reset_index(drop=True)
    if n_regions is not None:
        df = df.sort_values("population", ascending=False).head(n_regions).reset_index(drop=True)
    return df


def load_facilities_from_csv(path: Path | str) -> pd.DataFrame:
    """Load facility data from CSV and standardize."""
    df = pd.read_csv(path)
    return standardize_facility_df(df)


# ===========================================================================
# 2. Order-type generator
# ===========================================================================

def _draw_order_types(
    rng: np.random.Generator,
    n_items: int,
    n_order_types: int,
    max_size: int,
    size_weights: dict[int, float],
) -> list[tuple[int, ...]]:
    """Legacy fixed-weight order-type sampler (default behaviour)."""
    sizes = np.arange(1, max_size + 1)
    probs = np.array([size_weights.get(s, 0.0) for s in sizes], dtype=float)
    probs /= probs.sum()
    order_types: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    while len(order_types) < n_order_types:
        size = int(rng.choice(sizes, p=probs))
        items = tuple(sorted(rng.choice(n_items, size=size, replace=False).tolist()))
        if items in seen:
            continue
        seen.add(items)
        order_types.append(items)
    return order_types


def _draw_order_types_dirichlet(
    rng: np.random.Generator,
    n_items: int,
    n_order_types: int,
    max_size: int,
) -> list[tuple[int, ...]]:
    """EC.3 order-type sampler: size distribution ~ Uniform-Dirichlet, then
    for each size pick ``n0`` subsets uniformly at random."""
    # Determine n0 = order types per size (default heuristic: ceil(n_order_types / max_size))
    n0 = max(1, n_order_types // max_size)

    # Step 1: draw p(n) from uniform simplex (Dirichlet(1,...,1))
    p_size = rng.dirichlet(np.ones(max_size + 1))  # includes n=0 (empty order)

    # Step 2: for each size n=1..max_size, pick min(n0, C(n_items, n)) subsets
    order_types: list[tuple[int, ...]] = []
    for n in range(1, max_size + 1):
        n_possible = math.comb(n_items, n)
        n_pick = min(n0, n_possible)
        if n_possible <= 100_000:
            # Retain the historical draw order for the small instances used by
            # existing tests and saved datasets.
            all_subsets = list(combinations(range(n_items), n))
            chosen = rng.choice(len(all_subsets), size=n_pick, replace=False)
            for idx in chosen:
                order_types.append(tuple(sorted(all_subsets[idx])))
        else:
            # Materialising C(100, 10) subsets is impossible.  Rejection
            # sampling of uniformly drawn subsets is exact and efficient here
            # because the requested n0 is tiny relative to n_possible.
            chosen_subsets: set[tuple[int, ...]] = set()
            while len(chosen_subsets) < n_pick:
                subset = tuple(sorted(rng.choice(n_items, size=n, replace=False).tolist()))
                chosen_subsets.add(subset)
            order_types.extend(sorted(chosen_subsets))

    # Step 3: if we picked fewer than requested, fill with random extras
    while len(order_types) < n_order_types:
        n = rng.integers(1, max_size + 1)
        items = tuple(sorted(rng.choice(n_items, size=n, replace=False).tolist()))
        if items not in order_types:
            order_types.append(items)

    # Truncate if we picked too many
    if len(order_types) > n_order_types:
        order_types = rng.choice(order_types, size=n_order_types, replace=False).tolist()
        order_types = [tuple(sorted(q)) for q in order_types]

    return order_types


# ===========================================================================
# 3. Lambda (demand rate) generator
# ===========================================================================

def _build_lambda(
    rng: np.random.Generator,
    order_types: list[tuple[int, ...]],
    region_pop: np.ndarray,
    arrival_rate: float,
) -> tuple[np.ndarray, float]:
    """Legacy fixed-mass lambda builder (default behaviour)."""
    Q = len(order_types)
    J = region_pop.size

    sizes = np.array([len(q) for q in order_types])
    n_per_size = pd.Series(sizes).value_counts().to_dict()

    size_mass = LEGACY_SIZE_MASS.copy()
    used_sizes = sorted(set(sizes.tolist()))
    raw_mass = np.array([size_mass.get(s, 0.0) for s in used_sizes], dtype=float)
    raw_mass /= raw_mass.sum()
    per_size_mass = dict(zip(used_sizes, raw_mass))

    pop_share = region_pop / region_pop.sum()  # (J,)

    lam = np.zeros((Q, J), dtype=float)
    for q, items in enumerate(order_types):
        s = len(items)
        size_share = per_size_mass[s] / n_per_size[s]
        lam[q, :] = arrival_rate * size_share * pop_share

    lam0 = 1.0 - lam.sum()
    return lam, max(lam0, 0.0)


def _build_lambda_dirichlet(
    rng: np.random.Generator,
    order_types: list[tuple[int, ...]],
    region_pop: np.ndarray,
    arrival_rate: float,
) -> tuple[np.ndarray, float]:
    """EC.3 lambda builder: uniform Dirichlet within each order-size group."""
    Q = len(order_types)
    J = region_pop.size
    sizes = np.array([len(q) for q in order_types])
    pop_share = region_pop / region_pop.sum()

    # Group by size
    size_groups: dict[int, list[int]] = {}
    for q, s in enumerate(sizes):
        size_groups.setdefault(s, []).append(q)

    # Draw p(n) from uniform simplex (includes n=0 for empty order)
    max_size = int(sizes.max())
    p_size = rng.dirichlet(np.ones(max_size + 1))

    lam = np.zeros((Q, J), dtype=float)
    for s, qs in size_groups.items():
        # Within this size, split p_size[s] uniformly among the q's
        if len(qs) == 0:
            continue
        shares = rng.dirichlet(np.ones(len(qs)))
        for idx, q in enumerate(qs):
            lam[q, :] = arrival_rate * p_size[s] * shares[idx] * pop_share

    # Empty order mass = p_size[0]
    lam0 = 1.0 - lam.sum()
    return lam, max(lam0, 0.0)


# ===========================================================================
# 4. Inventory generator
# ===========================================================================

def _build_inventory_poisson(
    rng: np.random.Generator,
    n_items: int,
    n_facilities: int,
    n_regions: int,
    order_types: list[tuple[int, ...]],
    lam: np.ndarray,
    d: np.ndarray,
    T: int,
    p_stock: float,
    csl: float,
) -> np.ndarray:
    """Legacy Poisson-style safety stock (default behaviour)."""
    n_real = n_facilities - 1

    item_in_q = np.zeros((len(order_types), n_items), dtype=bool)
    for q, items in enumerate(order_types):
        for i in items:
            item_in_q[q, i] = True
    e = T * (lam[:, :, None] * item_in_q[:, None, :]).sum(axis=0).T  # (I, J)

    stocks = rng.random((n_real, n_items)) < p_stock
    no_stock = ~stocks.any(axis=0)
    for i in np.where(no_stock)[0]:
        k_force = int(rng.integers(n_real))
        stocks[k_force, i] = True

    z = float(norm.ppf(csl))

    S = np.zeros((n_facilities, n_items), dtype=float)
    S[0, :] = np.inf
    d_real = d[1:, :]

    for i in range(n_items):
        candidate_facilities = np.where(stocks[:, i])[0]
        if candidate_facilities.size == 0:
            continue
        sub_d = d_real[candidate_facilities, :]
        nearest_in_subset = sub_d.argmin(axis=0)
        assigned_facility = candidate_facilities[nearest_in_subset]

        for k_real in candidate_facilities:
            served_regions = assigned_facility == k_real
            mean = e[i, served_regions].sum()
            safety = z * np.sqrt(max(mean, 0.0))
            S[k_real + 1, i] = np.ceil(mean + safety)

    return S


def _build_inventory_binomial(
    rng: np.random.Generator,
    n_items: int,
    n_facilities: int,
    n_regions: int,
    order_types: list[tuple[int, ...]],
    lam: np.ndarray,
    d: np.ndarray,
    T: int,
    p_stock: float,
    csl: float,
) -> np.ndarray:
    """EC.3 inventory builder: Bernoulli(p_stock) stocking + binomial variance.

    For each stocked pair (k,i):
        J(k,i) = regions whose nearest stocking facility for item i is k
        λ(k,i) = Σ_{j∈J(k,i)} Σ_{q∋i} λ^q_j
        μ(k,i) = T · λ(k,i)
        σ(k,i) = sqrt(T · λ(k,i) · (1 - λ(k,i)))
        S_ki     = ceil(μ + z_CSL · σ)
    """
    n_real = n_facilities - 1
    Q = len(order_types)

    # --- stocking decision ---
    stocks = rng.random((n_real, n_items)) < p_stock
    no_stock = ~stocks.any(axis=0)
    for i in np.where(no_stock)[0]:
        k_force = int(rng.integers(n_real))
        stocks[k_force, i] = True

    z = float(norm.ppf(csl))
    S = np.zeros((n_facilities, n_items), dtype=float)
    S[0, :] = np.inf
    d_real = d[1:, :]

    # Precompute: for each (q, i) whether i ∈ q
    item_in_q = np.zeros((Q, n_items), dtype=bool)
    for q, items in enumerate(order_types):
        for i in items:
            item_in_q[q, i] = True

    for i in range(n_items):
        candidate_facilities = np.where(stocks[:, i])[0]
        if candidate_facilities.size == 0:
            continue

        sub_d = d_real[candidate_facilities, :]
        nearest_in_subset = sub_d.argmin(axis=0)
        assigned_facility = candidate_facilities[nearest_in_subset]

        for k_real in candidate_facilities:
            served_regions = assigned_facility == k_real
            # λ(k,i) = sum over served regions of per-item arrival rate
            lambda_ki = 0.0
            for j in np.where(served_regions)[0]:
                for q in range(Q):
                    if item_in_q[q, i]:
                        lambda_ki += lam[q, j]

            mu = T * lambda_ki
            sigma = np.sqrt(max(T * lambda_ki * (1.0 - lambda_ki), 0.0))
            S[k_real + 1, i] = np.ceil(mu + z * sigma)

    return S


# ===========================================================================
# 5. Cost builder
# ===========================================================================

def _build_costs(d: np.ndarray, n_items: int, fictitious_penalty: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Returns (c, b).

    c[k, i, j] = 0.423 + 0.000541 d_kj  for real facility k
    b[k, j]    = 8.759 for real facility k
    Facility 0 (fictitious):
        c[0, i, j] = fictitious_penalty * (0.423 + 0.000541 * max_k d_kj)
        b[0, j]    = fictitious_penalty * 8.759
    """
    K, J = d.shape
    c = np.zeros((K, n_items, J), dtype=float)
    b = np.full((K, J), FIXED_COST_REAL, dtype=float)

    c_per_kj = VAR_COST_INTERCEPT + VAR_COST_PER_MILE * d
    c[:, :, :] = c_per_kj[:, None, :]

    max_d = d[1:, :].max(axis=0)
    c[0, :, :] = fictitious_penalty * (VAR_COST_INTERCEPT + VAR_COST_PER_MILE * max_d)[None, :]
    b[0, :] = fictitious_penalty * FIXED_COST_REAL

    return c, b


# ===========================================================================
# 6. Main factory  (backward-compatible + modular)
# ===========================================================================

def make_instance(
    n_items: int = 20,
    n_regions: int = 10,
    n_facilities: int = 5,
    n_order_types: int = 26,
    T: int = 100,
    theta: int = 100,
    p_stock: float = 0.5,
    csl: float = 0.9,
    max_order_size: int = 7,
    arrival_rate: float = 0.9,
    size_weights: Optional[dict[int, float]] = None,
    fictitious_penalty: float = 2.0,
    # ---- modular / plug-and-play additions --------------------------------
    cities: Optional[pd.DataFrame] = None,
    cities_csv: Optional[Path | str] = None,
    city_selection: str = "top",
    city_exclude: Optional[list[str]] = None,
    facilities: Optional[pd.DataFrame] = None,
    facilities_csv: Optional[Path | str] = None,
    facility_strategy: str = "kmeans",
    order_size_strategy: str = "fixed",
    lambda_strategy: str = "fixed",
    inventory_strategy: str = "poisson",
    # -----------------------------------------------------------------------
    name: str | None = None,
    *,
    seed: int = 0,
) -> Instance:
    """Construct a randomly-drawn EOF instance.

    Parameters
    ----------
    n_facilities
        Includes the fictitious facility (index 0). So K-1 real facilities.
    theta, T
        scaling factor and base horizon; total simulated periods = theta * T.
    arrival_rate
        Probability that ANY order arrives in a single period;
        the remainder is λ0 (no arrival).

    cities : pd.DataFrame, optional
        Plug-and-play city data. Must contain columns that can be mapped to
        ``name``, ``lat``, ``lon``, ``population`` (aliases auto-detected,
        including Chinese column names like 城市/纬度/经度/人口).
        If provided, *cities_csv* is ignored.
    cities_csv : path, optional
        Path to city CSV. If neither *cities* nor *cities_csv* is given,
        falls back to the bundled ``us_cities_99.csv``.
    city_selection : {"top", "random"}
        How to pick ``n_regions`` cities from the full pool.
        ``top`` = sort by population descending, take first n_regions (default,
        backward-compatible). ``random`` = uniform random sample (EC.3 style).
    city_exclude : list of str, optional
        City names to drop before selection (e.g. ["Honolulu"]).

    facilities : pd.DataFrame, optional
        Plug-and-play facility data. Must contain columns mappable to
        ``name``, ``lat``, ``lon``. If provided, *facilities_csv* is ignored.
    facilities_csv : path, optional
        Path to facility CSV (e.g. Chicago Consulting 2013 network).
    facility_strategy : {"kmeans", "csv"}
        ``kmeans`` = population-weighted k-means on the selected cities.
        ``csv`` = load from *facilities_csv* (must have exactly n_facilities-1 rows).

    order_size_strategy : {"fixed", "dirichlet"}
        ``fixed`` = legacy Xu et al. weights (default).
        ``dirichlet`` = EC.3 uniform-Dirichlet on the simplex.
    lambda_strategy : {"fixed", "dirichlet"}
        ``fixed`` = legacy fixed size_mass (default).
        ``dirichlet`` = EC.3 uniform-Dirichlet within each size group.
    inventory_strategy : {"poisson", "binomial"}
        ``poisson`` = legacy safety stock z·√μ (default).
        ``binomial`` = EC.3 binomial variance μ = θT·λ, σ = √(θT·λ(1-λ)).
    name : str, optional
        Human-readable instance name. Stored in ``meta['name']`` and used
        as the directory name when calling ``inst.save(...)``. If omitted,
        a random adjective-noun timestamp is generated automatically.

    Returns
    -------
    Instance
    """
    rng = np.random.default_rng(seed)
    size_weights = size_weights or DEFAULT_SIZE_WEIGHTS
    city_exclude = city_exclude or []

    # ------------------------------------------------------------------
    # 1. Cities
    # ------------------------------------------------------------------
    if cities is not None:
        cities_df = standardize_city_df(cities)
        cities_raw = cities_df.copy()  # keep a copy for fit_facilities
    elif cities_csv is not None:
        cities_raw = pd.read_csv(cities_csv)
        cities_df = standardize_city_df(cities_raw)
    else:
        here = Path(__file__).resolve().parent
        repo_root = here.parent
        default_csv = repo_root / "data" / "processed" / "us_cities_99.csv"
        cities_raw = pd.read_csv(default_csv)
        cities_df = standardize_city_df(cities_raw)

    # apply exclusions on the standardized frame
    if city_exclude:
        mask = ~cities_df["name"].isin(city_exclude)
        cities_df = cities_df[mask].reset_index(drop=True)
        cities_raw = cities_raw[mask].reset_index(drop=True)

    if n_regions > len(cities_df):
        raise ValueError(
            f"requested {n_regions} regions but only {len(cities_df)} cities available"
        )

    if city_selection == "top":
        # Sort by population descending, take first n_regions
        idx = cities_df.sort_values("population", ascending=False).head(n_regions).index
        cities_df = cities_df.loc[idx].reset_index(drop=True)
        cities_raw = cities_raw.loc[idx].reset_index(drop=True)
    elif city_selection == "random":
        idx = cities_df.sample(n=n_regions, random_state=seed).index
        cities_df = cities_df.loc[idx].reset_index(drop=True)
        cities_raw = cities_raw.loc[idx].reset_index(drop=True)
    else:
        raise ValueError(f"city_selection must be 'top' or 'random', got {city_selection!r}")

    region_pop = cities_df["population"].to_numpy(dtype=float)

    # ------------------------------------------------------------------
    # 2. Facilities
    # ------------------------------------------------------------------
    city_coords = cities_df[["lat", "lon"]].to_numpy()

    if facilities is not None:
        fac_df = standardize_facility_df(facilities)
        if len(fac_df) != n_facilities - 1:
            raise ValueError(
                f"provided facilities has {len(fac_df)} rows, expected {n_facilities - 1} real facilities"
            )
    elif facilities_csv is not None:
        fac_df = load_facilities_from_csv(facilities_csv)
        if len(fac_df) != n_facilities - 1:
            raise ValueError(
                f"facilities_csv has {len(fac_df)} rows, expected {n_facilities - 1}"
            )
    elif facility_strategy == "kmeans":
        from static.src.utils.facility_kmeans import fit_facilities
        # fit_facilities expects capitalized column names
        fit_input = cities_raw.rename(columns={
            "name": "City",
            "population": "Population",
        }).copy()
        if "State" not in fit_input.columns:
            fit_input["State"] = ""
        fac_df_raw = fit_facilities(
            fit_input,
            k=n_facilities - 1,
            population_weighted=True,
            random_state=seed,
        )
        # fit_facilities returns: facility_id, lat, lon, served_cities,
        # served_population, nearest_city, nearest_state
        fac_df = pd.DataFrame({
            "name": fac_df_raw["nearest_city"],
            "lat": fac_df_raw["lat"],
            "lon": fac_df_raw["lon"],
        })
    else:
        raise ValueError(
            f"facility_strategy={facility_strategy!r} but no facilities/facilities_csv provided"
        )

    fac_coords = fac_df[["lat", "lon"]].to_numpy()
    d_real = distance_matrix(fac_coords, city_coords)
    d = np.vstack([np.full((1, n_regions), d_real.max() * 2.0), d_real])

    # ------------------------------------------------------------------
    # 3. Order types
    # ------------------------------------------------------------------
    if order_size_strategy == "fixed":
        order_types = _draw_order_types(rng, n_items, n_order_types, max_order_size, size_weights)
    elif order_size_strategy == "dirichlet":
        order_types = _draw_order_types_dirichlet(rng, n_items, n_order_types, max_order_size)
    else:
        raise ValueError(f"order_size_strategy must be 'fixed' or 'dirichlet', got {order_size_strategy!r}")

    # ------------------------------------------------------------------
    # 4. Lambda
    # ------------------------------------------------------------------
    if lambda_strategy == "fixed":
        lam, lam0 = _build_lambda(rng, order_types, region_pop, arrival_rate)
    elif lambda_strategy == "dirichlet":
        lam, lam0 = _build_lambda_dirichlet(rng, order_types, region_pop, arrival_rate)
    else:
        raise ValueError(f"lambda_strategy must be 'fixed' or 'dirichlet', got {lambda_strategy!r}")

    # ------------------------------------------------------------------
    # 5. Inventory
    # ------------------------------------------------------------------
    horizon = T * theta
    if inventory_strategy == "poisson":
        S = _build_inventory_poisson(
            rng, n_items, n_facilities, n_regions, order_types, lam, d, horizon, p_stock, csl,
        )
    elif inventory_strategy == "binomial":
        S = _build_inventory_binomial(
            rng, n_items, n_facilities, n_regions, order_types, lam, d, horizon, p_stock, csl,
        )
    else:
        raise ValueError(f"inventory_strategy must be 'poisson' or 'binomial', got {inventory_strategy!r}")

    # ------------------------------------------------------------------
    # 6. Costs
    # ------------------------------------------------------------------
    c, b = _build_costs(d, n_items, fictitious_penalty)

    inst_name = name or _generate_instance_name()
    return Instance(
        n_items=n_items,
        n_regions=n_regions,
        n_facilities=n_facilities,
        n_order_types=n_order_types,
        T=horizon,
        order_types=order_types,
        lam=lam,
        lam0=lam0,
        S=S,
        c=c,
        b=b,
        d=d,
        region_pop=region_pop,
        meta=dict(
            name=inst_name,
            timestamp=datetime.now().isoformat(),
            seed=seed,
            theta=theta,
            base_T=T,
            p_stock=p_stock,
            csl=csl,
            arrival_rate=arrival_rate,
            max_order_size=max_order_size,
            fictitious_penalty=fictitious_penalty,
            city_selection=city_selection,
            order_size_strategy=order_size_strategy,
            lambda_strategy=lambda_strategy,
            inventory_strategy=inventory_strategy,
            cities=cities_df.to_dict("records"),
            facilities=fac_df.to_dict("records"),
        ),
    )


INSTANCES_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "instances"


if __name__ == "__main__":
    print("=== 1. fixed-kmeans (default backward-compatible) ===")
    inst = make_instance(name="fixed-kmeans", seed=0)
    print(f"|I|={inst.n_items} |J|={inst.n_regions} |K|={inst.n_facilities} |Q|={inst.n_order_types}")
    print(f"horizon T_total = {inst.T}, λ0 = {inst.lam0:.4f}, arrival prob = {1-inst.lam0:.4f}")
    sizes = [len(q) for q in inst.order_types]
    print(f"Order size histogram: {pd.Series(sizes).value_counts().sort_index().to_dict()}")
    print(f"S real (rows 1+) shape: {inst.S[1:].shape}, sum per item (over real facilities):")
    print(pd.Series(inst.S[1:].sum(axis=0)).describe())
    print(f"d real range: [{inst.d[1:].min():.0f}, {inst.d[1:].max():.0f}] mi")
    print(f"c real range: [{inst.c[1:].min():.4f}, {inst.c[1:].max():.4f}] $/item")
    print(f"c fictitious row 0: min={inst.c[0].min():.4f} max={inst.c[0].max():.4f}")
    print(f"b fictitious row 0: {inst.b[0,0]:.3f}; b real: {inst.b[1,0]:.3f}")
    path1 = inst.save(INSTANCES_DIR, name=inst.meta["name"])
    print(f"Saved to: {path1}")
    print()

    print("=== 2. jasin-kmeans (EC.3 dirichlet + binomial + random cities) ===")
    inst2 = make_instance(
        name="jasin-kmeans",
        seed=1,
        city_selection="random",
        order_size_strategy="dirichlet",
        lambda_strategy="dirichlet",
        inventory_strategy="binomial",
        csl=0.5,
    )
    print(f"|I|={inst2.n_items} |J|={inst2.n_regions} |K|={inst2.n_facilities} |Q|={inst2.n_order_types}")
    print(f"horizon T_total = {inst2.T}, λ0 = {inst2.lam0:.4f}")
    sizes2 = [len(q) for q in inst2.order_types]
    print(f"Order size histogram: {pd.Series(sizes2).value_counts().sort_index().to_dict()}")
    print(f"S real sum per item: mean={inst2.S[1:].sum(axis=0).mean():.1f}")
    path2 = inst2.save(INSTANCES_DIR, name=inst2.meta["name"])
    print(f"Saved to: {path2}")
    print()

    print("=== 3. china-kmeans (plug-and-play Chinese cities) ===")
    chinese_cities = pd.DataFrame({
        "城市": ["Beijing", "Shanghai", "Guangzhou", "Shenzhen", "Chengdu",
                "Wuhan", "Xi'an", "Hangzhou", "Nanjing", "Chongqing"],
        "纬度": [39.9, 31.2, 23.1, 22.5, 30.7, 30.6, 34.3, 30.3, 32.1, 29.6],
        "经度": [116.4, 121.5, 113.3, 114.1, 104.1, 114.3, 108.9, 120.2, 118.8, 106.5],
        "人口": [21_500_000, 24_300_000, 15_000_000, 13_000_000, 16_600_000,
                11_200_000, 13_000_000, 12_000_000, 9_300_000, 32_000_000],
    })
    inst3 = make_instance(
        name="china-kmeans",
        n_regions=10,
        cities=chinese_cities,
        city_selection="top",
        seed=42,
    )
    print(f"Cities used: {[r['name'] for r in inst3.meta['cities']]}")
    print(f"FC coords (k-means on Chinese cities): {inst3.meta['facilities']}")
    print(f"d real range: [{inst3.d[1:].min():.0f}, {inst3.d[1:].max():.0f}] mi")
    path3 = inst3.save(INSTANCES_DIR, name=inst3.meta["name"])
    print(f"Saved to: {path3}")
