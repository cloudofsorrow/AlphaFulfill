"""Geographic utilities shared by both reproductions."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

EARTH_RADIUS_MI = 3958.7613  # miles, matches UPS rate cards


def haversine(lat1: float, lon1: float, lat2: float, lon2: float, radius: float = EARTH_RADIUS_MI) -> float:
    """Great-circle distance between two lat/lon points, in miles by default."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def distance_matrix(coords_a: np.ndarray, coords_b: np.ndarray, radius: float = EARTH_RADIUS_MI) -> np.ndarray:
    """Vectorized pairwise haversine distance.

    coords_a : (n, 2) array of [lat, lon]
    coords_b : (m, 2) array of [lat, lon]
    returns (n, m) distance matrix in the unit of ``radius`` (miles by default).
    """
    lat1 = np.radians(coords_a[:, 0])[:, None]
    lon1 = np.radians(coords_a[:, 1])[:, None]
    lat2 = np.radians(coords_b[:, 0])[None, :]
    lon2 = np.radians(coords_b[:, 1])[None, :]
    dphi = lat2 - lat1
    dlam = lon2 - lon1
    a = np.sin(dphi / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlam / 2.0) ** 2
    return 2 * radius * np.arcsin(np.sqrt(a))


def load_cities(csv_path: Path | str) -> pd.DataFrame:
    """Load the plotly top-1k US cities CSV.

    Returns a DataFrame with columns: City, State, Population, lat, lon.
    """
    df = pd.read_csv(csv_path)
    expected = {"City", "State", "Population", "lat", "lon"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {missing}")
    return df


def select_top_cities(
    df: pd.DataFrame,
    n: int = 100,
    exclude_cities: Iterable[str] = ("Honolulu",),
    exclude_states: Iterable[str] = ("Alaska", "Hawaii"),
) -> pd.DataFrame:
    """Pick the top-n cities by population from the continental US.

    Follows Jasin & Sinha §5.1: largest cities of the continental United States
    (excluding Alaska and Hawaii). Honolulu is explicitly named in the paper.
    """
    pool = df.copy()
    if exclude_states:
        pool = pool[~pool["State"].isin(list(exclude_states))]
    if exclude_cities:
        pool = pool[~pool["City"].isin(list(exclude_cities))]
    return pool.sort_values("Population", ascending=False).head(n).reset_index(drop=True)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    raw = here.parent / "data" / "raw" / "us_cities_top1k.csv"
    out = here.parent / "data" / "processed" / "us_cities_99.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    cities = load_cities(raw)
    # Paper: 100 largest cities of the continental US, less Honolulu = 99 demand regions.
    # We exclude Alaska/Hawaii at the state level, which also drops Honolulu and Anchorage.
    top = select_top_cities(cities, n=99, exclude_cities=(), exclude_states=("Alaska", "Hawaii"))
    top.to_csv(out, index=False)
    print(f"Wrote {len(top)} cities to {out}")
    print(top.head())

    coords = top[["lat", "lon"]].to_numpy()
    D = distance_matrix(coords, coords)
    np.save(out.parent / "city_distance_matrix.npy", D)
    print(f"Distance matrix shape: {D.shape}, max={D.max():.1f}mi, mean={D.mean():.1f}mi")
