"""Generate facility (warehouse) locations via population-weighted k-means on cities.

Used by both P1 (Jasin & Sinha, §5.1 baseline of 5 facilities) and P2 (Acimovic &
Graves, §7.1 selects FCs by solving a facility-location LP).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from static.src.utils.geo import distance_matrix


def fit_facilities(
    cities: pd.DataFrame,
    k: int,
    *,
    population_weighted: bool = True,
    random_state: int = 42,
) -> pd.DataFrame:
    """Cluster cities into k facility centers.

    The cluster centroid (lat, lon) is the facility location. When
    ``population_weighted`` is True, cities are weighted by population, so
    facilities gravitate toward demand-heavy regions (Chicago Consulting 2013
    similarly optimizes against demand).

    Returns DataFrame with columns: facility_id, lat, lon, served_cities,
    served_population, nearest_city, nearest_state.
    """
    coords = cities[["lat", "lon"]].to_numpy()
    weights = cities["Population"].to_numpy().astype(float) if population_weighted else None
    km = KMeans(n_clusters=k, n_init=20, random_state=random_state)
    km.fit(coords, sample_weight=weights)
    centers = km.cluster_centers_  # (k, 2)
    labels = km.labels_

    # For each facility, find the nearest existing city to give it a name.
    D = distance_matrix(centers, coords)
    nearest_idx = D.argmin(axis=1)

    rows = []
    for f in range(k):
        served_mask = labels == f
        rows.append(
            dict(
                facility_id=f,
                lat=float(centers[f, 0]),
                lon=float(centers[f, 1]),
                served_cities=int(served_mask.sum()),
                served_population=int(cities.loc[served_mask, "Population"].sum()),
                nearest_city=cities.iloc[nearest_idx[f]]["City"],
                nearest_state=cities.iloc[nearest_idx[f]]["State"],
            )
        )
    return pd.DataFrame(rows)


def build_facility_distance_matrix(facilities: pd.DataFrame, cities: pd.DataFrame) -> np.ndarray:
    """Returns d_kj: distance from facility k to city j, miles."""
    f_coords = facilities[["lat", "lon"]].to_numpy()
    c_coords = cities[["lat", "lon"]].to_numpy()
    return distance_matrix(f_coords, c_coords)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    cities_path = here.parent / "data" / "processed" / "us_cities_99.csv"
    cities = pd.read_csv(cities_path)
    out_dir = here.parent / "data" / "processed"

    for k in [3, 5, 8, 10]:
        fac = fit_facilities(cities, k=k, population_weighted=True)
        fac.to_csv(out_dir / f"facilities_k{k}.csv", index=False)
        D_kj = build_facility_distance_matrix(fac, cities)
        np.save(out_dir / f"facility_city_distance_k{k}.npy", D_kj)
        print(f"--- k={k} facilities ---")
        print(fac[["facility_id", "lat", "lon", "served_cities", "served_population", "nearest_city", "nearest_state"]])
        print(f"d_kj shape={D_kj.shape}, min={D_kj.min():.1f}, mean={D_kj.mean():.1f}, max={D_kj.max():.1f} mi")
        print()
