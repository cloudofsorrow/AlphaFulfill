"""Reader for the archived AlphaFulfill instances."""
import json
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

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
