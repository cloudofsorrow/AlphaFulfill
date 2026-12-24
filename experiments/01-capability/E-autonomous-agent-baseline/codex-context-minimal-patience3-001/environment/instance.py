from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass, field
import json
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

    def total_arrival_prob(self) -> float:
        return self.lam.sum() + self.lam0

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

    @classmethod
    def load(cls, instance_dir: Path | str) -> "Instance":
        """Load a previously saved instance."""
        dpath = Path(instance_dir)
        with open(dpath / "meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)

        ar = np.load(dpath / "arrays.npz")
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
            c=ar["c"],
            b=ar["b"],
            d=ar["d"],
            region_pop=ar["region_pop"],
            meta=meta,
        )

