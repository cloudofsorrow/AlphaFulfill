"""Ma (2023) item-facility DLP + DILATE fulfillment policy."""

from __future__ import annotations

import numpy as np

from static.src.base_algorithm.jasin_sinha.dlp import DLPSolution
from static.src.base_algorithm.ma.rounding import (
    dilate_round,
    force_open_round,
    independent_round,
    js_round,
)


ROUNDING_SCHEMES = {
    "indep": independent_round,
    "js": js_round,
    "dilate": dilate_round,
    "forceopen": force_open_round,
}


def make_rounding_policy(sol: DLPSolution, scheme: str):
    """Build a policy for one of the four LP rounding schemes in the repository."""
    key = scheme.lower().replace("_", "")
    if key not in ROUNDING_SCHEMES:
        raise ValueError(f"unknown Ma-repository scheme {scheme!r}")
    rounding = ROUNDING_SCHEMES[key]
    inst = sol.instance

    def dispatch(q, j, S, rng, t=None):
        items = inst.order_types[q]
        x = sol.pi[q, :, list(items), j].T
        facilities = rounding(x, rng)
        return {
            i: (int(facilities[pos]) if int(facilities[pos]) == 0
                or S[int(facilities[pos]), i] > 0 else 0)
            for pos, i in enumerate(items)
        }

    return dispatch


def make_repository_myopic_policy(inst):
    """Repository Myopic: fixed nearest stocking FC, then dummy on depletion."""
    initial = inst.S.copy()
    preferred = np.zeros((inst.n_items, inst.n_regions), dtype=int)
    for i in range(inst.n_items):
        stocked = [k for k in range(1, inst.n_facilities) if initial[k, i] > 0]
        for j in range(inst.n_regions):
            if stocked:
                preferred[i, j] = min(stocked, key=lambda k: inst.c[k, i, j])

    def dispatch(q, j, S, rng, t=None):
        out = {}
        for i in inst.order_types[q]:
            k = int(preferred[i, j])
            out[i] = k if k != 0 and S[k, i] > 0 else 0
        return out

    return dispatch


def make_ma_policy(sol: DLPSolution):
    """Build Ma's online policy using the common item-facility DLP solution."""
    return make_rounding_policy(sol, "dilate")
