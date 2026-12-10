"""Checks for the Zhao--Wang--Xin myopic adaptation."""

from itertools import product

import numpy as np

from static.src.base_algorithm.jasin_sinha import simulate
from static.src.base_algorithm.zhao_wang_xin import (
    make_zhao_myopic_pair_policy,
    make_zhao_myopic_policy,
)
from static.src.scenarios.jasin_sinha import make_instance


def _brute_force_cost(inst, q, j, S) -> float:
    """Exact per-order minimum by enumerating every item->facility map."""
    K = inst.n_facilities
    best = float("inf")
    for assignment in product(range(K), repeat=len(inst.order_types[q])):
        used = set()
        var = 0.0
        feasible = True
        for i, k in zip(inst.order_types[q], assignment):
            if k != 0 and S[k, i] <= 0:
                feasible = False
                break
            var += inst.c[k, i, j]
            used.add(k)
        if feasible:
            best = min(best, var + sum(inst.b[k, j] for k in used))
    return best


def _policy_cost(inst, out, j) -> float:
    used = set(out.values())
    return (
        sum(inst.c[k, i, j] for i, k in out.items())
        + sum(inst.b[k, j] for k in used)
    )


def test_zhao_myopic_matches_brute_force() -> None:
    inst = make_instance(
        n_items=5, n_regions=2, n_facilities=3, n_order_types=5,
        max_order_size=2, T=20, theta=1, seed=17,
    )
    policy = make_zhao_myopic_policy(inst)
    rng = np.random.default_rng(3)
    S = inst.S.copy()
    for _ in range(200):
        q = int(rng.integers(inst.n_order_types))
        j = int(rng.integers(inst.n_regions))
        # Random feasible inventory states, including stockouts.
        S[1:, :] = rng.integers(0, 3, size=S[1:, :].shape)
        out = policy(q, j, S.copy(), rng)
        assert _policy_cost(inst, out, j) == _brute_force_cost(inst, q, j, S)


def test_zhao_myopic_runs_in_simulator() -> None:
    inst = make_instance(
        n_items=5, n_regions=2, n_facilities=3, n_order_types=5,
        max_order_size=2, T=50, theta=1, seed=11,
    )
    result = simulate(inst, make_zhao_myopic_policy(inst), seed=101)
    assert result.total_cost > 0
    assert result.n_arrivals > 0
    assert (result.final_inventory[1:, :] >= 0).all()


def test_zhao_myopic_pair_is_restricted_exact() -> None:
    """The pair variant uses <=1 real FC per order and never beats exact."""
    inst = make_instance(
        n_items=5, n_regions=5, n_facilities=4, n_order_types=5,
        max_order_size=3, T=20, theta=1, seed=23,
    )
    exact = make_zhao_myopic_policy(inst)
    pair = make_zhao_myopic_pair_policy(inst)
    rng = np.random.default_rng(5)
    S = inst.S.copy()
    for _ in range(200):
        q = int(rng.integers(inst.n_order_types))
        j = int(rng.integers(inst.n_regions))
        S[1:, :] = rng.integers(0, 3, size=S[1:, :].shape)
        out = pair(q, j, S.copy(), rng)
        # At most one distinct real facility per order.
        assert len({k for k in out.values() if k != 0}) <= 1
        exact_cost = _policy_cost(inst, exact(q, j, S.copy(), rng), j)
        assert _policy_cost(inst, out, j) >= exact_cost - 1e-9
