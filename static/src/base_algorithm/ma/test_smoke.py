"""Checks for Ma's DILATE implementation."""

import numpy as np

from static.src.base_algorithm.jasin_sinha import simulate, solve_dlp
from static.src.base_algorithm.ma import (
    dilate_round,
    force_open_round,
    independent_round,
    js_round,
    make_ma_policy,
)
from static.src.scenarios.jasin_sinha import make_instance


def test_repository_roundings_have_the_requested_marginals() -> None:
    x = np.array([[0.6, 0.2], [0.3, 0.5], [0.1, 0.3]])
    for offset, rounding in enumerate(
        (independent_round, js_round, dilate_round, force_open_round)
    ):
        rng = np.random.default_rng(7 + offset)
        counts = np.zeros_like(x)
        for _ in range(30_000):
            chosen = rounding(x, rng)
            counts[chosen, np.arange(x.shape[1])] += 1
        assert np.allclose(counts / counts.sum(axis=0), x, atol=0.018), rounding.__name__


def test_ma_policy_runs() -> None:
    inst = make_instance(
        n_items=5, n_regions=2, n_facilities=3, n_order_types=5,
        max_order_size=2, T=20, theta=1, seed=17,
    )
    result = simulate(inst, make_ma_policy(solve_dlp(inst)), seed=101)
    assert result.total_cost > 0
    assert result.n_arrivals > 0
