"""Small deterministic checks for the reproduced Amil policy."""

from __future__ import annotations

import numpy as np

from static.src.base_algorithm.amil_makhdoumi_wei import (
    enumerate_methods,
    make_amil_policy,
    opening_probabilities,
    solve_method_lp,
    verify_method_solution,
)
from static.src.base_algorithm.jasin_sinha import simulate
from static.src.scenarios.jasin_sinha import make_instance


def test_magician_schedule_is_a_probability_table() -> None:
    mu = 0.12
    gamma = 1 - 1 / np.sqrt(7)
    table = opening_probabilities(25, 4, mu, gamma)
    assert table.shape == (25, 5)
    assert np.all((0 <= table) & (table <= 1))
    # The threshold construction makes the ex-ante opening probability gamma.
    dist = np.zeros(5)
    dist[0] = 1.0
    for row in table:
        assert np.isclose(dist @ row, gamma)
        broken = dist * row * mu
        next_dist = dist - broken
        next_dist[1:] += broken[:-1]
        next_dist[-1] += broken[-1]
        dist = next_dist


def test_end_to_end_small_instance() -> None:
    inst = make_instance(
        n_items=5,
        n_regions=2,
        n_facilities=3,
        n_order_types=5,
        max_order_size=2,
        T=20,
        theta=1,
        seed=17,
    )
    # Each item has omit + every stocking-facility choices.
    q = 0
    expected = np.prod([
        1 + sum(inst.S[k, i] > 0 for k in range(1, inst.n_facilities))
        for i in inst.order_types[q]
    ])
    assert len(enumerate_methods(inst, q)) == expected

    method_sol = solve_method_lp(inst)
    verify_method_solution(method_sol)
    amil = make_amil_policy(method_sol)
    amil_result = simulate(inst, amil, seed=101, pass_period=True)

    assert amil_result.total_cost > 0
    assert amil_result.n_arrivals > 0
    assert amil_result.n_units > 0
