"""Backend selection must not silently change the LP being solved."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from solver_backend import solver_name
from static.src.base_algorithm.amil_makhdoumi_wei.method_lp import solve_method_lp, verify_method_solution
from static.src.base_algorithm.jasin_sinha.dlp import solve_dlp, verify_solution
from static.src.scenarios.jasin_sinha import make_instance


def _small_instance():
    return make_instance(
        n_items=5, n_regions=2, n_facilities=3, n_order_types=5,
        max_order_size=2, T=20, theta=1, seed=17,
    )


def test_default_is_copt_and_explicit_solver_overrides_environment(monkeypatch):
    monkeypatch.delenv("FULFILLMENT_LP_SOLVER", raising=False)
    assert solver_name() == "copt"
    monkeypatch.setenv("FULFILLMENT_LP_SOLVER", "gurobi")
    assert solver_name() == "gurobi"
    assert solver_name("copt") == "copt"
    with pytest.raises(ValueError, match="Unknown LP solver"):
        solver_name("not-a-solver")


def test_copt_default_solves_both_static_lps(monkeypatch):
    monkeypatch.delenv("FULFILLMENT_LP_SOLVER", raising=False)
    inst = _small_instance()
    dlp = solve_dlp(inst)
    method = solve_method_lp(inst)
    verify_solution(dlp)
    verify_method_solution(method)
    assert dlp.optimal_cost > 0
    assert method.optimal_cost > 0


@pytest.mark.skipif(importlib.util.find_spec("gurobipy") is None, reason="optional Gurobi not installed")
def test_gurobi_option_matches_copt_objectives(monkeypatch):
    monkeypatch.delenv("FULFILLMENT_LP_SOLVER", raising=False)
    inst = _small_instance()
    assert np.isclose(solve_dlp(inst).optimal_cost, solve_dlp(inst, solver="gurobi").optimal_cost)
    assert np.isclose(
        solve_method_lp(inst).optimal_cost,
        solve_method_lp(inst, solver="gurobi").optimal_cost,
    )
