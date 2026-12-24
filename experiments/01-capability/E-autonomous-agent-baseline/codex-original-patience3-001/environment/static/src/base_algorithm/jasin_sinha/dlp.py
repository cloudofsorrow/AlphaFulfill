"""Deterministic LP (DLP) for Jasin & Sinha (2015) — §3, equations (8)-(11).

DLP replaces the random per-period demands with their expectations and produces:

    min   Σ_{q,k,j} [ Σ_{i ∈ q} c_{k,i,j} U_{q,k,i,j} + b_{k,j} Y_{q,k,j} ]
    s.t.  Σ_k U_{q,k,i,j} = T λ_{q,j}            ∀ q, i ∈ q, j
          Σ_{q ∋ i} Σ_j U_{q,k,i,j} ≤ S_{k,i}    ∀ k, i  (k=0 fictitious has S=∞ → skipped)
          Y_{q,k,j} ≥ U_{q,k,i,j}                ∀ q, k, j, i ∈ q
          U, Y ≥ 0

Interpretation:
    U_{q,k,i,j} : expected total units of item i in type-q orders to region j shipped from k
    Y_{q,k,j}   : expected total boxes (orders) of type q to region j shipped from k

Normalized quantities used downstream by the IPFC / DPFC heuristics:
    π_{q,k,i,j} = U_{q,k,i,j} / (T λ_{q,j})   probability item i served from k given a (q,j) order
    ρ_{q,k,j}   = Y_{q,k,j}  / (T λ_{q,j})   expected boxes per type-q order from j sent via k
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from solver_backend import LPModel

from static.src.scenarios.jasin_sinha import Instance


@dataclass
class DLPSolution:
    """Container for the DLP optimum + normalized policy targets."""

    instance: Instance
    optimal_cost: float        # J*(θ) in paper notation
    U: np.ndarray              # (Q, K, I, J) raw unit flows
    Y: np.ndarray              # (Q, K, J)    raw box flows
    pi: np.ndarray             # (Q, K, I, J) item-level probabilities (=U / demand)
    rho: np.ndarray            # (Q, K, J)    expected boxes per order (=Y / demand)
    solve_time: float
    status: str


def solve_dlp(
    instance: Instance,
    *,
    output_flag: int = 0,
    threads: int = 0,
    method: int = -1,
    epsilon: float = 1e-12,
    solver: str | None = None,
) -> DLPSolution:
    """Solve the DLP for the given instance.

    Parameters
    ----------
    solver
        ``copt`` by default; ``gurobi`` selects the legacy implementation.
        FULFILLMENT_LP_SOLVER can set the run-wide default.
    threads, method
        Solver parameters. COPT accepts -1 (auto), 1 (dual), 2 (barrier).
    """
    Q = instance.n_order_types
    K = instance.n_facilities
    I = instance.n_items
    J = instance.n_regions
    T = instance.T
    lam = instance.lam              # (Q, J)
    S = instance.S                  # (K, I), row 0 = +inf
    c = instance.c                  # (K, I, J)
    b = instance.b                  # (K, J)
    order_types = instance.order_types

    demand = T * lam                # (Q, J) expected total orders

    t0 = time.perf_counter()
    m = LPModel("DLP", solver=solver, output_flag=output_flag, threads=threads, method=method)
    # Variable index sets
    U_idx = [
        (q, k, i, j)
        for q, items in enumerate(order_types)
        for k in range(K)
        for i in items
        for j in range(J)
    ]
    Y_idx = [(q, k, j) for q in range(Q) for k in range(K) for j in range(J)]

    U = m.add_vars(U_idx, name="U")
    Y = m.add_vars(Y_idx, name="Y")

    # Objective
    m.set_objective(
        m.quicksum(c[k, i, j] * U[q, k, i, j] for (q, k, i, j) in U_idx)
        + m.quicksum(b[k, j] * Y[q, k, j] for (q, k, j) in Y_idx)
    )

    # Demand satisfaction: every unit must be served by some facility
    for q, items in enumerate(order_types):
        for i in items:
            for j in range(J):
                m.add_constr(
                    m.quicksum(U[q, k, i, j] for k in range(K)) == demand[q, j],
                    name=f"dem[{q},{i},{j}]",
                )

    # Inventory capacity (skip fictitious facility k=0 which has S=∞)
    for k in range(K):
        for i in range(I):
            cap = S[k, i]
            if not np.isfinite(cap):
                continue
            relevant = [
                (q, j)
                for q, items in enumerate(order_types)
                if i in items
                for j in range(J)
            ]
            if not relevant:
                continue
            m.add_constr(
                m.quicksum(U[q, k, i, j] for (q, j) in relevant) <= cap,
                name=f"cap[{k},{i}]",
            )

    # Box-coupling: Y[q,k,j] dominates U[q,k,i,j] for every i ∈ q.
    # Implementation note: with b_kj > 0 the LP will tighten Y to max_i U.
    for q, items in enumerate(order_types):
        for k in range(K):
            for j in range(J):
                for i in items:
                    m.add_constr(
                        Y[q, k, j] >= U[q, k, i, j],
                        name=f"box[{q},{k},{i},{j}]",
                    )

    m.solve()
    solve_time = time.perf_counter() - t0

    # Pull solution values
    U_arr = np.zeros((Q, K, I, J), dtype=float)
    Y_arr = np.zeros((Q, K, J), dtype=float)
    for (q, k, i, j), var in U.items():
        U_arr[q, k, i, j] = m.value(var)
    for (q, k, j), var in Y.items():
        Y_arr[q, k, j] = m.value(var)

    # Normalized policy targets π and ρ
    denom_qj = np.maximum(demand, epsilon)
    pi = U_arr / denom_qj[:, None, None, :]      # (Q,K,I,J)
    rho = Y_arr / denom_qj[:, None, :]            # (Q,K,J)
    # Zero out where demand is zero
    zero_mask_qj = demand <= epsilon
    if zero_mask_qj.any():
        pi[zero_mask_qj[:, None, None, :].repeat(K, axis=1).repeat(I, axis=2)] = 0.0
        rho[zero_mask_qj[:, None, :].repeat(K, axis=1)] = 0.0
    # Clip tiny LP fuzz, then explicitly restore the probability-simplex
    # invariant used by IPFC, DPFC, and Ma's rounding policies.  This is a
    # numerical correction only: U remains the raw DLP solution used for the
    # objective/capacity accounting above.
    pi = np.clip(pi, 0.0, 1.0)
    for q, items in enumerate(order_types):
        for j in range(J):
            if demand[q, j] <= epsilon:
                continue
            for i in items:
                mass = float(pi[q, :, i, j].sum())
                if mass <= epsilon:
                    raise RuntimeError(
                        "DLP returned no policy mass for positive demand "
                        f"at q={q}, i={i}, j={j} (demand={demand[q, j]:.3e})"
                    )
                pi[q, :, i, j] /= mass
    rho = np.clip(rho, 0.0, None)

    return DLPSolution(
        instance=instance,
        optimal_cost=m.objective_value,
        U=U_arr,
        Y=Y_arr,
        pi=pi,
        rho=rho,
        solve_time=solve_time,
        status="optimal",
    )


def verify_solution(sol: DLPSolution, tol: float = 1e-4) -> None:
    """Sanity checks on a solved DLP — raises AssertionError on violation."""
    inst = sol.instance
    K = inst.n_facilities
    demand = inst.T * inst.lam

    # π_{q,·,i,j} sums to 1 for each (q, i ∈ q, j) with positive demand
    for q, items in enumerate(inst.order_types):
        for j in range(inst.n_regions):
            if demand[q, j] <= tol:
                continue
            for i in items:
                s = sol.pi[q, :, i, j].sum()
                assert abs(s - 1.0) < tol, (
                    f"π not normalized for q={q},i={i},j={j}: sum={s}"
                )

    # Capacity respected (real facilities)
    for k in range(1, K):
        for i in range(inst.n_items):
            usage = sol.U[:, k, i, :].sum()
            assert usage <= inst.S[k, i] + tol, (
                f"capacity violated at k={k},i={i}: used {usage} > {inst.S[k,i]}"
            )

    # Box coupling: Y ≥ U for each i ∈ q
    for q, items in enumerate(inst.order_types):
        for k in range(K):
            for j in range(inst.n_regions):
                for i in items:
                    assert sol.Y[q, k, j] + tol >= sol.U[q, k, i, j], (
                        f"Y < U at q={q},k={k},i={i},j={j}: "
                        f"Y={sol.Y[q,k,j]}, U={sol.U[q,k,i,j]}"
                    )


if __name__ == "__main__":
    from static.src.scenarios.jasin_sinha import make_instance

    inst = make_instance(seed=0)
    print(f"Instance: |I|={inst.n_items} |J|={inst.n_regions} "
          f"|K|={inst.n_facilities} |Q|={inst.n_order_types}, T={inst.T}")
    sol = solve_dlp(inst, output_flag=1)
    verify_solution(sol)

    fict_units = sol.U[:, 0, :, :].sum()
    real_units = sol.U[:, 1:, :, :].sum()
    total_units = fict_units + real_units

    print(f"\n=== DLP solved in {sol.solve_time:.2f}s ===")
    print(f"J*(θ) = {sol.optimal_cost:,.2f}")
    print(f"π ∈ [{sol.pi.min():.4f}, {sol.pi.max():.4f}]")
    print(f"ρ ∈ [{sol.rho.min():.4f}, {sol.rho.max():.4f}]")
    print(f"Units served:")
    print(f"  real facilities (k=1..{inst.n_facilities-1}): {real_units:,.0f}")
    print(f"  fictitious (k=0):                            {fict_units:,.0f}")
    print(f"  fictitious share: {fict_units/total_units:.2%}")
    print("✓ verification passed")
