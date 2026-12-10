"""End-to-end smoke test for the jasin_sinha_2015 package.

Runs the full pipeline on a fixed seed and verifies:
  1. instance generation produces sane shapes/ranges
  2. DLP solves to optimality with valid π / ρ
  3. each fulfillment policy (IPFC, DPFC, Myopic, Fictitious) dispatches
     legal item→facility maps
  4. simulation produces non-trivial outputs (cost > 0, arrivals > 0)
  5. recorded ratios match historical values within tolerance

Run with::

    python -m src.base_algorithm.jasin_sinha.test_smoke
"""

from __future__ import annotations

import sys

import numpy as np

from static.src.base_algorithm.jasin_sinha import (
    make_dpfc,
    make_fictitious_only,
    make_ipfc,
    make_myopic,
    regret_ratio,
    simulate,
    solve_dlp,
    verify_solution,
)
from static.src.scenarios.jasin_sinha import make_instance


REFERENCE_RATIOS = {  # values @ seed=0, sim_seed=101, exact DPFC + paper Myopic
    "IPFC": 1.0093,
    "DPFC": 1.0072,
    "Myopic": 1.0481,
    "Fictitious-only": 1.7657,
}
TOL = 0.01  # ±1% tolerance on the per-seed ratio (loose – stochastic)


def check(cond: bool, msg: str) -> None:
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {msg}")
    if not cond:
        raise AssertionError(msg)


def main() -> int:
    print("jasin_sinha_2015 smoke test\n")

    # ── 1. Instance generation ────────────────────────────────────────────
    print("[1] Instance generation")
    inst = make_instance(seed=0)
    check(inst.n_items == 20, f"|I|=20, got {inst.n_items}")
    check(inst.n_facilities == 5, f"|K|=5, got {inst.n_facilities}")
    check(inst.lam.shape == (inst.n_order_types, inst.n_regions), "lam shape")
    check(np.isinf(inst.S[0]).all(), "fictitious facility row 0 has +inf stock")
    check((inst.S[1:] >= 0).all(), "real-facility stock non-negative")
    check(0 < inst.lam0 < 1, f"λ0 in (0,1), got {inst.lam0}")
    check(abs(inst.total_arrival_prob() - 1.0) < 1e-9, "λ0 + sum(λ) = 1")
    print()

    # ── 2. DLP solve ──────────────────────────────────────────────────────
    print("[2] DLP solver")
    sol = solve_dlp(inst, output_flag=0)
    check(sol.status == "optimal", f"solver status = {sol.status}")
    check(sol.optimal_cost > 0, f"J*(θ) > 0, got {sol.optimal_cost:.2f}")
    check(sol.pi.shape == (26, 5, 20, 10), f"π shape {sol.pi.shape}")
    check(sol.rho.shape == (26, 5, 10), f"ρ shape {sol.rho.shape}")
    verify_solution(sol)  # raises if violated
    print(f"        J*(θ) = {sol.optimal_cost:,.2f}, "
          f"solved in {sol.solve_time:.3f}s")
    print()

    # ── 3. Policies dispatch sanely ───────────────────────────────────────
    print("[3] Policy dispatches")
    rng = np.random.default_rng(0)
    S0 = inst.S.copy()
    for name, mk in [
        ("IPFC", make_ipfc(sol)),
        ("DPFC", make_dpfc(sol)),
        ("Myopic", make_myopic(inst)),
        ("Fictitious-only", make_fictitious_only(inst)),
    ]:
        # try a sample order across a few (q, j) combos
        for q in (0, 5, 15):
            for j in (0, 4, 9):
                disp = mk(q, j, S0, rng)
                items = inst.order_types[q]
                check(set(disp.keys()) == set(items),
                      f"{name}: dispatch keys = items for (q={q}, j={j})")
                check(all(0 <= k < inst.n_facilities for k in disp.values()),
                      f"{name}: all facility indices in range")
        print(f"        {name:>16s}: dispatch shape OK")
    print()

    # ── 4. Full simulation ────────────────────────────────────────────────
    print("[4] Simulation runs (seed=101)")
    results = {}
    for name, mk in [
        ("IPFC",            make_ipfc(sol)),
        ("DPFC",            make_dpfc(sol)),
        ("Myopic",          make_myopic(inst)),
        ("Fictitious-only", make_fictitious_only(inst)),
    ]:
        res = simulate(inst, mk, seed=101, policy_name=name)
        results[name] = res
        ratio = regret_ratio(res.total_cost, sol.optimal_cost)
        print(f"        {name:>16s}: cost={res.total_cost:>11,.2f} "
              f"ratio={ratio:.4f} arrivals={res.n_arrivals} "
              f"boxes/order={res.n_boxes / res.n_arrivals:.3f}")
        check(res.total_cost > 0, f"{name} cost > 0")
        check(res.n_arrivals > 0, f"{name} arrivals > 0")
        check(res.n_units > 0, f"{name} units > 0")
    print()

    # ── 5. Reference-value sanity ─────────────────────────────────────────
    print(f"[5] Ratios within ±{TOL*100:.1f}% of reference")
    for name, ref in REFERENCE_RATIOS.items():
        got = regret_ratio(results[name].total_cost, sol.optimal_cost)
        check(abs(got - ref) < TOL,
              f"{name:>16s}: expected {ref:.4f}, got {got:.4f}")
    print()

    # ── 6. Sanity inequalities ────────────────────────────────────────────
    print("[6] Cross-policy sanity checks")
    fict_cost = results["Fictitious-only"].total_cost
    for name in ("IPFC", "DPFC", "Myopic"):
        check(results[name].total_cost < fict_cost,
              f"{name} cost < Fictitious-only ({results[name].total_cost:,.0f} "
              f"< {fict_cost:,.0f})")
    # DPFC should at least not be worse than IPFC on a fixed seed (true here).
    check(results["DPFC"].total_cost <= results["IPFC"].total_cost,
          f"DPFC ({results['DPFC'].total_cost:,.0f}) "
          f"≤ IPFC ({results['IPFC'].total_cost:,.0f}) on seed=101")
    print()

    print("all checks passed ✓")
    return 0


if __name__ == "__main__":
    sys.exit(main())
