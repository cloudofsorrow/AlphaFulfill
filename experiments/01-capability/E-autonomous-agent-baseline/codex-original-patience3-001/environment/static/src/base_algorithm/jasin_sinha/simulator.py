"""Discrete-event simulator for Jasin & Sinha (2015) §5.

The simulator processes ``inst.T`` periods. In each period:
  - One arrival is sampled from the joint distribution {no-arrival, (q, j)}
    with probabilities (lam0, lam_qj).
  - The configured policy assigns each item in the order to a facility.
  - Inventory is decremented at the chosen real facilities; fictitious facility
    has infinite stock and inflated cost.
  - Per-arrival cost (= variable + fixed) is accumulated.

If ``pass_period=True``, the dispatcher receives the current 0-based period
index as a 5th positional argument: ``dispatcher(q, j, S, rng, t)``.

Returns a `SimResult` with the cost trajectory plus useful diagnostics.

Implementation note: per-period sampling is vectorised — we pre-draw the entire
trajectory of arrival events at session start. With T = 10⁴ this is fast and
still uses ~constant memory (one int per period).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from static.src.base_algorithm.jasin_sinha.dlp import DLPSolution


Dispatcher = Callable[[int, int, np.ndarray, np.random.Generator], dict[int, int]]
# When simulate(..., pass_period=True), the dispatcher is instead called as
# dispatcher(q, j, S, rng, t) — i.e. a 5th positional argument with the current
# 0-based period index. This lets time-aware policies (e.g. evolve_v6) plan
# against the remaining horizon without changing the default protocol.


@dataclass
class SimResult:
    policy: str
    total_cost: float
    horizon: int
    n_arrivals: int
    n_boxes: int
    n_units: int
    n_split_orders: int
    n_fictitious_units: int
    final_inventory: np.ndarray   # (K, I) — row 0 (fictitious) unchanged
    per_period_cost: np.ndarray | None = None  # optional cost trace (off by default)
    order_records: list[dict] | None = None    # per-arrival detail (record_orders=True)


def _draw_arrival_stream(
    instance, T: int, rng: np.random.Generator
) -> np.ndarray:
    """Pre-draw a length-T arrival stream.

    Encoding: -1 → no arrival; else value = q * J + j.
    """
    J = instance.n_regions
    Q = instance.n_order_types
    flat = instance.lam.flatten()
    probs = np.concatenate([[instance.lam0], flat])
    probs = probs / probs.sum()
    raw = rng.choice(len(probs), size=T, p=probs)  # 0..Q*J
    # Map: 0 → -1 (no arrival), 1..QJ → (q,j) index 0..QJ-1
    return raw - 1


def simulate(
    instance,
    dispatcher: Dispatcher,
    *,
    policy_name: str = "policy",
    seed: int = 0,
    T: int | None = None,
    record_trace: bool = False,
    pass_period: bool = False,
    record_orders: bool = False,
    arrival_seed: int | None = None,
    policy_seed: int | None = None,
    arrival_stream: np.ndarray | None = None,
) -> SimResult:
    # Preserve the historical single-RNG behavior unless an experiment asks
    # for independent arrival and policy streams.  The latter is essential for
    # paired comparisons: a policy drawing extra random numbers must not alter
    # future arrivals.
    if arrival_seed is None and policy_seed is None and arrival_stream is None:
        rng = np.random.default_rng(seed)
        arrival_rng = rng
    else:
        arrival_rng = np.random.default_rng(seed if arrival_seed is None else arrival_seed)
        rng = np.random.default_rng(seed if policy_seed is None else policy_seed)
    horizon = int(T or instance.T)
    if arrival_stream is None:
        arrivals = _draw_arrival_stream(instance, horizon, arrival_rng)
    else:
        arrivals = np.asarray(arrival_stream, dtype=np.int64)
        if arrivals.shape != (horizon,):
            raise ValueError(
                f"arrival_stream shape {arrivals.shape} does not match horizon {(horizon,)}"
            )
    J = instance.n_regions

    S = instance.S.copy()
    c = instance.c
    b = instance.b
    order_types = instance.order_types

    total_cost = 0.0
    n_arrivals = 0
    n_boxes = 0
    n_units = 0
    n_split = 0
    n_fictitious = 0
    trace = np.zeros(horizon, dtype=float) if record_trace else None
    records: list[dict] | None = [] if record_orders else None

    for t in range(horizon):
        ev = int(arrivals[t])
        if ev < 0:
            continue
        q, j = divmod(ev, J)
        # Pass a copy of the inventory so a malicious/evolved dispatcher cannot
        # mutate the simulator's working inventory (e.g., inflate stock) and
        # bypass feasibility enforcement.
        if pass_period:
            dispatch_map = dispatcher(q, j, S.copy(), rng, t)
        else:
            dispatch_map = dispatcher(q, j, S.copy(), rng)

        # --- Enforce inventory feasibility ---
        # A dispatcher (especially LLM-evolved ones) may return an infeasible
        # plan that assigns more units to a real facility than its current stock.
        # We cap real-facility assignments at the available stock and route the
        # excess to the fictitious facility.  This prevents both inter-order
        # over-allocation and intra-order over-allocation of the same item.
        planned_qty: dict[tuple[int, int], int] = {}
        for i, k in dispatch_map.items():
            planned_qty[(k, i)] = planned_qty.get((k, i), 0) + 1

        feasible_qty: dict[tuple[int, int], int] = {}
        for (k, i), qty in planned_qty.items():
            if k == 0:
                feasible_qty[(k, i)] = qty
            else:
                feasible_qty[(k, i)] = min(qty, max(0, int(S[k, i])))

        used_k: set[int] = set()
        var_cost = 0.0
        order_fict = 0
        fict_var_cost = 0.0
        fict_premium = 0.0
        for i, k in dispatch_map.items():
            if k != 0 and feasible_qty.get((k, i), 0) > 0:
                feasible_qty[(k, i)] -= 1
                actual_k = k
            else:
                actual_k = 0

            var_cost += c[actual_k, i, j]
            used_k.add(actual_k)
            if actual_k != 0:
                S[actual_k, i] -= 1
            else:
                n_fictitious += 1
                order_fict += 1
                if records is not None:
                    fict_var_cost += c[0, i, j]
                    # premium over the cheapest real facility for this (i, j)
                    fict_premium += c[0, i, j] - min(c[kk, i, j] for kk in range(1, instance.n_facilities))

        fixed_cost = sum(b[k, j] for k in used_k)
        step_cost = var_cost + fixed_cost
        total_cost += step_cost
        if trace is not None:
            trace[t] = step_cost
        n_arrivals += 1
        n_boxes += len(used_k)
        n_units += len(dispatch_map)
        if len(used_k) > 1:
            n_split += 1
        if records is not None:
            records.append(
                {
                    "t": t,
                    "q": q,
                    "j": j,
                    "n_items": len(dispatch_map),
                    "n_boxes": len(used_k),
                    "n_fict_units": order_fict,
                    "fict_var_cost": fict_var_cost,
                    "fict_premium": fict_premium,
                    "cost": step_cost,
                }
            )

    return SimResult(
        policy=policy_name,
        total_cost=total_cost,
        horizon=horizon,
        n_arrivals=n_arrivals,
        n_boxes=n_boxes,
        n_units=n_units,
        n_split_orders=n_split,
        n_fictitious_units=n_fictitious,
        final_inventory=S,
        per_period_cost=trace,
        order_records=records,
    )


def regret_ratio(sim_cost: float, dlp_cost: float) -> float:
    """E[C^π(θ)] / J*(θ) — the performance measure used in §5."""
    return sim_cost / dlp_cost


if __name__ == "__main__":
    from static.src.base_algorithm.jasin_sinha.dlp import solve_dlp
    from static.src.scenarios.jasin_sinha import make_instance
    from static.src.base_algorithm.jasin_sinha.policies import make_dpfc, make_fictitious_only, make_ipfc, make_myopic

    inst = make_instance(seed=0)
    sol = solve_dlp(inst, output_flag=0)
    print(f"J*(θ) = {sol.optimal_cost:,.2f}")

    seeds = [101]
    pols = {
        "IPFC": make_ipfc(sol),
        "DPFC": make_dpfc(sol),
        "Myopic": make_myopic(inst),
        "Fictitious-only": make_fictitious_only(inst),
    }
    for name, dispatcher in pols.items():
        for s in seeds:
            res = simulate(inst, dispatcher, policy_name=name, seed=s)
            ratio = regret_ratio(res.total_cost, sol.optimal_cost)
            avg_boxes = res.n_boxes / max(res.n_arrivals, 1)
            print(f"{name:>16s} seed={s} cost={res.total_cost:,.2f} "
                  f"ratio={ratio:.4f} arrivals={res.n_arrivals} "
                  f"boxes/order={avg_boxes:.3f} "
                  f"fictitious_units={res.n_fictitious_units} "
                  f"split={res.n_split_orders}")
