"""Discrete-event simulator for Jasin & Sinha (2015) §5.

The original static simulator (``simulate``) processes ``inst.T`` periods and
samples no-arrival / (q, j) events from ``(lam0, lam)``.

This module also provides period-based dynamic simulation for the
``dynamic/`` package. In the dynamic interpretation ``T`` is still the total
number of periods; demand may change at specific period indices. Each period
samples an arrival independently from the active ``(lam0, lam)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


Dispatcher = Callable[[int, int, np.ndarray, np.random.Generator], dict[int, int]]

# Dynamic dispatch function used by the dynamic simulator.
# The inner evolved/static dispatch keeps the static signature (q, j, S, rng, artifact);
# the simulator passes period_index to the wrapper so it can update the view.
DynamicDispatchFunction = Callable[
    [int, int, np.ndarray, np.random.Generator, Any | None, int],
    dict[int, int],
]

# Salt separating the dispatch rng stream from the arrival rng stream.
_DISPATCH_RNG_SALT = 0xD159A7C4

# Kept for API compatibility; not currently used by the evaluator.
DynamicDispatcher = Callable[
    [int, int, np.ndarray, np.random.Generator],
    dict[int, int],
]


@dataclass
class SimResult:
    """Result of a simulation run."""

    policy: str
    total_cost: float
    horizon: int
    n_arrivals: int
    n_boxes: int
    n_units: int
    n_split_orders: int
    n_fictitious_units: int
    final_inventory: np.ndarray   # (K, I) — row 0 (fictitious) unchanged
    per_period_cost: np.ndarray | None = None
    epoch_costs: list[float] = field(default_factory=list)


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
) -> SimResult:
    """Static simulator for backward compatibility."""
    rng = np.random.default_rng(seed)
    horizon = int(T or instance.T)
    arrivals = _draw_arrival_stream(instance, horizon, rng)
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

    for t in range(horizon):
        ev = int(arrivals[t])
        if ev < 0:
            continue
        q, j = divmod(ev, J)
        dispatch_map = dispatcher(q, j, S.copy(), rng)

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
    )


def _draw_period_event(
    dyn_inst,
    period_index: int,
    rng: np.random.Generator,
) -> tuple[int, int] | None:
    """Sample one period event. Returns (q, j) or None for no arrival."""
    lam, lam0 = dyn_inst.demand_at(period_index)
    J = dyn_inst.initial.n_regions
    flat = lam.flatten()
    probs = np.concatenate([[lam0], flat])
    total = float(probs.sum())
    if total <= 0:
        return None
    probs = probs / total
    raw = int(rng.choice(len(probs), p=probs))  # 0..Q*J
    if raw == 0:
        return None
    ev = raw - 1
    q, j = divmod(ev, J)
    return q, j


def simulate_epoch(
    dyn_inst,
    dispatch_fn: DynamicDispatchFunction,
    artifact: Any,
    *,
    epoch_start: int,
    epoch_end: int,
    S_start: np.ndarray,
    epoch_index: int,
    seed: int,
    policy_name: str = "policy",
    record_trace: bool = False,
    observed_arrivals: list[tuple[int, int, int]] | None = None,
    arrival_rng: np.random.Generator | None = None,
    dispatch_rng: np.random.Generator | None = None,
) -> tuple[SimResult, np.ndarray]:
    """Simulate periods [epoch_start, epoch_end) with a fixed artifact.

    Returns the epoch's SimResult and the final inventory. If
    ``observed_arrivals`` is provided, each realized arrival is appended to
    it as ``(period_index, q, j)``.

    The arrival stream and the dispatch randomness use two INDEPENDENT rng
    streams derived from ``seed``: an evolved dispatch that consumes rng must
    not change the arrival sequence (paired fair comparison across policies).
    """
    # Passing persistent generators makes streams independent of update
    # boundaries. Omitted generators preserve legacy per-epoch seeding.
    rng_arrival = arrival_rng if arrival_rng is not None else np.random.default_rng(seed)
    rng_dispatch = dispatch_rng if dispatch_rng is not None else np.random.default_rng([seed, _DISPATCH_RNG_SALT])
    S = S_start.copy()
    arrivals_out = observed_arrivals if observed_arrivals is not None else []

    total_cost = 0.0
    n_arrivals = 0
    n_boxes = 0
    n_units = 0
    n_split = 0
    n_fictitious = 0
    n_steps = epoch_end - epoch_start
    trace = np.zeros(n_steps, dtype=float) if record_trace else None

    for offset in range(n_steps):
        period_index = epoch_start + offset
        event = _draw_period_event(dyn_inst, period_index, rng_arrival)
        if event is None:
            if trace is not None:
                trace[offset] = 0.0
            continue
        q, j = event
        arrivals_out.append((period_index, q, j))
        allocation = dispatch_fn(q, j, S.copy(), rng_dispatch, artifact, period_index)

        planned_qty: dict[tuple[int, int], int] = {}
        for i, k in allocation.items():
            planned_qty[(k, i)] = planned_qty.get((k, i), 0) + 1

        feasible_qty: dict[tuple[int, int], int] = {}
        for (k, i), qty in planned_qty.items():
            if k == 0:
                feasible_qty[(k, i)] = qty
            else:
                feasible_qty[(k, i)] = min(qty, max(0, int(S[k, i])))

        used_k: set[int] = set()
        var_cost = 0.0
        for i, k in allocation.items():
            if k != 0 and feasible_qty.get((k, i), 0) > 0:
                feasible_qty[(k, i)] -= 1
                actual_k = k
            else:
                actual_k = 0

            var_cost += dyn_inst.initial.c[actual_k, i, j]
            used_k.add(actual_k)
            if actual_k != 0:
                S[actual_k, i] -= 1
            else:
                n_fictitious += 1

        fixed_cost = sum(dyn_inst.initial.b[k, j] for k in used_k)
        step_cost = var_cost + fixed_cost
        total_cost += step_cost
        if trace is not None:
            trace[offset] = step_cost
        n_arrivals += 1
        n_boxes += len(used_k)
        n_units += len(allocation)
        if len(used_k) > 1:
            n_split += 1

    result = SimResult(
        policy=policy_name,
        total_cost=total_cost,
        horizon=n_steps,
        n_arrivals=n_arrivals,
        n_boxes=n_boxes,
        n_units=n_units,
        n_split_orders=n_split,
        n_fictitious_units=n_fictitious,
        final_inventory=S,
        per_period_cost=trace,
        epoch_costs=[total_cost],
    )
    return result, S


def simulate_dynamic_with_artifacts(
    dyn_inst,
    dispatch_fn: DynamicDispatchFunction,
    artifacts: dict[int, Any],
    *,
    epoch: int = 200,
    seed: int = 0,
    policy_name: str = "policy",
    S_start: np.ndarray | None = None,
    record_trace: bool = False,
    observed_arrivals: list[tuple[int, int, int]] | None = None,
) -> SimResult:
    """Simulate the full dynamic trajectory using per-epoch artifacts.

    ``artifacts`` maps period_start to the artifact active in that epoch.
    Missing entries mean no artifact (``None``).
    """
    T = dyn_inst.T
    if S_start is None:
        S_start = dyn_inst.initial.S.copy()

    total_cost = 0.0
    total_arrivals = 0
    total_boxes = 0
    total_units = 0
    total_split = 0
    total_fictitious = 0
    epoch_costs: list[float] = []
    S = S_start.copy()
    arrivals_out = observed_arrivals if observed_arrivals is not None else []

    rng = np.random.default_rng(seed)
    n_epochs = (T + epoch - 1) // epoch
    epoch_seeds = [int(rng.integers(0, 2**31)) for _ in range(n_epochs)]

    k = 0
    for epoch_start in range(0, T, epoch):
        epoch_end = min(epoch_start + epoch, T)
        artifact = artifacts.get(epoch_start)
        epoch_result, S = simulate_epoch(
            dyn_inst,
            dispatch_fn,
            artifact,
            epoch_start=epoch_start,
            epoch_end=epoch_end,
            S_start=S,
            epoch_index=k,
            seed=epoch_seeds[k],
            policy_name=f"{policy_name}_epoch_{k}",
            record_trace=record_trace,
            observed_arrivals=arrivals_out,
        )
        total_cost += epoch_result.total_cost
        total_arrivals += epoch_result.n_arrivals
        total_boxes += epoch_result.n_boxes
        total_units += epoch_result.n_units
        total_split += epoch_result.n_split_orders
        total_fictitious += epoch_result.n_fictitious_units
        epoch_costs.append(epoch_result.total_cost)
        k += 1

    return SimResult(
        policy=policy_name,
        total_cost=total_cost,
        horizon=T,
        n_arrivals=total_arrivals,
        n_boxes=total_boxes,
        n_units=total_units,
        n_split_orders=total_split,
        n_fictitious_units=total_fictitious,
        final_inventory=S,
        per_period_cost=None,
        epoch_costs=epoch_costs,
    )


def regret_ratio(sim_cost: float, dlp_cost: float) -> float:
    """E[C^π(θ)] / J*(θ) — the performance measure used in §5."""
    return sim_cost / dlp_cost


if __name__ == "__main__":
    from src.base_algorithm.jasin_sinha.dlp import solve_dlp
    from src.base_algorithm.jasin_sinha.policies import make_dpfc, make_fictitious_only, make_ipfc, make_myopic
    from static.src.scenarios.jasin_sinha import make_instance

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
