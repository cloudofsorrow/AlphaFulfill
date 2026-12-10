"""Method-based expected LP from Amil, Makhdoumi & Wei.

The repository-wide convention is that facility 0 is the fictitious facility.
A method therefore stores only real ``(item, facility)`` assignments; omitted
items are fulfilled by facility 0.  This is equivalent to the paper's partial
methods and keeps the method set at ``prod_i (1 + |K_i|)``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import product

import numpy as np
from solver_backend import LPModel

from static.src.scenarios.jasin_sinha import Instance


Method = tuple[tuple[int, int], ...]


@dataclass
class MethodLPSolution:
    """Optimal expected method flows and conditional sampling probabilities."""

    instance: Instance
    methods: list[tuple[Method, ...]]
    x: dict[tuple[int, int], np.ndarray]
    probabilities: dict[tuple[int, int], np.ndarray]
    resource_probabilities: np.ndarray  # unconditional per-period mu[k, i]
    optimal_cost: float
    solve_time: float
    status: str


def enumerate_methods(instance: Instance, q: int) -> tuple[Method, ...]:
    """Enumerate every feasible partial real-facility assignment for type ``q``."""
    choices: list[tuple[int, ...]] = []
    items = instance.order_types[q]
    for i in items:
        real = tuple(k for k in range(1, instance.n_facilities) if instance.S[k, i] > 0)
        choices.append((0, *real))  # 0 means omit the item (send it to fictitious)

    methods: list[Method] = []
    for facilities in product(*choices):
        methods.append(tuple((i, k) for i, k in zip(items, facilities) if k != 0))
    return tuple(methods)


def method_cost(instance: Instance, q: int, j: int, method: Method) -> float:
    """Cost of a partial method, including fictitious fulfillment of omissions."""
    assigned = {i: k for i, k in method}
    used: set[int] = set()
    total = 0.0
    for i in instance.order_types[q]:
        k = assigned.get(i, 0)
        total += float(instance.c[k, i, j])
        used.add(k)
    total += sum(float(instance.b[k, j]) for k in used)
    return total


def solve_method_lp(
    instance: Instance,
    *,
    output_flag: int = 0,
    threads: int = 0,
    method: int = -1,
    epsilon: float = 1e-12,
    solver: str | None = None,
) -> MethodLPSolution:
    """Solve equation (6), the paper's method-based expected LP."""
    Q, J, K, I, T = (
        instance.n_order_types,
        instance.n_regions,
        instance.n_facilities,
        instance.n_items,
        instance.T,
    )
    methods = [enumerate_methods(instance, q) for q in range(Q)]
    demand = T * instance.lam

    indices = [
        (q, j, m)
        for q in range(Q)
        for j in range(J)
        for m in range(len(methods[q]))
    ]

    t0 = time.perf_counter()
    model = LPModel("amil_method_lp", solver=solver, output_flag=output_flag, threads=threads, method=method)
    x_var = model.add_vars(indices, name="x")

    costs: dict[tuple[int, int, int], float] = {}
    for q, j, m in indices:
        costs[q, j, m] = method_cost(instance, q, j, methods[q][m])
    model.set_objective(model.quicksum(costs[idx] * x_var[idx] for idx in indices))

    for q in range(Q):
        for j in range(J):
            model.add_constr(
                model.quicksum(x_var[q, j, m] for m in range(len(methods[q])))
                == float(demand[q, j]),
                name=f"demand[{q},{j}]",
            )

    # Sparse inverted index: which method variables consume each resource.
    consumers: dict[tuple[int, int], list[tuple[int, int, int]]] = {
        (k, i): [] for k in range(1, K) for i in range(I) if instance.S[k, i] > 0
    }
    for q in range(Q):
        for m, assignments in enumerate(methods[q]):
            for i, k in assignments:
                for j in range(J):
                    consumers[k, i].append((q, j, m))
    for (k, i), used_by in consumers.items():
        model.add_constr(
            model.quicksum(x_var[idx] for idx in used_by) <= float(instance.S[k, i]),
            name=f"inventory[{k},{i}]",
        )

    model.solve()
    solve_time = time.perf_counter() - t0

    x: dict[tuple[int, int], np.ndarray] = {}
    probabilities: dict[tuple[int, int], np.ndarray] = {}
    resource_probabilities = np.zeros((K, I), dtype=float)
    for q in range(Q):
        for j in range(J):
            values = np.array(
                [model.value(x_var[q, j, m]) for m in range(len(methods[q]))], dtype=float
            )
            values[np.abs(values) < epsilon] = 0.0
            x[q, j] = values
            if demand[q, j] > epsilon:
                probs = np.clip(values / demand[q, j], 0.0, None)
                probs /= probs.sum()
            else:
                probs = np.zeros_like(values)
                probs[0] = 1.0
            probabilities[q, j] = probs
            for m, flow in enumerate(values):
                if flow <= epsilon:
                    continue
                for i, k in methods[q][m]:
                    resource_probabilities[k, i] += flow / T

    return MethodLPSolution(
        instance=instance,
        methods=methods,
        x=x,
        probabilities=probabilities,
        resource_probabilities=resource_probabilities,
        optimal_cost=model.objective_value,
        solve_time=solve_time,
        status="optimal",
    )


def verify_method_solution(sol: MethodLPSolution, tol: float = 1e-5) -> None:
    """Raise ``AssertionError`` if probability, demand, or capacity checks fail."""
    inst = sol.instance
    demand = inst.T * inst.lam
    for q in range(inst.n_order_types):
        for j in range(inst.n_regions):
            assert abs(sol.x[q, j].sum() - demand[q, j]) <= tol
            assert abs(sol.probabilities[q, j].sum() - 1.0) <= tol
    for k in range(1, inst.n_facilities):
        for i in range(inst.n_items):
            assert inst.T * sol.resource_probabilities[k, i] <= inst.S[k, i] + tol
