"""COPT LP adapter shared by static and dynamic experiments."""

from __future__ import annotations

import os
from typing import Any, Iterable


def solver_name(solver: str | None = None) -> str:
    name = (solver or os.environ.get("FULFILLMENT_LP_SOLVER", "copt")).strip().lower()
    if name != "copt":
        raise ValueError(
            f"Unsupported LP solver {name!r}; AlphaFulfill supports only 'copt'. "
            "Set FULFILLMENT_LP_SOLVER=copt or unset it."
        )
    return name


class LPModel:
    """Only the linear-programming operations used by the copied baselines."""

    def __init__(self, name: str, *, solver: str | None, output_flag: int, threads: int, method: int):
        self.solver = solver_name(solver)
        if method not in (-1, 1, 2):
            raise ValueError("COPT LP method must be -1 (auto), 1 (dual), or 2 (barrier)")
        try:
            import coptpy as cp
        except ImportError as exc:
            raise RuntimeError(
                "coptpy is required. Install static/requirements.txt in the fulfill environment."
            ) from exc
        self._api = cp
        self._env = cp.Envr()
        self.model = self._env.createModel(name)
        self.model.setParam(cp.COPT.Param.Logging, int(bool(output_flag)))
        self.model.setParam(cp.COPT.Param.Threads, -1 if threads == 0 else threads)
        self.model.setParam(cp.COPT.Param.LpMethod, method)
        self._minimize = cp.COPT.MINIMIZE
        self._optimal = cp.COPT.OPTIMAL

    def add_vars(self, indices: list[tuple[int, ...]], name: str) -> Any:
        return self.model.addVars(self._api.tuplelist(indices), lb=0.0, nameprefix=name)

    def quicksum(self, terms: Iterable[Any]) -> Any:
        return self._api.quicksum(terms)

    def set_objective(self, expression: Any) -> None:
        self.model.setObjective(expression, self._minimize)

    def add_constr(self, expression: Any, name: str) -> None:
        self.model.addConstr(expression, name=name)

    def solve(self) -> None:
        self.model.solve()
        status = self.model.status
        if status != self._optimal:
            raise RuntimeError(f"LP did not solve to optimality ({self.solver} status={status})")

    @property
    def objective_value(self) -> float:
        return float(self.model.objval)

    @staticmethod
    def value(var: Any) -> float:
        return float(var.x)
