"""Execution namespaces and small helpers for evolved 2sEvolve code."""

from __future__ import annotations

import collections
import functools
import heapq
import itertools
import math
import random
import statistics
from typing import Any

import numpy as np

from src.base_algorithm.jasin_sinha.dlp import solve_dlp
from src.evolve_2sevolve.types import Artifact


# InstanceView is imported lazily below to avoid a circular import at module load.


def _check_finite_inputs(inst: Any) -> None:
    """Reject non-finite demand/cost inputs before entering the LP solver.

    Evolved presolve code can produce NaN/inf demand estimates (e.g. 0/0 in a
    custom estimator). Feeding those into the LP solver can stall inside native code,
    which the SIGALRM time budget cannot interrupt.  Failing fast here turns a
    potential hang into a clean presolve failure.  ``S`` is deliberately not
    checked: row 0 is +inf by design (the fictitious fallback facility).
    """
    for name in ("lam", "c", "b"):
        arr = getattr(inst, name, None)
        if arr is None:
            continue
        a = np.asarray(arr, dtype=float)
        if a.size and not np.all(np.isfinite(a)):
            raise ValueError(f"solve_dlp refused: inst.{name} contains NaN/inf")
    lam0 = getattr(inst, "lam0", None)
    if lam0 is not None and not np.isfinite(float(lam0)):
        raise ValueError("solve_dlp refused: inst.lam0 is NaN/inf")


def _guarded_solve_dlp(inst: Any, *args: Any, **kwargs: Any) -> Any:
    """solve_dlp with a fail-fast finiteness check on the instance inputs."""
    _check_finite_inputs(inst)
    return solve_dlp(inst, *args, **kwargs)


def artifact_data(artifact: Artifact | None, default: Any = None) -> Any:
    """Safely return artifact data."""
    return artifact.data if artifact is not None else default


def artifact_id(artifact: Artifact | None, default: str = "") -> str:
    """Safely return artifact id."""
    return artifact.id if artifact is not None else default


def build_presolve_namespace(inst: Any) -> dict[str, Any]:
    """Build namespace for executing ``presolve(inst)`` code.

    ``inst`` is an ``InstanceView`` in the dynamic setting. It exposes the
    same static attributes as a static ``Instance`` plus demand history and
    the current inventory state at the requested arrival index.
    """
    return {
        "np": np,
        "math": math,
        "random": random,
        "collections": collections,
        "itertools": itertools,
        "heapq": heapq,
        "statistics": statistics,
        "functools": functools,
        "Artifact": Artifact,
        "solve_dlp": _guarded_solve_dlp,
        "inst": inst,
    }


def build_dispatch_namespace(inst: Any) -> dict[str, Any]:
    """Build namespace for executing ``dispatch(..., artifact)`` code.

    ``inst`` is an ``InstanceView`` at the current arrival index. The dynamic
    simulator updates ``inst`` in this namespace before each dispatch call so
    that the evolved dispatcher always sees the current time-limited view.
    """
    return {
        "np": np,
        "math": math,
        "random": random,
        "collections": collections,
        "itertools": itertools,
        "heapq": heapq,
        "statistics": statistics,
        "functools": functools,
        "Artifact": Artifact,
        "artifact_data": artifact_data,
        "artifact_id": artifact_id,
        "inst": inst,
    }
