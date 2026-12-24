from __future__ import annotations

import collections
import copy
import functools
import heapq
import itertools
import json
import math
import random
import statistics
from typing import Any

import numpy as np

from instance import Instance
from dataclasses import dataclass
from collections.abc import Callable
DispatchFunction = Callable

@dataclass
class Artifact:
    id: str
    description: str
    form: str
    data: Any
 
def artifact_data(artifact: Artifact | None, default: Any = None) -> Any:
    """Safely return artifact data."""
    return artifact.data if artifact is not None else default


def artifact_id(artifact: Artifact | None, default: str = "") -> str:
    """Safely return artifact id."""
    return artifact.id if artifact is not None else default


def build_dispatch_namespace(inst: Instance) -> dict[str, Any]:
    """Build namespace for executing ``dispatch(..., artifact)`` code."""
    return {
        "np": np,
        "math": math,
        "random": random,
        "json": json,
        "collections": collections,
        "itertools": itertools,
        "heapq": heapq,
        "statistics": statistics,
        "functools": functools,
        "Artifact": Artifact,
        "artifact_data": artifact_data,
        "artifact_id": artifact_id,
        "inst": copy.deepcopy(inst),
    }

def compile_dispatch(dispatch_code: str, inst: Instance) -> DispatchFunction:
    """Compile dispatch code and return its function."""
    namespace = build_dispatch_namespace(inst)
    try:
        exec(dispatch_code, namespace)
    except Exception as exc:
        raise ValueError(f"Failed to compile dispatch code: {exc}") from exc
    fn = namespace.get("dispatch")
    if not callable(fn):
        raise ValueError("Compiled code does not define callable dispatch(q, j, S, rng, artifact, t, T)")
    return fn


def normalize_assignment(raw: Any, inst: Instance, q: int) -> dict[int, int]:
    """Validate and repair an assignment enough for simulator safety."""
    items = tuple(inst.order_types[q])
    if not isinstance(raw, dict):
        raw = {}

    out: dict[int, int] = {}
    for i in items:
        k = raw.get(i, 0)
        try:
            ik = int(k)
        except Exception:
            ik = 0
        if ik < 0 or ik >= inst.n_facilities:
            ik = 0
        out[int(i)] = ik
    return out


