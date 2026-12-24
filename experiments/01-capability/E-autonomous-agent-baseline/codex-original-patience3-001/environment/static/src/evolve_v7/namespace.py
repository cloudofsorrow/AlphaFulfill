"""Execution namespaces and small helpers for evolved v4 code."""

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

from static.src.base_algorithm.jasin_sinha.dlp import solve_dlp
from static.src.evolve_v7.types import Artifact
from static.src.scenarios.jasin_sinha import Instance


def artifact_data(artifact: Artifact | None, default: Any = None) -> Any:
    """Safely return artifact data."""
    return artifact.data if artifact is not None else default


def artifact_id(artifact: Artifact | None, default: str = "") -> str:
    """Safely return artifact id."""
    return artifact.id if artifact is not None else default


def build_presolve_namespace(inst: Instance) -> dict[str, Any]:
    """Build namespace for executing ``presolve(inst)`` code."""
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
        "solve_dlp": solve_dlp,
        "inst": copy.deepcopy(inst),
    }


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

