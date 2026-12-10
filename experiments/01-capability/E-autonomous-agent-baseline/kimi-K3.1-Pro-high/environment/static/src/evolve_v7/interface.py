"""Execution interface for bounded-channel presolve/dispatch pairs."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from static.src.base_algorithm.jasin_sinha.simulator import simulate
from static.src.evolve_v7.artifacts import artifact_fingerprint, normalize_artifact
from static.src.evolve_v7.namespace import build_dispatch_namespace, build_presolve_namespace
from static.src.evolve_v7.types import Artifact, PresolveRunResult
from static.src.scenarios.jasin_sinha import Instance


PresolveFunction = Callable[[Instance], Any]
DispatchFunction = Callable[
    [int, int, np.ndarray, np.random.Generator, Artifact | None, int, int],
    dict[int, int],
]


def compile_presolve(presolve_code: str, inst: Instance) -> PresolveFunction:
    """Compile presolve code and return its function."""
    namespace = build_presolve_namespace(inst)
    try:
        exec(presolve_code, namespace)
    except Exception as exc:
        raise ValueError(f"Failed to compile presolve code: {exc}") from exc
    fn = namespace.get("presolve")
    if not callable(fn):
        raise ValueError("Compiled code does not define callable presolve(inst)")
    return fn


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


def run_presolve(
    presolve_code: str,
    inst: Instance,
    *,
    max_artifact_bytes: int,
) -> PresolveRunResult:
    """Compile and run presolve once for an instance."""
    t0 = time.perf_counter()
    try:
        fn = compile_presolve(presolve_code, inst)
        raw = fn(inst)
        artifact = normalize_artifact(raw, max_bytes=max_artifact_bytes)
        fp = artifact_fingerprint(artifact)
        return PresolveRunResult(
            ok=True,
            artifact=artifact,
            elapsed_sec=time.perf_counter() - t0,
            fingerprint=fp,
        )
    except Exception as exc:
        return PresolveRunResult(
            ok=False,
            artifact=None,
            elapsed_sec=time.perf_counter() - t0,
            error=str(exc),
        )


def make_dispatcher(
    dispatch_code: str,
    inst: Instance,
    artifact: Artifact | None,
) -> Callable[[int, int, np.ndarray, np.random.Generator, int], dict[int, int]]:
    """Wrap v7 dispatch into the simulator's period-aware 5-argument dispatcher.

    The simulator (with ``pass_period=True``) calls ``dispatcher(q, j, S, rng, t)``;
    the individual's ``dispatch(q, j, S, rng, artifact, t, T)`` gets the artifact
    via closure plus the current period index ``t`` and total horizon ``T``.
    """
    dispatch_fn = compile_dispatch(dispatch_code, inst)
    horizon = int(inst.T)

    def dispatcher(q: int, j: int, S: np.ndarray, rng: np.random.Generator, t: int) -> dict[int, int]:
        raw = dispatch_fn(q, j, S, rng, artifact, t, horizon)
        return normalize_assignment(raw, inst, q)

    return dispatcher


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


def simulate_with_artifact(
    dispatch_code: str,
    inst: Instance,
    artifact: Artifact | None,
    *,
    seed: int,
    policy_name: str,
) -> Any:
    """Run simulator for one seed with a fixed artifact."""
    dispatcher = make_dispatcher(dispatch_code, inst, artifact)
    return simulate(inst, dispatcher, policy_name=policy_name, seed=seed, pass_period=True)

