"""Execution interface for 2sEvolve presolve/dispatch pairs."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from src.base_algorithm.jasin_sinha.simulator import (
    DynamicDispatchFunction,
    simulate_dynamic_with_artifacts,
)
from src.evolve_2sevolve.artifacts import (
    artifact_contains_nan,
    artifact_fingerprint,
    normalize_artifact,
)
from src.evolve_2sevolve.namespace import build_dispatch_namespace, build_presolve_namespace
from src.evolve_2sevolve.types import Artifact, PresolveRunResult
from src.scenarios.dynamic_instance import DynamicInstance


PresolveFunction = Callable[[Any], Any]


def compile_presolve(presolve_code: str, view: Any) -> PresolveFunction:
    """Compile presolve code against a time-limited instance view."""
    namespace = build_presolve_namespace(view)
    try:
        exec(presolve_code, namespace)
    except Exception as exc:
        raise ValueError(f"Failed to compile presolve code: {exc}") from exc
    fn = namespace.get("presolve")
    if not callable(fn):
        raise ValueError("Compiled code does not define callable presolve(inst)")
    return fn


def run_presolve(
    presolve_code: str,
    view: Any,
    *,
    max_artifact_bytes: int,
) -> PresolveRunResult:
    """Compile and run presolve once for a time-limited view."""
    t0 = time.perf_counter()
    try:
        fn = compile_presolve(presolve_code, view)
        raw = fn(view)
        artifact = normalize_artifact(raw, max_bytes=max_artifact_bytes)
        if artifact_contains_nan(artifact):
            raise ValueError("presolve artifact contains NaN values")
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


def compile_dynamic_dispatch(
    dispatch_code: str,
    initial_view: Any,
) -> tuple[DynamicDispatchFunction, dict[str, Any]]:
    """Compile dynamic dispatch code and return (function, namespace).

    The namespace is returned so that the caller can update ``inst`` before
    each dispatch call to reflect the current time-limited view.
    """
    namespace = build_dispatch_namespace(initial_view)
    try:
        exec(dispatch_code, namespace)
    except Exception as exc:
        raise ValueError(f"Failed to compile dispatch code: {exc}") from exc
    fn = namespace.get("dispatch")
    if not callable(fn):
        raise ValueError(
            "Compiled code does not define callable dispatch(q, j, S, rng, artifact)"
        )
    return fn, namespace


def make_dynamic_dispatcher_with_artifacts(
    dispatch_code: str,
    dyn_inst: DynamicInstance,
    artifacts: dict[int, Artifact | None],
    *,
    epoch: int = 200,
    observed_arrivals: list[tuple[int, int, int]] | None = None,
    estimate_window: int | None = 1000,
) -> DynamicDispatchFunction:
    """Wrap evolved dispatch and select the active artifact per period.

    The inner dispatch function keeps the same signature as in the static
    setting: ``dispatch(q, j, S, rng, artifact)``. Time information is
    available through ``inst.period_index`` in the view when needed.

    If ``observed_arrivals`` is provided, it is shared with the simulator so
    that the dispatch view sees the arrival trajectory observed so far.
    ``estimate_window`` bounds the demand-estimation window of the dispatch
    views (useful to keep proxy simulations cheap).
    """
    arrivals = observed_arrivals if observed_arrivals is not None else []
    initial_view = dyn_inst.view(
        0, dyn_inst.initial.S.copy(), arrivals, estimate_window=estimate_window
    )
    dispatch_fn, namespace = compile_dynamic_dispatch(dispatch_code, initial_view)

    def dispatch_fn_with_artifact(
        q: int,
        j: int,
        S: np.ndarray,
        rng: np.random.Generator,
        artifact: Any,
        period_index: int,
    ) -> dict[int, int]:
        view = dyn_inst.view(period_index, S, arrivals, estimate_window=estimate_window)
        namespace["inst"] = view
        raw = dispatch_fn(q, j, S, rng, artifact)
        return normalize_assignment(raw, dyn_inst.initial, q)

    return dispatch_fn_with_artifact


def normalize_assignment(raw: Any, initial: Any, q: int) -> dict[int, int]:
    """Validate and repair an assignment enough for simulator safety."""
    items = tuple(initial.order_types[q])
    if not isinstance(raw, dict):
        raw = {}

    out: dict[int, int] = {}
    for i in items:
        k = raw.get(i, 0)
        try:
            ik = int(k)
        except Exception:
            ik = 0
        if ik < 0 or ik >= initial.n_facilities:
            ik = 0
        out[int(i)] = ik
    return out


def simulate_with_artifact(
    dispatch_code: str,
    dyn_inst: DynamicInstance,
    artifacts: dict[int, Artifact | None],
    *,
    epoch: int = 200,
    seed: int,
    policy_name: str,
) -> Any:
    """Run dynamic simulator for one seed with per-epoch artifacts."""
    dispatch_fn = make_dynamic_dispatcher_with_artifacts(
        dispatch_code, dyn_inst, artifacts, epoch=epoch
    )
    return simulate_dynamic_with_artifacts(
        dyn_inst,
        dispatch_fn,
        artifacts,
        epoch=epoch,
        seed=seed,
        policy_name=policy_name,
    )
