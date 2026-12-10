"""Adapters that run static-track algorithms on dynamic instances.

This module is the bridge between the static v7 world (evolved individuals
with a 7-argument ``dispatch(q, j, S, rng, artifact, t, T)`` and the paper
baseline panel behind ``prepare_baseline``) and the dynamic deployment loop.

Contract
--------
An algorithm is *prepared* on a view of the dynamic instance at an absolute
period ``t0``:

1. The view (a ``RemainingHorizonView``) is materialized into a plain static
   ``Instance``: estimated demand (``lam``/``lam0`` from observed history),
   current inventory ``S``, and ``T = periods_remaining``.
2. The algorithm's offline step runs on that static sub-problem unchanged:
   a v7 individual runs its own ``presolve``/``dispatch`` code; a baseline
   runs ``prepare_baseline`` (LP solve + policy construction). No algorithm
   code is modified.
3. The returned dispatcher follows the static period-aware contract
   ``dispatcher(q, j, S, rng, t_rel)`` where ``t_rel = t_abs - t0`` is the
   period relative to the sub-problem the offline step was computed for, and
   the dispatcher's notion of horizon is ``T_sub = T_total - t0`` (closed
   over at prepare time). ``as_dynamic_dispatch`` adapts it to the dynamic
   simulator's 6-argument ``DynamicDispatchFunction``.

Deployment modes (see ``adaptation_runner``) then decide *when* to prepare:
``frozen`` prepares once at t=0; ``represolve`` re-prepares at every segment
boundary on the latest view.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

import numpy as np

from src.scenarios.dynamic_instance import InstanceView, RemainingHorizonView
from static.src.evolve_v7.artifacts import DEFAULT_MAX_ARTIFACT_BYTES

REPO_ROOT = Path(__file__).resolve().parents[3]

# New V7 runs are supplied explicitly. No historical checkpoint is bundled.
_configured_v7_run = os.getenv("STANDARD_V7_RUN_DIR", "")
V7_RUN_DIR = Path(_configured_v7_run).expanduser().resolve() if _configured_v7_run else None

BASELINE_NAMES = (
    "myopic_js",
    "myopic_ma",
    "independent",
    "dpfc",
    "dilate",
    "forceopen",
    "amil_nu_0",
    "amil_nu_001",
    "amil_nu_01",
    "amil_nu_1",
    "zhao_myopic",
)
# Baselines with no offline computation: represolve degenerates to frozen.
_NO_OFFLINE_BASELINES = {"myopic_js", "myopic_ma", "zhao_myopic"}


@dataclass
class AlgorithmSpec:
    """A deployable algorithm: a v7 individual directory or a named baseline."""

    algo_id: str
    kind: str  # "v7_individual" | "baseline"
    ref: str  # v7: individual directory; baseline: prepare_baseline name
    has_offline: bool = True


@dataclass
class PreparedAlgorithm:
    """An algorithm prepared on the sub-problem at absolute period ``t0``."""

    spec: AlgorithmSpec
    dispatcher: Callable[
        [int, int, np.ndarray, np.random.Generator, int], dict[int, int]
    ]
    t0: int  # absolute period at which the offline step ran
    T_sub: int  # remaining horizon the offline step was computed for
    offline_sec: float
    info: dict[str, Any] = field(default_factory=dict)


class PrepareError(RuntimeError):
    """The algorithm's offline step failed on the given view."""


def _v7_spec(individual_dir: Path, algo_id: str) -> AlgorithmSpec:
    return AlgorithmSpec(algo_id=algo_id, kind="v7_individual", ref=str(individual_dir))


def ALGORITHM_REGISTRY() -> dict[str, AlgorithmSpec]:
    """Named algorithms available to the CLI (fresh copies each call)."""
    registry: dict[str, AlgorithmSpec] = {}
    for name in BASELINE_NAMES:
        registry[name] = AlgorithmSpec(
            algo_id=name,
            kind="baseline",
            ref=name,
            has_offline=name not in _NO_OFFLINE_BASELINES,
        )
    return registry


def resolve_algorithm(query: str) -> AlgorithmSpec:
    """Resolve a CLI token to an :class:`AlgorithmSpec`.

    Accepted forms:

    - ``v7:<id>`` — an individual under ``STANDARD_V7_RUN_DIR``;
    - ``base:dpfc`` — a baseline by ``prepare_baseline`` name;
    - ``v7dir:<path>`` — any directory holding ``presolve.py``/``dispatch.py``;
    - bare ``679`` / ``dpfc`` — registry lookup (v7 numeric ids and baseline
      names both work).
    """
    registry = ALGORITHM_REGISTRY()
    q = query.strip()
    if not q:
        raise ValueError("empty algorithm spec")

    if q.startswith("v7dir:"):
        path = Path(q[len("v7dir:"):]).expanduser()
        if not path.is_absolute():
            path = REPO_ROOT / path
        if not (path / "presolve.py").is_file() or not (path / "dispatch.py").is_file():
            raise ValueError(f"v7 individual dir lacks presolve.py/dispatch.py: {path}")
        return _v7_spec(path, f"v7dir_{path.name}")

    if q.startswith("v7:"):
        ind = q[len("v7:"):]
        if V7_RUN_DIR is None:
            raise ValueError(
                "v7:<id> requires STANDARD_V7_RUN_DIR; alternatively use "
                "v7dir:<path-to-individual>"
            )
        ind_dir = V7_RUN_DIR / "individuals" / ind.zfill(5)
        if not (ind_dir / "presolve.py").is_file():
            raise ValueError(f"unknown v7 individual {ind!r} (no {ind_dir})")
        return _v7_spec(ind_dir, f"v7_{ind}")

    if q.startswith("base:"):
        name = q[len("base:"):]
        if name not in BASELINE_NAMES:
            raise ValueError(f"unknown baseline {name!r}; choose from {BASELINE_NAMES}")
        return registry[name]

    if q in registry:
        return registry[q]
    if q.isdigit():
        return resolve_algorithm(f"v7:{q}")
    raise ValueError(
        f"unknown algorithm {query!r}; registry: {sorted(registry)} "
        "or use v7:<id> / base:<name> / v7dir:<path>"
    )


def prepare_on_view(
    spec: AlgorithmSpec,
    view: InstanceView | RemainingHorizonView,
    *,
    t0: int,
    solver_threads: int = 0,
    output_flag: int = 0,
    max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
) -> PreparedAlgorithm:
    """Run the algorithm's offline step on the sub-problem defined by ``view``.

    ``view`` should normally be a ``RemainingHorizonView`` so that the
    materialized static instance has ``T = periods_remaining``; the returned
    dispatcher then expects period indices relative to ``t0``.
    """
    sub = view.materialize_static_instance()
    if spec.kind == "v7_individual":
        from static.src.evolve_v7.interface import make_dispatcher, run_presolve

        ind_dir = Path(spec.ref)
        presolve_code = (ind_dir / "presolve.py").read_text(encoding="utf-8")
        dispatch_code = (ind_dir / "dispatch.py").read_text(encoding="utf-8")
        res = run_presolve(presolve_code, sub, max_artifact_bytes=max_artifact_bytes)
        if not res.ok:
            raise PrepareError(f"{spec.algo_id} presolve failed at t0={t0}: {res.error}")
        dispatcher = make_dispatcher(dispatch_code, sub, res.artifact)
        info = {
            "artifact_id": res.artifact.id if res.artifact is not None else None,
            "fingerprint": res.fingerprint,
        }
        offline_sec = res.elapsed_sec
    elif spec.kind == "baseline":
        from static.src.base_algorithm.benchmark import prepare_baseline

        start = time.perf_counter()
        try:
            pb = prepare_baseline(
                spec.ref, sub, output_flag=output_flag, threads=solver_threads
            )
        except Exception as exc:
            raise PrepareError(f"{spec.algo_id} prepare failed at t0={t0}: {exc}") from exc
        dispatcher = pb.dispatcher
        info = {
            "solve_sec": pb.offline_solve_sec,
            "build_sec": pb.offline_policy_build_sec,
        }
        offline_sec = time.perf_counter() - start
    else:
        raise ValueError(f"unknown algorithm kind {spec.kind!r}")

    return PreparedAlgorithm(
        spec=spec,
        dispatcher=dispatcher,
        t0=int(t0),
        T_sub=int(sub.T),
        offline_sec=offline_sec,
        info=info,
    )


def as_dynamic_dispatch(prepared: PreparedAlgorithm):
    """Adapt a prepared dispatcher to the dynamic simulator's 6-arg contract.

    The simulator calls ``fn(q, j, S, rng, artifact, period_index)``; the
    algorithm receives the period relative to its prepare time,
    ``t_rel = period_index - prepared.t0`` (clamped below at 0 so a reused
    artifact never sees a negative period). The ``artifact`` argument is
    ignored — v7 artifacts / LP solutions are bound in the dispatcher
    closure at prepare time.
    """

    def dispatch_fn(q, j, S, rng, artifact, period_index):
        t_rel = max(0, int(period_index) - prepared.t0)
        return prepared.dispatcher(q, j, S, rng, t_rel)

    return dispatch_fn
