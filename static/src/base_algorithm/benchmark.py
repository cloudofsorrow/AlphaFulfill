"""Stable adapters used by cross-policy benchmarks.

The public contract intentionally stays small: ``prepare_baseline`` performs
all offline work and returns a period-aware dispatcher.  Benchmark scripts can
therefore time offline construction separately from online dispatch without
knowing the internals of Jasin--Sinha, Ma, or Amil.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable

import numpy as np

from static.src.base_algorithm.amil_makhdoumi_wei import (
    make_amil_policy,
    solve_method_lp,
)
from static.src.base_algorithm.jasin_sinha.dlp import solve_dlp
from static.src.base_algorithm.jasin_sinha.policies import (
    make_dpfc,
    make_ipfc,
    make_myopic,
)
from static.src.base_algorithm.ma import (
    make_repository_myopic_policy,
    make_rounding_policy,
)
from static.src.base_algorithm.zhao_wang_xin import (
    make_zhao_myopic_pair_policy,
    make_zhao_myopic_policy,
)


PeriodDispatcher = Callable[
    [int, int, np.ndarray, np.random.Generator, int], dict[int, int]
]


@dataclass(frozen=True)
class PreparedBaseline:
    """A baseline after every instance-dependent offline step is complete."""

    name: str
    dispatcher: PeriodDispatcher
    offline_solve_sec: float = 0.0
    offline_policy_build_sec: float = 0.0


PAPER_PANEL_NAMES = (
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
LEGACY_BASELINE_NAMES = ("jasin", "ma", "amil")
BASELINE_NAMES = LEGACY_BASELINE_NAMES + PAPER_PANEL_NAMES


def prepare_baseline(
    name: str,
    inst,
    *,
    amil_nu: float = 0.0,
    output_flag: int = 0,
    threads: int = 0,
) -> PreparedBaseline:
    """Solve the baseline LP and construct its online policy.

    Everything in this function is offline time.  Returned dispatchers all use
    ``(q, j, S, rng, t)``; Jasin's stationary DPFC adapter simply ignores ``t``.
    """
    key = name.lower().replace("-", "_")
    solve_sec = 0.0
    build_sec = 0.0

    if key in {"myopic_js", "myopic_ma"}:
        start = time.perf_counter()
        policy = make_myopic(inst) if key == "myopic_js" else make_repository_myopic_policy(inst)
        build_sec = time.perf_counter() - start

        def dispatch(q, j, S, rng, t):
            return policy(q, j, S, rng, t) if key == "myopic_ma" else policy(q, j, S, rng)

    elif key in {"zhao_myopic", "zhao_myopic_pair"}:
        start = time.perf_counter()
        policy = (
            make_zhao_myopic_policy(inst)
            if key == "zhao_myopic"
            else make_zhao_myopic_pair_policy(inst)
        )
        build_sec = time.perf_counter() - start

        def dispatch(q, j, S, rng, t):
            return policy(q, j, S, rng)

    elif key in {"jasin", "dpfc", "independent", "dilate", "forceopen", "ma"}:
        start = time.perf_counter()
        solution = solve_dlp(inst, output_flag=output_flag, threads=threads)
        solve_sec = time.perf_counter() - start

        start = time.perf_counter()
        if key in {"jasin", "dpfc"}:
            policy = make_dpfc(solution)
        elif key == "independent":
            policy = make_ipfc(solution)
        elif key in {"ma", "dilate"}:
            policy = make_rounding_policy(solution, "dilate")
        else:
            policy = make_rounding_policy(solution, "forceopen")
        build_sec = time.perf_counter() - start

        def dispatch(q, j, S, rng, t):
            if key in {"jasin", "dpfc", "independent"}:
                return policy(q, j, S, rng)
            return policy(q, j, S, rng, t)

    elif key == "amil" or key.startswith("amil_nu_"):
        nu_by_name = {
            "amil_nu_0": 0.0,
            "amil_nu_001": 0.01,
            "amil_nu_01": 0.1,
            "amil_nu_1": 1.0,
        }
        nu = nu_by_name.get(key, amil_nu)
        start = time.perf_counter()
        solution = solve_method_lp(inst, output_flag=output_flag, threads=threads)
        solve_sec = time.perf_counter() - start
        start = time.perf_counter()
        policy = make_amil_policy(solution, conservative_prob=nu)
        build_sec = time.perf_counter() - start

        def dispatch(q, j, S, rng, t):
            return policy(q, j, S, rng, t)

    else:
        raise ValueError(f"unknown baseline {name!r}; choose from {BASELINE_NAMES}")

    return PreparedBaseline(
        name=key,
        dispatcher=dispatch,
        offline_solve_sec=solve_sec,
        offline_policy_build_sec=build_sec,
    )
