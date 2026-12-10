"""Online method-sampling and Magician policy from Amil et al."""

from __future__ import annotations

from typing import Callable

import numpy as np

from static.src.base_algorithm.amil_makhdoumi_wei.magician import (
    MagicianSchedule,
    build_schedule,
)
from static.src.base_algorithm.amil_makhdoumi_wei.method_lp import MethodLPSolution


TimedDispatcher = Callable[
    [int, int, np.ndarray, np.random.Generator, int], dict[int, int]
]


def make_amil_policy(
    sol: MethodLPSolution,
    *,
    conservative_prob: float = 0.0,
    force_open_last_period: bool = True,
) -> TimedDispatcher:
    """Build Algorithm 1 + Algorithm 2 from Amil, Makhdoumi & Wei.

    ``conservative_prob`` is the authors' experimental :math:`nu` in
    ``gamma_ki = 1 - nu/sqrt(S_ki + 3)``.  The default is 0, the best setting
    in the paper's i.i.d. numerical experiments. Pass 1 explicitly to recover
    the theoretical conservative guarantee. ``force_open_last_period`` matches
    the public code.

    The returned dispatcher must be simulated with ``pass_period=True``.
    """
    inst = sol.instance
    if not 0.0 <= conservative_prob <= 1.0:
        raise ValueError("conservative_prob (nu) must be in [0, 1]")
    schedules: dict[tuple[int, int], MagicianSchedule] = {}
    initial = inst.S.copy()
    if conservative_prob > 0:
        for k in range(1, inst.n_facilities):
            for i in range(inst.n_items):
                if not np.isfinite(initial[k, i]) or initial[k, i] <= 0:
                    continue
                cap = int(initial[k, i])
                gamma = 1.0 - conservative_prob / np.sqrt(cap + 3.0)
                schedules[k, i] = build_schedule(
                    inst.T, cap, sol.resource_probabilities[k, i], gamma
                )

    def dispatch(
        q: int,
        j: int,
        S: np.ndarray,
        rng: np.random.Generator,
        t: int,
    ) -> dict[int, int]:
        probs = sol.probabilities[q, j]
        method_index = int(rng.choice(len(probs), p=probs))
        selected = dict(sol.methods[q][method_index])
        out = {i: 0 for i in inst.order_types[q]}

        for i, k in selected.items():
            if S[k, i] <= 0:
                continue
            if conservative_prob == 0 or (force_open_last_period and t == inst.T - 1):
                opened = True
            else:
                consumed = int(round(initial[k, i] - S[k, i]))
                schedule = schedules[k, i]
                probability = schedule.probability(
                    min(max(t, 0), inst.T - 1), consumed
                )
                opened = bool(rng.random() < probability)
            if opened:
                out[i] = k
        return out

    return dispatch
