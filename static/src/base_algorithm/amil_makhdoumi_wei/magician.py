"""Alaei gamma-conservative magician schedule used by the Amil policy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MagicianSchedule:
    """Compressed threshold representation of a magician's decisions."""

    threshold: np.ndarray
    boundary_probability: np.ndarray

    def probability(self, t: int, consumed: int) -> float:
        theta = int(self.threshold[t])
        if consumed < theta:
            return 1.0
        if consumed == theta:
            return float(self.boundary_probability[t])
        return 0.0


def build_schedule(
    horizon: int,
    capacity: int,
    break_probability: float,
    gamma: float,
) -> MagicianSchedule:
    """Build the exact CDF-threshold recurrence in compressed form.

    The recurrence is the CDF threshold construction in the authors' public
    ``magician_problem.py``, represented as a probability mass function and
    truncated at the resource capacity.  Only the threshold and its randomized
    boundary are stored: values below it are one and values above it are zero.
    This avoids an otherwise prohibitive ``horizon * capacity`` result table.
    """
    if horizon < 0 or capacity < 0:
        raise ValueError("horizon and capacity must be non-negative")
    mu = float(np.clip(break_probability, 0.0, 1.0))
    gamma = float(np.clip(gamma, 0.0, 1.0))
    thresholds = np.zeros(horizon, dtype=np.int32)
    boundaries = np.zeros(horizon, dtype=np.float64)
    dist = np.zeros(capacity + 1, dtype=float)
    dist[0] = 1.0

    for t in range(horizon):
        cdf = np.cumsum(dist)
        theta = int(np.searchsorted(cdf, gamma, side="left"))
        theta = min(theta, capacity)
        thresholds[t] = theta
        mass = dist[theta]
        below = cdf[theta - 1] if theta > 0 else 0.0
        if mass > 1e-15:
            boundaries[t] = float(np.clip((gamma - below) / mass, 0.0, 1.0))

        opened_and_broken = np.zeros_like(dist)
        opened_and_broken[:theta] = dist[:theta] * mu
        opened_and_broken[theta] = dist[theta] * boundaries[t] * mu
        next_dist = dist - opened_and_broken
        next_dist[1:] += opened_and_broken[:-1]
        # The threshold rule should prevent a break beyond capacity. Retain any
        # numerical residue at capacity rather than dropping probability mass.
        next_dist[-1] += opened_and_broken[-1]
        dist = next_dist

    return MagicianSchedule(thresholds, boundaries)


def opening_probabilities(
    horizon: int,
    capacity: int,
    break_probability: float,
    gamma: float,
) -> np.ndarray:
    """Materialize ``p[t,w]``; intended for inspection and small tests only."""
    schedule = build_schedule(horizon, capacity, break_probability, gamma)
    table = np.zeros((horizon, capacity + 1), dtype=float)
    for t in range(horizon):
        theta = int(schedule.threshold[t])
        table[t, :theta] = 1.0
        table[t, theta] = schedule.boundary_probability[t]
    return table
