"""Shared dataclasses for evolve_v4."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Artifact:
    """Single bounded-channel information object produced by presolve."""

    id: str
    description: str
    form: str
    data: Any


@dataclass
class PresolveRunResult:
    """Result of running a presolve function on one instance."""

    ok: bool
    artifact: Artifact | None
    elapsed_sec: float
    error: str | None = None
    fingerprint: dict[str, Any] = field(default_factory=dict)


@dataclass
class PairEvalResult:
    """Aggregated evaluation for a presolve/dispatch pair."""

    presolve_code: str
    dispatch_code: str
    name: str
    cost_real: float
    n_arrivals: int
    n_split_orders: int
    n_fictitious_units: int
    avg_boxes_per_order: float
    cost_empty: float | None = None
    cost_random: float | None = None
    cost_shuffled: float | None = None
    cost_simple: float | None = None
    ig_empty: float | None = None
    ig_random: float | None = None
    ig_shuffled: float | None = None
    ig_simple: float | None = None
    usage_passed: bool | None = None
    regret: float | None = None
    # Wall-time metrics for multi-objective selection: mean dispatch seconds
    # per (instance, seed) simulation run, and mean presolve seconds per
    # instance (first compute; cache hits reuse the stored value). None for
    # results produced before these metrics existed (backfilled lazily).
    dispatch_time_sec: float | None = None
    presolve_time_sec: float | None = None
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def fitness(self) -> float:
        return -self.cost_real


@dataclass
class PairIndividual:
    """One bounded-channel individual."""

    id: int
    presolve_code: str
    dispatch_code: str
    result: PairEvalResult | None = None
    generation: int = 0
    parent_ids: tuple[int, ...] = ()
    origin: str = "init"
    dispatch_attempt: int = 0
    human_tags: list[dict[str, Any]] = field(default_factory=list)
    consistency_tags: list[dict[str, Any]] = field(default_factory=list)
    review_metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def fitness(self) -> float:
        if self.result is None:
            return float("-inf")
        return self.result.fitness

    @property
    def code_key(self) -> tuple[str, str]:
        return (self.presolve_code, self.dispatch_code)
