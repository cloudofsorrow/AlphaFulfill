"""Population helpers for v4."""

from __future__ import annotations

import numpy as np

from static.src.evolve_v7.types import PairIndividual


class IdFactory:
    """Monotonic id generator."""

    def __init__(self) -> None:
        self._next = 0

    def next(self) -> int:
        self._next += 1
        return self._next


def sort_population(population: list[PairIndividual]) -> None:
    population.sort(key=lambda ind: ind.fitness, reverse=True)


def dedupe_population(population: list[PairIndividual]) -> list[PairIndividual]:
    seen: set[tuple[str, str]] = set()
    out: list[PairIndividual] = []
    for ind in sorted(population, key=lambda x: x.fitness, reverse=True):
        if ind.code_key in seen:
            continue
        seen.add(ind.code_key)
        out.append(ind)
    return out


def tournament_select(population: list[PairIndividual], size: int = 3) -> PairIndividual:
    if not population:
        raise ValueError("Cannot select from an empty population")
    idxs = np.random.choice(len(population), size=min(size, len(population)), replace=False)
    return max((population[int(i)] for i in idxs), key=lambda ind: ind.fitness)

