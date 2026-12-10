#!/usr/bin/env python3
"""Replay v7 survivor selection to reconstruct the end-of-generation population.

The run only records the *final* population ids (summary.json "population")
and per-generation aggregate stats ("generation_stats").  This script replays
the deterministic selection logic from
``static/src/evolve_v7/eoh/evolution.py``:

- ``_select_survivors``: protect top-``elite_size`` of the previous
  population, then fill up to ``pop_size`` by global fitness
  (``fitness = -cost_real``), deduped by ``(presolve_code, dispatch_code)``.
- ``_enforce_presolve_diversity``: per-presolve-digest cap of
  ``pop_size // min_presolve_methods``, global best always kept.
- diversity-supplement bundles (origin ``diversity_supplement_r*``) are added
  after enforcement, then dedupe + ``pop_size`` cap.

Validation: replayed per-generation population size / cost_min are compared
with ``summary.json["generation_stats"]``, and the last generation is
compared with the recorded final population ids.

Usage:
    .venv/bin/python static/scripts/evolve_survivors_replay.py <run_dir> [--json out.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ARTIFACT_ID_RE = re.compile(r"Artifact\s*\(\s*id\s*=\s*[\"']([^\"']+)[\"']")


@dataclass
class Ind:
    ind_id: int
    origin: str
    generation: int
    parent_ids: list[int] = field(default_factory=list)
    presolve_code: str = ""
    dispatch_code: str = ""
    cost: float = math.inf
    error: bool = False

    @property
    def fitness(self) -> float:
        return -self.cost

    @property
    def code_key(self) -> tuple[str, str]:
        return (self.presolve_code, self.dispatch_code)

    @property
    def presolve_digest(self) -> str:
        return hashlib.sha256(self.presolve_code.strip().encode()).hexdigest()[:16]

    @property
    def artifact_id(self) -> str:
        m = ARTIFACT_ID_RE.search(self.presolve_code)
        return m.group(1) if m else "?"


def load_individuals(run_dir: Path) -> dict[int, Ind]:
    out: dict[int, Ind] = {}
    for sub in sorted((run_dir / "individuals").iterdir()):
        result_path = sub / "result.json"
        if not result_path.is_file():
            continue
        meta = json.loads(result_path.read_text(encoding="utf-8"))
        result = meta.get("result") or {}
        cost = result.get("cost_real")
        cost = float(cost) if isinstance(cost, (int, float)) else math.inf
        ind = Ind(
            ind_id=meta["id"],
            origin=meta.get("origin", "?"),
            generation=meta.get("generation") or 0,
            parent_ids=list(meta.get("parent_ids") or []),
            cost=cost,
            error=bool(result.get("error")) or not math.isfinite(cost),
        )
        for fname, attr in (("presolve.py", "presolve_code"), ("dispatch.py", "dispatch_code")):
            p = sub / fname
            if p.is_file():
                setattr(ind, attr, p.read_text(encoding="utf-8"))
        out[ind.ind_id] = ind
    return out


def dedupe_sort(inds: list[Ind]) -> list[Ind]:
    """sort_population + dedupe by code_key (fitness desc, id asc tie-break)."""
    seen: set[tuple[str, str]] = set()
    out: list[Ind] = []
    for ind in sorted(inds, key=lambda i: (-i.fitness, i.ind_id)):
        if ind.code_key in seen:
            continue
        seen.add(ind.code_key)
        out.append(ind)
    return out


def select_survivors(previous: list[Ind], offspring: list[Ind], pop_size: int, elite_size: int) -> list[Ind]:
    # Mirror the engine: non-viable individuals (non-finite cost) never fill
    # population slots, unless no viable individual exists at all.
    viable_previous = [i for i in previous if math.isfinite(i.cost)]
    viable_offspring = [i for i in offspring if math.isfinite(i.cost)]
    if viable_previous or viable_offspring:
        previous, offspring = viable_previous, viable_offspring
    old_ranked = dedupe_sort(previous)
    protected = old_ranked[: min(elite_size, pop_size)]
    ranked_pool = dedupe_sort([*previous, *offspring])
    survivors = list(protected)
    seen = {i.code_key for i in survivors}
    for ind in ranked_pool:
        if ind.code_key in seen:
            continue
        survivors.append(ind)
        seen.add(ind.code_key)
        if len(survivors) >= pop_size:
            break
    return sorted(survivors, key=lambda i: (-i.fitness, i.ind_id))


def enforce_diversity(population: list[Ind], pop_size: int, min_methods: int) -> list[Ind]:
    if min_methods <= 0 or not population:
        return list(population)
    cap = max(1, pop_size // min_methods)
    groups: dict[str, list[Ind]] = {}
    for ind in population:
        groups.setdefault(ind.presolve_digest, []).append(ind)
    best = min(population, key=lambda i: (i.cost, i.ind_id))
    best_digest = best.presolve_digest
    result: list[Ind] = []
    for digest, inds in groups.items():
        inds = sorted(inds, key=lambda i: (-i.fitness, i.ind_id))
        if digest == best_digest:
            kept = [inds[0]]
            kept.extend(inds[1:cap])
        else:
            kept = inds[:cap]
        result.extend(kept)
    return dedupe_sort(result)


def pool_entrants(run_dir: Path, inds: dict[int, Ind]) -> tuple[set[int], set[int]]:
    """Which evaluated individuals actually entered the selection pool.

    The engine evaluates a whole dispatch-adaptation batch per presolve but
    only the best-cost attempt is returned as the pool entrant
    (``_adapt_dispatch_for_presolve``); non-learnable presolves are kept with
    cost=inf and never fill population slots.  ``presolve_history.json``
    records every attempt's individual id, cost and the learnable verdict,
    which lets us reconstruct the entrants exactly.

    Returns (entrants, attempt_ids): entrant individual ids (finite cost,
    learnable or dispatch-only), and the set of all batch-attempt ids.
    """
    ph_path = run_dir / "presolve_history.json"
    history = json.loads(ph_path.read_text(encoding="utf-8")) if ph_path.is_file() else []
    entrants: set[int] = set()
    attempt_ids: set[int] = set()
    for rec in history:
        best_id, best_cost = None, math.inf
        for att in rec.get("attempts") or []:
            aid = att.get("individual_id")
            if aid is None:
                continue
            attempt_ids.add(aid)
            cost = att.get("cost_real")
            if isinstance(cost, (int, float)) and cost < best_cost:
                best_id, best_cost = aid, float(cost)
        if best_id is not None:
            entrants.add(best_id)
    # dispatch-only mutations (and the baseline) are not adaptation attempts;
    # every finite-cost individual outside the attempt sets enters directly.
    for ind in inds.values():
        if ind.ind_id in attempt_ids:
            continue
        if math.isfinite(ind.cost):
            entrants.add(ind.ind_id)
    return entrants, attempt_ids


def replay(run_dir: Path) -> dict:
    inds = load_individuals(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    cfg = summary.get("config") or {}
    pop_size = cfg.get("population_size") or cfg.get("pop_size") or 12
    elite_size = cfg.get("elite_size", 2)
    min_methods = cfg.get("min_presolve_methods", 0)
    max_iters = cfg.get("max_iterations") or cfg.get("max_iters") or 5
    entrants, _ = pool_entrants(run_dir, inds)

    def pool(generation: int, *origin_prefixes: str) -> list[Ind]:
        return [
            i
            for i in inds.values()
            if i.generation == generation
            and i.ind_id in entrants
            and (not origin_prefixes or i.origin.startswith(origin_prefixes))
        ]

    # gen0: baseline + best adaptation per learnable init presolve bundle.
    pop: list[Ind] = pool(0, "baseline", "init_presolve")
    pop = enforce_diversity(dedupe_sort(pop), pop_size, min_methods)
    supplements = pool(0, "diversity_supplement")
    if supplements:
        pop = dedupe_sort([*pop, *supplements])[:pop_size]

    generations: list[list[int]] = [[i.ind_id for i in pop]]
    max_gen = max(i.generation for i in inds.values())
    for g in range(1, min(max_iters, max_gen) + 1):
        # any origin may enter the offspring pool (incl. human_tag_* in
        # human-in-the-loop runs); diversity supplements are added separately.
        offspring = [
            i for i in inds.values()
            if i.generation == g and i.ind_id in entrants
            and not i.origin.startswith("diversity_supplement")
        ]
        supplements_g = pool(g, "diversity_supplement")
        pop = select_survivors(pop, offspring, pop_size, elite_size)
        pop = enforce_diversity(pop, pop_size, min_methods)
        if supplements_g:
            pop = dedupe_sort([*pop, *supplements_g])[:pop_size]
        generations.append([i.ind_id for i in pop])

    # --- validation against recorded stats ---
    stats = summary.get("generation_stats") or []
    checks = []
    for g, pop_ids in enumerate(generations):
        pop_inds = [inds[i] for i in pop_ids]
        cost_min = min((i.cost for i in pop_inds), default=math.inf)
        rec = stats[g] if g < len(stats) else {}
        checks.append(
            {
                "generation": g,
                "pop_ids": pop_ids,
                "pop_size": len(pop_ids),
                "recorded_pop_size": rec.get("population_size"),
                "cost_min": cost_min,
                "recorded_cost_min": rec.get("cost_min"),
                "size_match": rec.get("population_size") == len(pop_ids),
                "cost_min_match": (
                    rec.get("cost_min") is not None
                    and math.isfinite(cost_min)
                    and abs(rec["cost_min"] - cost_min) < 1e-6
                ),
            }
        )
    recorded_final = [p.get("id") for p in (summary.get("population") or [])]
    final_match = sorted(recorded_final) == sorted(generations[-1])
    return {
        "run": run_dir.name,
        "generations": generations,
        "checks": checks,
        "recorded_final_population": sorted(recorded_final),
        "final_match": final_match,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    out = replay(args.run_dir)
    for chk in out["checks"]:
        flag = "OK " if (chk["size_match"] and chk["cost_min_match"]) else "MISMATCH"
        print(
            f"gen{chk['generation']}: pop={chk['pop_size']} (recorded {chk['recorded_pop_size']}) "
            f"cost_min={chk['cost_min']:,.2f} (recorded {chk['recorded_cost_min'] or float('nan'):,.2f}) [{flag}]"
        )
        print(f"  ids={chk['pop_ids']}")
    print(f"final population matches summary.json: {out['final_match']}")
    if args.json:
        args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0 if out["final_match"] else 1


if __name__ == "__main__":
    sys.exit(main())
