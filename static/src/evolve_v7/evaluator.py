"""Pair evaluation with bounded-channel counterfactual tests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from experiment_store import append_jsonl

from static.src.evolve_v7.artifacts import (
    DEFAULT_MAX_ARTIFACT_BYTES,
    randomize_artifact,
)
from static.src.evolve_v7.interface import run_presolve, simulate_with_artifact
from static.src.evolve_v7.types import Artifact, PairEvalResult, PresolveRunResult
from static.src.scenarios.jasin_sinha import Instance, make_instance
from static.src.utils.process_timeout import with_process_timeout


INTERFACE_VERSION = "v7-bounded-channel-t-guided-1"


class PresolveCache:
    """Small disk-backed cache for presolve outputs."""

    def __init__(self, cache_dir: Path | str | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.memory: dict[tuple[str, str], PresolveRunResult] = {}
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_or_compute(
        self,
        presolve_code: str,
        inst: Instance,
        *,
        max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
    ) -> PresolveRunResult:
        key = (code_digest(presolve_code), instance_fingerprint(inst))
        if key in self.memory:
            return self.memory[key]

        path = self._path_for(key)
        if path is not None and path.exists():
            try:
                with open(path, "rb") as f:
                    result = pickle.load(f)
                self.memory[key] = result
                return result
            except (EOFError, OSError, pickle.PickleError):
                # A stale/corrupt cache file is recomputed below.
                pass

        result = run_presolve(
            presolve_code,
            inst,
            max_artifact_bytes=max_artifact_bytes,
        )
        self.memory[key] = result
        if path is not None:
            tmp_path = path.with_name(
                f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            try:
                with open(tmp_path, "wb") as f:
                    pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(tmp_path, path)
            finally:
                if tmp_path.exists():
                    tmp_path.unlink()
        return result

    def _path_for(self, key: tuple[str, str]) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"{key[0]}__{sanitize_id(key[1])}.pkl"


def code_digest(code: str) -> str:
    payload = f"{INTERFACE_VERSION}\n{code.strip()}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def instance_fingerprint(inst: Instance) -> str:
    digest = hashlib.sha256()
    digest.update(repr((inst.n_regions, inst.n_facilities, inst.n_items,
                        inst.n_order_types, inst.T, inst.lam0, inst.order_types)).encode())
    for name in ("lam", "S", "c", "b", "d", "region_pop"):
        array = np.ascontiguousarray(getattr(inst, name))
        digest.update(str(array.dtype).encode())
        digest.update(repr(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def instance_id(inst: Instance) -> str:
    for key in ("name", "instance_id", "seed"):
        if key in inst.meta:
            return str(inst.meta[key])
    shape = (inst.n_regions, inst.n_facilities, inst.n_items, inst.n_order_types, inst.T)
    return hashlib.sha256(repr(shape).encode("utf-8")).hexdigest()[:12]


def sanitize_id(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value)[:80]


def _pair_timeout_result(
    presolve_code: str,
    dispatch_code: str,
    instances: list[Instance],
    seeds: list[int],
    *,
    name: str = "v4_pair",
    cache: PresolveCache | None = None,
    max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
    run_counterfactuals: bool = True,
    usage_gate: bool = False,
    abs_usage_tol: float = 0.0,
    rel_usage_tol: float = 0.002,
    dlp_costs: dict[int, float] | None = None,
    timeout_seconds: float | None = None,
    trace_path: Path | None = None,
    timeout_error: TimeoutError,
) -> PairEvalResult:
    del instances, seeds, cache, max_artifact_bytes, run_counterfactuals
    del usage_gate, abs_usage_tol, rel_usage_tol, dlp_costs, timeout_seconds
    if trace_path:
        append_jsonl(trace_path, {"type": "timeout", "error": str(timeout_error)})
    return _failed_result(presolve_code, dispatch_code, name, str(timeout_error))


@with_process_timeout(timeout_param="timeout_seconds", on_timeout=_pair_timeout_result)
def evaluate_pair(
    presolve_code: str,
    dispatch_code: str,
    instances: list[Instance],
    seeds: list[int],
    *,
    name: str = "v4_pair",
    cache: PresolveCache | None = None,
    max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
    run_counterfactuals: bool = True,
    usage_gate: bool = False,
    abs_usage_tol: float = 0.0,
    rel_usage_tol: float = 0.002,
    dlp_costs: dict[int, float] | None = None,
    timeout_seconds: float | None = None,
    trace_path: Path | None = None,
) -> PairEvalResult:
    """Evaluate a pair, optionally enforcing one hard wall-clock timeout."""
    del timeout_seconds  # Consumed by the process-timeout decorator.
    if not instances:
        return _failed_result(presolve_code, dispatch_code, name, "no evaluation instances")
    if not seeds:
        return _failed_result(presolve_code, dispatch_code, name, "no evaluation seeds")
    def trace(kind, **record):
        if trace_path:
            append_jsonl(trace_path, {"type": kind, **record})

    trace("evaluation_started", seeds=seeds, instances=[instance_id(i) for i in instances],
          counterfactuals=run_counterfactuals)
    cache = cache or PresolveCache()
    dlp_costs = dlp_costs or {}

    real_costs: list[float] = []
    random_costs: list[float] = []
    shuffled_costs: list[float] = []
    warnings: list[str] = []
    total_arrivals = 0
    total_split = 0
    total_fict = 0
    total_boxes = 0

    presolve_results: list[PresolveRunResult] = []
    for inst in instances:
        result = cache.get_or_compute(
            presolve_code,
            inst,
            max_artifact_bytes=max_artifact_bytes,
        )
        trace("presolve", instance=instance_id(inst), ok=result.ok, elapsed_sec=result.elapsed_sec, error=result.error)
        if not result.ok:
            return _failed_result(
                presolve_code,
                dispatch_code,
                name,
                f"presolve failed on {instance_id(inst)}: {result.error}",
            )
        presolve_results.append(result)
    # Mean presolve wall time per instance; for cache hits this is the
    # recorded first-compute time, i.e. how expensive the presolve is.
    presolve_time_sec = float(np.mean([r.elapsed_sec for r in presolve_results]))

    dispatch_time_total = 0.0
    for inst_idx, inst in enumerate(instances):
        artifact = presolve_results[inst_idx].artifact
        shuffled_artifact = _choose_shuffled_artifact(presolve_results, inst_idx)
        for seed in seeds:
            try:
                t0 = time.perf_counter()
                real_res = simulate_with_artifact(
                    dispatch_code,
                    inst,
                    artifact,
                    seed=seed,
                    policy_name=f"{name}_real",
                )
                elapsed = time.perf_counter() - t0
                dispatch_time_total += elapsed
                trace("simulation", instance=instance_id(inst), seed=seed, variant="real",
                      cost=float(real_res.total_cost), elapsed_sec=elapsed,
                      n_arrivals=int(real_res.n_arrivals), n_units=int(real_res.n_units),
                      n_boxes=int(real_res.n_boxes), n_split_orders=int(real_res.n_split_orders),
                      n_fictitious_units=int(real_res.n_fictitious_units))
            except Exception as exc:
                trace("simulation_failed", instance=instance_id(inst), seed=seed, variant="real", error=str(exc))
                return _failed_result(presolve_code, dispatch_code, name, f"dispatch failed: {exc}")

            real_costs.append(real_res.total_cost)
            total_arrivals += real_res.n_arrivals
            total_split += real_res.n_split_orders
            total_fict += real_res.n_fictitious_units
            total_boxes += real_res.n_boxes

            if not run_counterfactuals:
                continue

            try:
                random_costs.append(
                    simulate_with_artifact(
                        dispatch_code,
                        inst,
                        randomize_artifact(artifact, np.random.default_rng(seed + 17)),
                        seed=seed,
                        policy_name=f"{name}_random",
                    ).total_cost
                )
                shuffled_costs.append(
                    simulate_with_artifact(
                        dispatch_code,
                        inst,
                        shuffled_artifact,
                        seed=seed,
                        policy_name=f"{name}_shuffled",
                    ).total_cost
                )
                trace("counterfactuals", instance=instance_id(inst), seed=seed,
                      cost_random=float(random_costs[-1]), cost_shuffled=float(shuffled_costs[-1]))
            except Exception as exc:
                trace("simulation_failed", instance=instance_id(inst), seed=seed, variant="counterfactual", error=str(exc))
                return _failed_result(
                    presolve_code,
                    dispatch_code,
                    name,
                    f"counterfactual dispatch failed: {exc}",
                )

    cost_real = float(np.mean(real_costs)) if real_costs else float("inf")
    n_runs = max(len(instances) * len(seeds), 1)
    result = PairEvalResult(
        presolve_code=presolve_code,
        dispatch_code=dispatch_code,
        name=name,
        cost_real=cost_real,
        n_arrivals=total_arrivals // n_runs,
        n_split_orders=total_split // n_runs,
        n_fictitious_units=total_fict // n_runs,
        avg_boxes_per_order=total_boxes / max(total_arrivals, 1),
        dispatch_time_sec=dispatch_time_total / n_runs,
        presolve_time_sec=presolve_time_sec,
        warnings=warnings,
    )

    if dlp_costs:
        ratios = []
        for idx, cost in enumerate(_mean_by_instance(real_costs, len(seeds))):
            dlp = dlp_costs.get(idx)
            if dlp and dlp > 0:
                ratios.append(cost / dlp)
        result.regret = float(np.mean(ratios)) if ratios else None

    if run_counterfactuals:
        _attach_counterfactuals(
            result,
            random_costs=random_costs,
            shuffled_costs=shuffled_costs,
            usage_gate=usage_gate,
            abs_usage_tol=abs_usage_tol,
            rel_usage_tol=rel_usage_tol,
        )
    trace("evaluation_completed", cost_real=result.cost_real, error=result.error)
    return result


def _choose_shuffled_artifact(results: list[PresolveRunResult], idx: int) -> Artifact | None:
    if len(results) <= 1:
        return randomize_artifact(results[idx].artifact, np.random.default_rng(idx + 1009))
    return results[(idx + 1) % len(results)].artifact


def _attach_counterfactuals(
    result: PairEvalResult,
    *,
    random_costs: list[float],
    shuffled_costs: list[float],
    usage_gate: bool,
    abs_usage_tol: float,
    rel_usage_tol: float,
) -> None:
    result.cost_random = float(np.mean(random_costs)) if random_costs else None
    result.cost_shuffled = float(np.mean(shuffled_costs)) if shuffled_costs else None

    result.ig_random = _diff(result.cost_random, result.cost_real)
    result.ig_shuffled = _diff(result.cost_shuffled, result.cost_real)

    tol = max(abs_usage_tol, rel_usage_tol * max(result.cost_real, 1.0))
    # Usage is measured by the two strict counterfactuals only: the real
    # artifact must beat shape-preserving noise (random) and instance-mismatched
    # artifacts (shuffled), which measures genuine information value.
    checks = [
        result.cost_random is None or result.cost_random > result.cost_real + tol,
        result.cost_shuffled is None or result.cost_shuffled > result.cost_real + tol,
    ]
    result.usage_passed = all(checks)
    if usage_gate and not result.usage_passed:
        result.warnings.append(
            "usage gate failed: real artifact did not beat random and/or shuffled counterfactuals"
        )
        result.cost_real = float("inf")


def _diff(value: float | None, base: float) -> float | None:
    return None if value is None else value - base


def _mean_by_instance(costs: list[float], n_seeds: int) -> list[float]:
    if n_seeds <= 0:
        return []
    return [
        float(np.mean(costs[i : i + n_seeds]))
        for i in range(0, len(costs), n_seeds)
    ]


def _failed_result(
    presolve_code: str,
    dispatch_code: str,
    name: str,
    message: str,
) -> PairEvalResult:
    return PairEvalResult(
        presolve_code=presolve_code,
        dispatch_code=dispatch_code,
        name=name,
        cost_real=float("inf"),
        n_arrivals=0,
        n_split_orders=0,
        n_fictitious_units=0,
        avg_boxes_per_order=0.0,
        warnings=[message],
        error=message,
    )


def _smoke() -> int:
    from static.src.evolve_v7.baselines import SCORE_DISPATCH, SIMPLE_PRESOLVE

    insts = [
        make_instance(n_regions=4, n_facilities=3, n_items=6, theta=5, seed=3001),
        make_instance(n_regions=4, n_facilities=3, n_items=6, theta=5, seed=3002),
    ]
    result = evaluate_pair(
        SIMPLE_PRESOLVE,
        SCORE_DISPATCH,
        insts,
        seeds=[101],
        name="smoke",
        run_counterfactuals=True,
    )
    print(json.dumps(asdict(result), indent=2, default=str))
    if not np.isfinite(result.cost_real):
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="v4 evaluator utilities")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        return _smoke()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
