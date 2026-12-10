"""Pair evaluation with epoch-based presolve and counterfactual tests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from src.base_algorithm.jasin_sinha.simulator import SimResult, simulate_epoch
from src.evolve_2sevolve.artifacts import (
    DEFAULT_MAX_ARTIFACT_BYTES,
    randomize_artifact,
    simplify_artifact,
)
from src.evolve_2sevolve.interface import (
    make_dynamic_dispatcher_with_artifacts,
    normalize_assignment,
    run_presolve,
)
from src.evolve_2sevolve.types import Artifact, PairEvalResult, PresolveRunResult
from src.scenarios.dynamic_instance import (
    DynamicInstance,
    make_step_change_instance,
)
from src.utils.process_timeout import with_process_timeout


INTERFACE_VERSION = "2sevolve-dynamic-1"


def dynamic_instance_id(dyn_inst: DynamicInstance) -> str:
    """Stable identifier for a dynamic instance."""
    initial = dyn_inst.initial
    for key in ("name", "instance_id", "seed"):
        if key in initial.meta:
            base = str(initial.meta[key])
            break
    else:
        shape = (initial.n_regions, initial.n_facilities, initial.n_items, initial.n_order_types, initial.T)
        base = hashlib.sha256(repr(shape).encode("utf-8")).hexdigest()[:12]

    change_digest = hashlib.sha256(
        repr(
            (
                _stable_repr(dyn_inst.change_periods),
                _stable_repr(dyn_inst.city_scale),
                _stable_repr(dyn_inst.mix_shift),
            )
        ).encode("utf-8")
    ).hexdigest()[:12]
    return f"{base}_{change_digest}"


def _stable_repr(value: Any) -> str:
    if isinstance(value, np.ndarray):
        return f"ndarray{value.shape}:{hashlib.sha256(value.tobytes()).hexdigest()[:16]}"
    return repr(value)


class DynamicPresolveCache:
    """Disk-backed cache for dynamic presolve outputs.

    Keyed by (presolve_code_digest, dynamic_instance_id, epoch_start, seed,
    estimator_version, estimate_window). The seed is included because the
    inventory state at an epoch boundary depends on the random arrival
    sequence realized up to that point; the estimator fingerprint is included
    so artifacts computed with a stale demand estimator are never reused
    after the estimator changes.
    """

    def __init__(self, cache_dir: Path | str | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.memory: dict[tuple[str, str, int, int, str], PresolveRunResult] = {}
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_or_compute(
        self,
        presolve_code: str,
        view: Any,
        epoch_start: int,
        dyn_inst: DynamicInstance,
        seed: int,
        *,
        max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
    ) -> PresolveRunResult:
        estimate_window = getattr(view, "_estimate_window", None)
        estimator = getattr(view, "_estimator", "window")
        prior_strength = getattr(view, "_prior_strength", 50.0)
        estimator_fp = f"est={estimator}:w{estimate_window}:p{prior_strength}"
        key = (
            code_digest(presolve_code),
            dynamic_instance_id(dyn_inst),
            int(epoch_start),
            int(seed),
            estimator_fp,
        )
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
                pass

        result = run_presolve(
            presolve_code,
            view,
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

    def _path_for(self, key: tuple[str, str, int, int, str]) -> Path | None:
        if self.cache_dir is None:
            return None
        digest, inst_id, epoch_start, seed, estimator_fp = key
        safe_inst = sanitize_id(inst_id)
        safe_est = sanitize_id(estimator_fp)
        return self.cache_dir / f"{digest}__{safe_inst}__e{epoch_start}__s{seed}__{safe_est}.pkl"


def code_digest(code: str) -> str:
    payload = f"{INTERFACE_VERSION}\n{code.strip()}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def sanitize_id(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value)[:80]


def _accumulate_epoch(total: SimResult, epoch_result: SimResult) -> None:
    total.total_cost += epoch_result.total_cost
    total.n_arrivals += epoch_result.n_arrivals
    total.n_boxes += epoch_result.n_boxes
    total.n_units += epoch_result.n_units
    total.n_split_orders += epoch_result.n_split_orders
    total.n_fictitious_units += epoch_result.n_fictitious_units
    total.epoch_costs.extend(epoch_result.epoch_costs)


def _evaluate_real(
    dyn_inst: DynamicInstance,
    presolve_code: str,
    dispatch_code: str,
    *,
    epoch: int,
    seed: int,
    cache: DynamicPresolveCache,
    max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
) -> tuple[SimResult, dict[int, Artifact | None], dict[int, np.ndarray]]:
    """Forward pass: compute per-epoch artifacts using current state, then simulate."""
    T = dyn_inst.T
    artifacts: dict[int, Artifact | None] = {}
    recorded_S: dict[int, np.ndarray] = {}
    S = dyn_inst.initial.S.copy()
    observed_arrivals: list[tuple[int, int, int]] = []

    rng = np.random.default_rng(seed)
    n_epochs = (T + epoch - 1) // epoch
    epoch_seeds = [int(rng.integers(0, 2**31)) for _ in range(n_epochs)]

    total = SimResult(
        policy="2sevolve_real",
        total_cost=0.0,
        horizon=T,
        n_arrivals=0,
        n_boxes=0,
        n_units=0,
        n_split_orders=0,
        n_fictitious_units=0,
        final_inventory=S,
        epoch_costs=[],
    )

    dispatch_fn = make_dynamic_dispatcher_with_artifacts(
        dispatch_code, dyn_inst, artifacts, epoch=epoch, observed_arrivals=observed_arrivals
    )

    for k, epoch_start in enumerate(range(0, T, epoch)):
        epoch_end = min(epoch_start + epoch, T)
        # Presolve receives the remaining sub-problem view (contract:
        # inst.T = periods remaining, inst.horizon = full horizon).
        view = dyn_inst.view(epoch_start, S, observed_arrivals).remaining_view()
        presolve_result = cache.get_or_compute(
            presolve_code,
            view,
            epoch_start,
            dyn_inst,
            seed,
            max_artifact_bytes=max_artifact_bytes,
        )
        if not presolve_result.ok:
            raise ValueError(
                f"presolve failed at epoch {epoch_start} "
                f"on {dynamic_instance_id(dyn_inst)}: {presolve_result.error}"
            )
        artifacts[epoch_start] = presolve_result.artifact
        recorded_S[epoch_start] = S.copy()

        epoch_result, S = simulate_epoch(
            dyn_inst,
            dispatch_fn,
            presolve_result.artifact,
            epoch_start=epoch_start,
            epoch_end=epoch_end,
            S_start=S,
            epoch_index=k,
            seed=epoch_seeds[k],
            policy_name=f"2sevolve_real_epoch_{k}",
            observed_arrivals=observed_arrivals,
        )
        _accumulate_epoch(total, epoch_result)

    total.final_inventory = S
    return total, artifacts, recorded_S


def _simulate_with_artifacts(
    dyn_inst: DynamicInstance,
    dispatch_code: str,
    artifacts: dict[int, Artifact | None],
    *,
    epoch: int,
    seed: int,
    policy_name: str,
) -> SimResult:
    """Simulate a full trajectory using a fixed per-epoch artifact mapping."""
    observed_arrivals: list[tuple[int, int, int]] = []
    dispatch_fn = make_dynamic_dispatcher_with_artifacts(
        dispatch_code, dyn_inst, artifacts, epoch=epoch, observed_arrivals=observed_arrivals
    )

    T = dyn_inst.T
    rng = np.random.default_rng(seed)
    n_epochs = (T + epoch - 1) // epoch
    epoch_seeds = [int(rng.integers(0, 2**31)) for _ in range(n_epochs)]

    total = SimResult(
        policy=policy_name,
        total_cost=0.0,
        horizon=T,
        n_arrivals=0,
        n_boxes=0,
        n_units=0,
        n_split_orders=0,
        n_fictitious_units=0,
        final_inventory=dyn_inst.initial.S.copy(),
        epoch_costs=[],
    )
    S = dyn_inst.initial.S.copy()

    for k, epoch_start in enumerate(range(0, T, epoch)):
        epoch_end = min(epoch_start + epoch, T)
        artifact = artifacts.get(epoch_start)
        epoch_result, S = simulate_epoch(
            dyn_inst,
            dispatch_fn,
            artifact,
            epoch_start=epoch_start,
            epoch_end=epoch_end,
            S_start=S,
            epoch_index=k,
            seed=epoch_seeds[k],
            policy_name=f"{policy_name}_epoch_{k}",
            observed_arrivals=observed_arrivals,
        )
        _accumulate_epoch(total, epoch_result)

    total.final_inventory = S
    return total


def _pair_timeout_result(
    presolve_code: str,
    dispatch_code: str,
    dyn_instances: list[DynamicInstance],
    seeds: list[int],
    *,
    name: str = "2sevolve_pair",
    cache: DynamicPresolveCache | None = None,
    max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
    run_counterfactuals: bool = True,
    usage_gate: bool = False,
    abs_usage_tol: float = 0.0,
    rel_usage_tol: float = 0.002,
    dlp_costs: dict[int, float] | None = None,
    epoch: int = 200,
    timeout_seconds: float | None = None,
    timeout_error: TimeoutError,
) -> PairEvalResult:
    del dyn_instances, seeds, cache, max_artifact_bytes, run_counterfactuals
    del usage_gate, abs_usage_tol, rel_usage_tol, dlp_costs, epoch, timeout_seconds
    return _failed_result(presolve_code, dispatch_code, name, str(timeout_error))


def _resolve_seeds(dyn_inst: DynamicInstance, seeds: list[int] | None) -> list[int]:
    """Resolve evaluation seeds for one instance.

    If ``seeds`` is given explicitly it takes precedence. Otherwise the
    instance's ``seed_order`` metadata (recorded at generation time) is used,
    falling back to ``[101]``. This keeps evaluation reproducible for
    instances generated with a recorded ``seed_order``.
    """
    if seeds is not None:
        return list(seeds)
    seed_order = dyn_inst.meta.get("seed_order")
    if seed_order is not None:
        return [int(seed_order)]
    return [101]


@with_process_timeout(timeout_param="timeout_seconds", on_timeout=_pair_timeout_result)
def evaluate_dynamic_pair(
    presolve_code: str,
    dispatch_code: str,
    dyn_instances: list[DynamicInstance],
    seeds: list[int] | None = None,
    *,
    name: str = "2sevolve_pair",
    cache: DynamicPresolveCache | None = None,
    max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
    run_counterfactuals: bool = True,
    usage_gate: bool = False,
    abs_usage_tol: float = 0.0,
    rel_usage_tol: float = 0.002,
    dlp_costs: dict[int, float] | None = None,
    epoch: int = 200,
    timeout_seconds: float | None = None,
) -> PairEvalResult:
    """Evaluate a presolve/dispatch pair on dynamic instances.

    ``seeds`` controls the order-arrival randomness. If None, each
    instance's ``seed_order`` metadata is used (fallback: 101).
    """
    del timeout_seconds
    if not dyn_instances:
        return _failed_result(presolve_code, dispatch_code, name, "no evaluation instances")
    if seeds is not None and not seeds:
        return _failed_result(presolve_code, dispatch_code, name, "no evaluation seeds")
    resolved_n_seeds = len(seeds) if seeds is not None else 1
    cache = cache or DynamicPresolveCache()
    dlp_costs = dlp_costs or {}

    real_costs: list[float] = []
    empty_costs: list[float] = []
    random_costs: list[float] = []
    shuffled_costs: list[float] = []
    simple_costs: list[float] = []
    warnings: list[str] = []
    total_arrivals = 0
    total_split = 0
    total_fict = 0
    total_boxes = 0

    # First pass: real evaluation for all instances, recording artifacts.
    real_results: list[SimResult] = []
    instance_artifacts: list[dict[int, Artifact | None]] = []
    instance_recorded_S: list[dict[int, np.ndarray]] = []

    for dyn_inst in dyn_instances:
        per_seed_results: list[SimResult] = []
        per_seed_artifacts: list[dict[int, Artifact | None]] = []
        for seed in _resolve_seeds(dyn_inst, seeds):
            try:
                real_res, artifacts, recorded_S = _evaluate_real(
                    dyn_inst,
                    presolve_code,
                    dispatch_code,
                    epoch=epoch,
                    seed=seed,
                    cache=cache,
                    max_artifact_bytes=max_artifact_bytes,
                )
            except Exception as exc:
                return _failed_result(
                    presolve_code,
                    dispatch_code,
                    name,
                    f"real evaluation failed on {dynamic_instance_id(dyn_inst)} seed {seed}: {exc}",
                )
            per_seed_results.append(real_res)
            per_seed_artifacts.append(artifacts)
            instance_recorded_S.append(recorded_S)

        # Average real result across seeds for this instance.
        avg_real = _average_results(per_seed_results)
        real_results.append(avg_real)
        real_costs.extend(r.total_cost for r in per_seed_results)
        total_arrivals += sum(r.n_arrivals for r in per_seed_results)
        total_split += sum(r.n_split_orders for r in per_seed_results)
        total_fict += sum(r.n_fictitious_units for r in per_seed_results)
        total_boxes += sum(r.n_boxes for r in per_seed_results)

        # Use the first seed's artifacts for counterfactual generation.
        instance_artifacts.append(per_seed_artifacts[0])

    if not run_counterfactuals:
        result = _build_result(
            presolve_code,
            dispatch_code,
            name,
            real_costs,
            total_arrivals,
            total_split,
            total_fict,
            total_boxes,
            dyn_instances,
            resolved_n_seeds,
            dlp_costs,
        )
        result.warnings.extend(warnings)
        return result

    # Counterfactuals: one per instance per seed.
    for inst_idx, dyn_inst in enumerate(dyn_instances):
        real_artifacts = instance_artifacts[inst_idx]
        shuffled_artifacts = _choose_shuffled_artifacts(
            instance_artifacts, inst_idx, epoch
        )

        for seed in _resolve_seeds(dyn_inst, seeds):
            rng_cf = np.random.default_rng(seed + 17)
            try:
                empty_res = _simulate_with_artifacts(
                    dyn_inst,
                    dispatch_code,
                    {},
                    epoch=epoch,
                    seed=seed,
                    policy_name=f"{name}_empty",
                )
                random_artifacts = {
                    start: randomize_artifact(art, rng_cf)
                    for start, art in real_artifacts.items()
                }
                random_res = _simulate_with_artifacts(
                    dyn_inst,
                    dispatch_code,
                    random_artifacts,
                    epoch=epoch,
                    seed=seed,
                    policy_name=f"{name}_random",
                )
                simple_artifacts = {
                    start: simplify_artifact(art)
                    for start, art in real_artifacts.items()
                }
                simple_res = _simulate_with_artifacts(
                    dyn_inst,
                    dispatch_code,
                    simple_artifacts,
                    epoch=epoch,
                    seed=seed,
                    policy_name=f"{name}_simple",
                )
                shuffled_res = _simulate_with_artifacts(
                    dyn_inst,
                    dispatch_code,
                    shuffled_artifacts,
                    epoch=epoch,
                    seed=seed,
                    policy_name=f"{name}_shuffled",
                )
            except Exception as exc:
                return _failed_result(
                    presolve_code,
                    dispatch_code,
                    name,
                    f"counterfactual dispatch failed: {exc}",
                )

            empty_costs.append(empty_res.total_cost)
            random_costs.append(random_res.total_cost)
            simple_costs.append(simple_res.total_cost)
            shuffled_costs.append(shuffled_res.total_cost)

    result = _build_result(
        presolve_code,
        dispatch_code,
        name,
        real_costs,
        total_arrivals,
        total_split,
        total_fict,
        total_boxes,
        dyn_instances,
        resolved_n_seeds,
        dlp_costs,
    )
    _attach_counterfactuals(
        result,
        empty_costs=empty_costs,
        random_costs=random_costs,
        shuffled_costs=shuffled_costs,
        simple_costs=simple_costs,
        usage_gate=usage_gate,
        abs_usage_tol=abs_usage_tol,
        rel_usage_tol=rel_usage_tol,
    )
    result.warnings.extend(warnings)
    return result


def _choose_shuffled_artifacts(
    instance_artifacts: list[dict[int, Artifact | None]],
    idx: int,
    epoch: int,
) -> dict[int, Artifact | None]:
    if len(instance_artifacts) <= 1:
        rng = np.random.default_rng(idx + 1009)
        return {
            start: randomize_artifact(art, rng)
            for start, art in instance_artifacts[idx].items()
        }
    return instance_artifacts[(idx + 1) % len(instance_artifacts)]


def _average_results(results: list[SimResult]) -> SimResult:
    if not results:
        raise ValueError("Cannot average empty results")
    first = results[0]
    n = len(results)
    return SimResult(
        policy=first.policy,
        total_cost=float(np.mean([r.total_cost for r in results])),
        horizon=first.horizon,
        n_arrivals=int(np.mean([r.n_arrivals for r in results])),
        n_boxes=float(np.mean([r.n_boxes for r in results])),
        n_units=float(np.mean([r.n_units for r in results])),
        n_split_orders=float(np.mean([r.n_split_orders for r in results])),
        n_fictitious_units=float(np.mean([r.n_fictitious_units for r in results])),
        final_inventory=np.mean([r.final_inventory for r in results], axis=0),
        epoch_costs=[float(np.mean([r.epoch_costs[i] for r in results])) for i in range(len(first.epoch_costs))],
    )


def _build_result(
    presolve_code: str,
    dispatch_code: str,
    name: str,
    real_costs: list[float],
    total_arrivals: int,
    total_split: int,
    total_fict: int,
    total_boxes: int,
    dyn_instances: list[DynamicInstance],
    n_seeds: int,
    dlp_costs: dict[int, float],
) -> PairEvalResult:
    cost_real = float(np.mean(real_costs)) if real_costs else float("inf")
    n_runs = max(len(dyn_instances) * n_seeds, 1)
    result = PairEvalResult(
        presolve_code=presolve_code,
        dispatch_code=dispatch_code,
        name=name,
        cost_real=cost_real,
        n_arrivals=total_arrivals // n_runs,
        n_split_orders=total_split // n_runs,
        n_fictitious_units=total_fict // n_runs,
        avg_boxes_per_order=total_boxes / max(total_arrivals, 1),
        warnings=[],
    )

    if dlp_costs:
        ratios = []
        for idx, cost in enumerate(_mean_by_instance(real_costs, n_seeds)):
            dlp = dlp_costs.get(idx)
            if dlp and dlp > 0:
                ratios.append(cost / dlp)
        result.regret = float(np.mean(ratios)) if ratios else None

    return result


def _attach_counterfactuals(
    result: PairEvalResult,
    *,
    empty_costs: list[float],
    random_costs: list[float],
    shuffled_costs: list[float],
    simple_costs: list[float],
    usage_gate: bool,
    abs_usage_tol: float,
    rel_usage_tol: float,
) -> None:
    result.cost_empty = float(np.mean(empty_costs)) if empty_costs else None
    result.cost_random = float(np.mean(random_costs)) if random_costs else None
    result.cost_shuffled = float(np.mean(shuffled_costs)) if shuffled_costs else None
    result.cost_simple = float(np.mean(simple_costs)) if simple_costs else None

    result.ig_empty = _diff(result.cost_empty, result.cost_real)
    result.ig_random = _diff(result.cost_random, result.cost_real)
    result.ig_shuffled = _diff(result.cost_shuffled, result.cost_real)
    result.ig_simple = _diff(result.cost_simple, result.cost_real)

    tol = max(abs_usage_tol, rel_usage_tol * max(result.cost_real, 1.0))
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
    from src.evolve_2sevolve.baselines import DLP_PRESOLVE, DLP_ROUNDING_DISPATCH

    dyn_insts = [
        make_step_change_instance(
            seed=3001 + i,
            n_regions=4,
            n_facilities=3,
            n_items=6,
            theta=5,
            T=400,
            change_at=200,
        )
        for i in range(2)
    ]
    result = evaluate_dynamic_pair(
        DLP_PRESOLVE,
        DLP_ROUNDING_DISPATCH,
        dyn_insts,
        seeds=[101],
        name="smoke",
        epoch=100,
        run_counterfactuals=True,
    )
    print(json.dumps(asdict(result), indent=2, default=str))
    if not np.isfinite(result.cost_real):
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="2sEvolve evaluator utilities")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        return _smoke()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
