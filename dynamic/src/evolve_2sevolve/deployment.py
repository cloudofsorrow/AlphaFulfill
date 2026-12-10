"""Deployment-time runner for evolved presolve/dispatch pairs.

Implements the deployment loop defined in ``docs/DEPLOYMENT_EVOLVE.md``:
the horizon is split into decision segments of ``segment_len`` periods;
    at each segment boundary the update policy decides whether to re-run
    presolve, re-select the active pair from the population, or evolve the
    population further during deployment.

Modes:
- ``frozen``     (B0, M1): run presolve once at t=0 on the initial static
  view; the same pair and artifact are used for the whole horizon — the
  pure static play, no adaptation to demand changes.
- ``represolve`` (B1, M1): re-run the same pair's presolve at every segment
  boundary with the current ``InstanceView`` (updated inventory and demand
  estimate); the dispatch code is never changed.
- ``reselect``   (B2, M2): at every segment boundary, evaluate the whole
  population on a proxy of the remaining sub-problem (current demand
  estimate + current inventory, forward-simulated) and deploy the best
  pair — presolve AND dispatch may both switch. Hysteresis keeps the
  incumbent unless a challenger beats it by ``selection_margin``.

Fairness: the arrival stream is fully determined by ``seed`` (the
simulator splits arrival/dispatch rng streams), so runs of different modes
with the same seed face exactly the same order sequence and are paired.
"""

from __future__ import annotations

import dataclasses
import signal
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.base_algorithm.jasin_sinha.simulator import (
    SimResult,
    simulate_dynamic_with_artifacts,
    simulate_epoch,
)
from src.evolve_2sevolve.artifacts import DEFAULT_MAX_ARTIFACT_BYTES
from src.evolve_2sevolve.deployment_context import (
    WindowDiagnostics,
    build_window_diagnostics,
)
from src.evolve_2sevolve.deployment_gate import (
    EvolveGateConfig,
    decide_need_evolve,
)
from src.evolve_2sevolve.evaluator import DynamicPresolveCache
from src.evolve_2sevolve.interface import make_dynamic_dispatcher_with_artifacts
from src.evolve_2sevolve.online_archive import OnlineArchive
from src.evolve_2sevolve.online_mutation import OnlineMutationConfig, OnlineMutator
from src.evolve_2sevolve.online_selector import (
    OnlineSelectionConfig,
    decide_candidate_acceptance,
)
from src.evolve_2sevolve.types import Artifact, PresolveRunResult
from src.scenarios.dynamic_instance import DynamicInstance, InstanceView


FROZEN = "frozen"
REPRESOLVE = "represolve"
RESELECT = "reselect"
ONLINE_EVOLVE = "online_evolve"
SUPPORTED_MODES = (FROZEN, REPRESOLVE, RESELECT, ONLINE_EVOLVE)

# Salt for the selection rng stream (kept separate from arrival/dispatch).
_SELECTION_RNG_SALT = 0x5E1EC7
# Default demand-estimation window inside proxy simulations (speed).
_PROXY_ESTIMATE_WINDOW = 500


@contextmanager
def _time_limit(seconds: float | None):
    """SIGALRM-based wall-clock limit (main thread only; no-op otherwise).

    Raises ``TimeoutError`` inside the guarded block when the limit is
    exceeded. Used to cap pathological presolve/dispatch runtimes: a pair
    that exceeds its time budget is skipped (treated as failed), never
    allowed to stall the whole deployment.
    """
    if (
        not seconds
        or seconds <= 0
        or threading.current_thread() is not threading.main_thread()
        or not hasattr(signal, "SIGALRM")
    ):
        yield
        return

    def _handler(signum, frame):
        raise TimeoutError(f"time limit of {seconds:.0f}s exceeded")

    old_handler = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


@dataclass
class PairSpec:
    """A presolve/dispatch pair deployed on a dynamic instance."""

    presolve_code: str
    dispatch_code: str
    name: str = "pair"
    individual_id: int | None = None


@dataclass
class DeploymentConfig:
    """Configuration for one deployment run."""

    mode: str = REPRESOLVE
    segment_len: int = 200
    max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES
    # --- reselect (M2) ---
    proxy_horizon: int | None = None   # default: min(periods_remaining, 5*segment_len)
    n_selection_seeds: int = 3
    selection_margin: float = 0.03     # hysteresis: challenger must beat incumbent by 3%
    # Per-call time budget for presolve / candidate evaluation. A pair that
    # exceeds the budget is treated as failed: reselect excludes it,
    # represolve/frozen fall back to the previous artifact.
    presolve_timeout_seconds: float = 10.0
    # After this many failures/timeouts a pair is taken out of rotation for
    # the rest of the run (deployment realism: chronically slow/broken code
    # gets pulled). 0 disables blocking.
    presolve_max_failures: int = 2
    # --- online_evolve (L4) ---
    online_evolve_gate: str = "always"  # off | always | simple_gate
    online_evolve_interval: int = 1
    online_min_period: int = 1
    online_min_arrivals_window: int = 50
    online_lam_l1_threshold: float = 0.20
    online_max_api_calls: int = 500
    online_candidates_per_trigger: int = 1
    online_mutate_target: str = "presolve"
    online_accept_margin: float = 0.001
    online_anchor_tolerance: float = 0.01
    online_archive_dir: Path | str | None = None
    behavior_labels: str = "off"  # off | diagnostic | soft (diagnostic only in first impl)
    safety_anchor_index: int = 0
    max_online_population: int = 500
    online_reselect: bool = True
    # LLM settings for online mutation.
    online_backend: str = "api"
    online_model: str = "gpt-5.5"
    online_temperature: float = 0.9
    online_max_tokens: int = 40000
    online_llm_timeout_seconds: float = 600.0
    online_max_helpers: int = 5

    def __post_init__(self) -> None:
        if self.mode not in SUPPORTED_MODES:
            raise ValueError(
                f"Unsupported deployment mode {self.mode!r}; "
                f"supported: {SUPPORTED_MODES}"
            )
        if self.segment_len < 1:
            raise ValueError("segment_len must be at least 1")
        if self.n_selection_seeds < 1:
            raise ValueError("n_selection_seeds must be at least 1")
        if self.selection_margin < 0:
            raise ValueError("selection_margin cannot be negative")
        if self.presolve_timeout_seconds < 0:
            raise ValueError("presolve_timeout_seconds cannot be negative")
        if self.presolve_max_failures < 0:
            raise ValueError("presolve_max_failures cannot be negative")
        if self.online_evolve_interval < 1:
            raise ValueError("online_evolve_interval must be at least 1")
        if self.online_min_period < 0:
            raise ValueError("online_min_period cannot be negative")
        if self.online_min_arrivals_window < 0:
            raise ValueError("online_min_arrivals_window cannot be negative")
        if self.online_max_api_calls < 0:
            raise ValueError("online_max_api_calls cannot be negative")
        if self.online_candidates_per_trigger < 0:
            raise ValueError("online_candidates_per_trigger cannot be negative")
        if self.online_mutate_target != "presolve":
            raise ValueError("first online_evolve implementation supports only presolve mutation")
        if self.behavior_labels not in ("off", "diagnostic", "soft"):
            raise ValueError("behavior_labels must be off, diagnostic, or soft")
        if self.safety_anchor_index < 0:
            raise ValueError("safety_anchor_index cannot be negative")
        if self.max_online_population < 1:
            raise ValueError("max_online_population must be at least 1")


@dataclass
class UpdateEvent:
    """Log entry for one presolve update at a segment boundary."""

    period: int
    reason: str                  # "scheduled" (monitor triggers: M3)
    pair_name: str
    presolve_ok: bool
    presolve_elapsed_sec: float
    reused_previous_artifact: bool = False
    error: str | None = None
    # reselect (M2): estimated proxy cost of every candidate, and whether
    # the active pair actually switched at this update point.
    selection_costs: dict[str, float] | None = None
    switched: bool = False
    gate_decision: str | None = None
    gate_reason: str | None = None
    online_candidates_created: int = 0
    online_candidates_accepted: int = 0
    active_candidate_id: int | None = None
    archive_size: int | None = None
    behavior_labels: dict[str, Any] | None = None


@dataclass
class DeploymentResult:
    """Result of one full-horizon deployment run."""

    mode: str
    pair_name: str
    sim: SimResult
    updates: list[UpdateEvent] = field(default_factory=list)

    @property
    def total_cost(self) -> float:
        return self.sim.total_cost

    @property
    def segment_costs(self) -> list[float]:
        return list(self.sim.epoch_costs)

    @property
    def n_presolve_failures(self) -> int:
        return sum(1 for u in self.updates if not u.presolve_ok)


def run_deployment(
    dyn_inst: DynamicInstance,
    pairs: list[PairSpec],
    config: DeploymentConfig,
    *,
    seed: int,
    cache: DynamicPresolveCache | None = None,
    observed_arrivals: list[tuple[int, int, int]] | None = None,
) -> DeploymentResult:
    """Run one full-horizon deployment of ``pairs[0]`` under ``config.mode``.

    Parameters
    ----------
    dyn_inst
        The dynamic instance (ground truth stays hidden from the pair).
    pairs
        Population of pairs; M1 modes always deploy ``pairs[0]``.
        (M2 will re-select the active pair from this list at update points.)
    config
        Deployment configuration (mode, segment length).
    seed
        Order-arrival seed. The same seed reproduces the same arrival
        stream across modes (paired comparison).
    cache
        Optional presolve cache. NOTE: the cache key does not include the
        inventory state, so a cache must never be shared across runs whose
        trajectories may diverge (the default per-run memory cache is safe
        because each run is deterministic given its seed).
    observed_arrivals
        Optional shared list; realized arrivals are appended as
        ``(period_index, q, j)``.
    """
    if not pairs:
        raise ValueError("run_deployment requires at least one pair")

    pairs = list(pairs)
    base_population_size = len(pairs)
    T = dyn_inst.T
    cache = cache or DynamicPresolveCache()
    S = dyn_inst.initial.S.copy()
    arrivals = observed_arrivals if observed_arrivals is not None else []

    # Lazily compiled real-instance dispatch wrappers, one per pair.
    wrappers: dict[int, Any] = {}

    def real_wrapper(idx: int):
        if idx not in wrappers:
            wrappers[idx] = make_dynamic_dispatcher_with_artifacts(
                pairs[idx].dispatch_code,
                dyn_inst,
                {},
                epoch=config.segment_len,
                observed_arrivals=arrivals,
            )
        return wrappers[idx]

    rng = np.random.default_rng(seed)
    segment_starts = list(range(0, T, config.segment_len))
    segment_seeds = [int(rng.integers(0, 2**31)) for _ in segment_starts]

    total = SimResult(
        policy=f"deploy_{config.mode}",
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

    updates: list[UpdateEvent] = []
    artifact: Artifact | None = None
    active_idx = 0
    # Chronically failing pairs are taken out of rotation.
    fail_counts: dict[int, int] = {}
    blocked: set[int] = set()
    online_api_calls = 0
    last_online_evolve_period: int | None = None
    online_archive = OnlineArchive(config.online_archive_dir)
    online_gate_cfg = EvolveGateConfig(
        mode=config.online_evolve_gate,
        min_period=config.online_min_period,
        evolve_interval=config.online_evolve_interval,
        min_arrivals_window=config.online_min_arrivals_window,
        lam_l1_threshold=config.online_lam_l1_threshold,
    )
    online_selection_cfg = OnlineSelectionConfig(
        accept_margin=config.online_accept_margin,
        reject_if_anchor_worse_by=config.online_anchor_tolerance,
        max_online_population=config.max_online_population,
    )
    online_mutator = OnlineMutator(
        OnlineMutationConfig(
            backend=config.online_backend,
            model=config.online_model,
            temperature=config.online_temperature,
            max_tokens=config.online_max_tokens,
            llm_timeout_seconds=config.online_llm_timeout_seconds,
            max_helpers=config.online_max_helpers,
        )
    )
    prev_segment_cost: float | None = None
    prev_segment_fallback_units: int | None = None
    prev_segment_split_orders: int | None = None

    def note_failure(idx: int) -> None:
        if config.presolve_max_failures <= 0:
            return
        fail_counts[idx] = fail_counts.get(idx, 0) + 1
        if fail_counts[idx] >= config.presolve_max_failures:
            blocked.add(idx)

    def can_add_online_candidate() -> bool:
        """Limit deployment-created candidates while keeping pair indices stable."""
        return len(pairs) < base_population_size + config.max_online_population

    for k, seg_start in enumerate(segment_starts):
        seg_end = min(seg_start + config.segment_len, T)

        need_update = (
            config.mode in (REPRESOLVE, RESELECT, ONLINE_EVOLVE)
            or (config.mode == FROZEN and k == 0)
        )
        if need_update:
            # Presolve always receives the REMAINING sub-problem view:
            # inst.T = periods remaining, inst.horizon = full horizon,
            # inst.period_index absolute. Static-evolved presolve code (which
            # assumes a static instance) is thereby automatically correct.
            view = dyn_inst.view(seg_start, S, arrivals).remaining_view()

            diagnostics = build_window_diagnostics(
                view,
                arrivals,
                period=seg_start,
                window=config.segment_len,
                segment_cost=prev_segment_cost,
                segment_fallback_units=prev_segment_fallback_units,
                segment_split_orders=prev_segment_split_orders,
                active_pair_name=pairs[active_idx].name,
            )

            if config.mode == RESELECT:
                new_idx, selection_costs, new_artifact, failed = _select_pair(
                    dyn_inst,
                    pairs,
                    view,
                    config,
                    cache,
                    seg_start,
                    seed,
                    incumbent_idx=active_idx,
                    current_artifact=artifact,
                    blocked=blocked,
                )
                for idx in failed:
                    note_failure(idx)
                switched = new_idx != active_idx
                active_idx = new_idx
                ok = new_artifact is not None
                artifact = new_artifact if ok else artifact
                updates.append(
                    UpdateEvent(
                        period=seg_start,
                        reason="scheduled",
                        pair_name=pairs[active_idx].name,
                        presolve_ok=ok,
                        presolve_elapsed_sec=0.0,
                        reused_previous_artifact=not ok,
                        error=None if ok else "all candidate presolves failed",
                        selection_costs=selection_costs,
                        switched=switched,
                    )
                )
            elif config.mode == ONLINE_EVOLVE:
                gate_decision = decide_need_evolve(
                    diagnostics,
                    online_gate_cfg,
                    last_evolve_period=last_online_evolve_period,
                    api_calls_used=online_api_calls,
                    max_api_calls=config.online_max_api_calls,
                )
                created = 0
                accepted = 0
                active_candidate_id = None

                if gate_decision.should_evolve and config.online_max_api_calls > 0:
                    for _ in range(config.online_candidates_per_trigger):
                        if online_api_calls >= config.online_max_api_calls:
                            break
                        cid = online_archive.new_id()
                        parent = pairs[active_idx]
                        mutation = online_mutator.mutate_presolve(
                            candidate_id=cid,
                            period=seg_start,
                            parent_name=parent.name,
                            parent_presolve_code=parent.presolve_code,
                            parent_dispatch_code=parent.dispatch_code,
                            diagnostics=diagnostics,
                            archive_summary=online_archive.summary(),
                        )
                        if mutation.api_call_used:
                            online_api_calls += 1
                        candidate = mutation.candidate
                        online_archive.add(candidate)
                        created += 1
                        if not candidate.validation_ok:
                            continue

                        candidate_pair = PairSpec(
                            candidate.presolve_code,
                            candidate.dispatch_code,
                            name=candidate.name,
                            individual_id=candidate.id,
                        )
                        temp_pairs = pairs + [candidate_pair]
                        _, selection_costs_tmp, _, failed_tmp = _select_pair(
                            dyn_inst,
                            temp_pairs,
                            view,
                            config,
                            cache,
                            seg_start,
                            seed,
                            incumbent_idx=active_idx,
                            current_artifact=artifact,
                            blocked=blocked,
                        )
                        candidate_cost = selection_costs_tmp.get(candidate_pair.name, float("inf"))
                        incumbent_cost = selection_costs_tmp.get(pairs[active_idx].name)
                        anchor_cost = None
                        if config.safety_anchor_index < len(temp_pairs):
                            anchor_cost = selection_costs_tmp.get(
                                temp_pairs[config.safety_anchor_index].name
                            )
                        decision = decide_candidate_acceptance(
                            candidate_cost=candidate_cost,
                            incumbent_cost=incumbent_cost,
                            anchor_cost=anchor_cost,
                            config=online_selection_cfg,
                        )
                        candidate.proxy_eval = {
                            "selection_costs": selection_costs_tmp,
                            "acceptance_reason": decision.reason,
                            "failed_indices": failed_tmp,
                        }
                        if decision.accepted and can_add_online_candidate():
                            candidate.status = "archived"
                            pairs.append(candidate_pair)
                            accepted += 1
                            active_candidate_id = candidate.id
                        else:
                            candidate.status = "rejected"
                            if decision.accepted:
                                candidate.proxy_eval["acceptance_reason"] = (
                                    "rejected: online candidate population limit reached"
                                )
                        online_archive.update(candidate)
                    if created:
                        last_online_evolve_period = seg_start

                if config.online_reselect and len(pairs) > 1:
                    new_idx, selection_costs, new_artifact, failed = _select_pair(
                        dyn_inst,
                        pairs,
                        view,
                        config,
                        cache,
                        seg_start,
                        seed,
                        incumbent_idx=active_idx,
                        current_artifact=artifact,
                        blocked=blocked,
                    )
                    for idx in failed:
                        note_failure(idx)
                    switched = new_idx != active_idx
                    active_idx = new_idx
                    ok = new_artifact is not None
                    artifact = new_artifact if ok else artifact
                    updates.append(
                        UpdateEvent(
                            period=seg_start,
                            reason="scheduled",
                            pair_name=pairs[active_idx].name,
                            presolve_ok=ok,
                            presolve_elapsed_sec=0.0,
                            reused_previous_artifact=not ok,
                            error=None if ok else "all candidate presolves failed",
                            selection_costs=selection_costs,
                            switched=switched,
                            gate_decision=str(gate_decision.should_evolve),
                            gate_reason=gate_decision.reason,
                            online_candidates_created=created,
                            online_candidates_accepted=accepted,
                            active_candidate_id=active_candidate_id,
                            archive_size=len(online_archive.candidates),
                        )
                    )
                else:
                    if active_idx in blocked:
                        presolve_result = PresolveRunResult(
                            ok=False,
                            artifact=None,
                            elapsed_sec=0.0,
                            error="pair blocked after repeated presolve failures",
                        )
                    else:
                        presolve_result = _get_presolve_with_limit(
                            cache,
                            pairs[active_idx].presolve_code,
                            view,
                            seg_start,
                            dyn_inst,
                            seed,
                            config,
                        )
                    if not presolve_result.ok:
                        note_failure(active_idx)
                    reused = False
                    if presolve_result.ok:
                        artifact = presolve_result.artifact
                    else:
                        if artifact is None:
                            raise ValueError(
                                f"presolve failed at t=0 on seed {seed}: {presolve_result.error}"
                            )
                        reused = True
                    updates.append(
                        UpdateEvent(
                            period=seg_start,
                            reason="scheduled",
                            pair_name=pairs[active_idx].name,
                            presolve_ok=presolve_result.ok,
                            presolve_elapsed_sec=presolve_result.elapsed_sec,
                            reused_previous_artifact=reused,
                            error=presolve_result.error,
                            gate_decision=str(gate_decision.should_evolve),
                            gate_reason=gate_decision.reason,
                            online_candidates_created=created,
                            online_candidates_accepted=accepted,
                            active_candidate_id=active_candidate_id,
                            archive_size=len(online_archive.candidates),
                        )
                    )
            else:
                if active_idx in blocked:
                    # Out of rotation: reuse the previous artifact directly.
                    presolve_result = PresolveRunResult(
                        ok=False,
                        artifact=None,
                        elapsed_sec=0.0,
                        error="pair blocked after repeated presolve failures",
                    )
                else:
                    presolve_result = _get_presolve_with_limit(
                        cache,
                        pairs[active_idx].presolve_code,
                        view,
                        seg_start,
                        dyn_inst,
                        seed,
                        config,
                    )
                if not presolve_result.ok:
                    note_failure(active_idx)
                reused = False
                if presolve_result.ok:
                    artifact = presolve_result.artifact
                else:
                    if artifact is None:
                        # t=0 presolve must succeed: nothing to fall back on.
                        raise ValueError(
                            f"presolve failed at t=0 on seed {seed}: {presolve_result.error}"
                        )
                    # Deployment semantics: keep the previous artifact on failure.
                    reused = True
                updates.append(
                    UpdateEvent(
                        period=seg_start,
                        reason="scheduled",
                        pair_name=pairs[active_idx].name,
                        presolve_ok=presolve_result.ok,
                        presolve_elapsed_sec=presolve_result.elapsed_sec,
                        reused_previous_artifact=reused,
                        error=presolve_result.error,
                    )
                )

        seg_result, S = simulate_epoch(
            dyn_inst,
            real_wrapper(active_idx),
            artifact,
            epoch_start=seg_start,
            epoch_end=seg_end,
            S_start=S,
            epoch_index=k,
            seed=segment_seeds[k],
            policy_name=f"deploy_{config.mode}_seg_{k}",
            observed_arrivals=arrivals,
        )
        total.total_cost += seg_result.total_cost
        total.n_arrivals += seg_result.n_arrivals
        total.n_boxes += seg_result.n_boxes
        total.n_units += seg_result.n_units
        total.n_split_orders += seg_result.n_split_orders
        total.n_fictitious_units += seg_result.n_fictitious_units
        total.epoch_costs.extend(seg_result.epoch_costs)
        prev_segment_cost = float(seg_result.total_cost)
        prev_segment_fallback_units = int(seg_result.n_fictitious_units)
        prev_segment_split_orders = int(seg_result.n_split_orders)

    total.final_inventory = S
    result = DeploymentResult(
        mode=config.mode,
        pair_name=pairs[active_idx].name,
        sim=total,
        updates=updates,
    )
    if config.mode == ONLINE_EVOLVE:
        online_archive.save_report(
            {
                "mode": config.mode,
                "seed": seed,
                "final_pair_name": result.pair_name,
                "total_cost": result.total_cost,
                "api_calls_used": online_api_calls,
                "n_candidates": len(online_archive.candidates),
                "updates": [dataclasses.asdict(u) for u in updates],
                "candidates": online_archive.summary(limit=len(online_archive.candidates)),
            }
        )
    return result


def _get_presolve_with_limit(
    cache: DynamicPresolveCache,
    presolve_code: str,
    view: InstanceView,
    seg_start: int,
    dyn_inst: DynamicInstance,
    seed: int,
    config: DeploymentConfig,
) -> PresolveRunResult:
    """cache.get_or_compute wrapped with the per-call time budget.

    Timeout failures are NOT cached (a later view may be cheaper); cache
    hits return immediately and are unaffected by the limit.
    """
    t0 = time.perf_counter()
    try:
        with _time_limit(config.presolve_timeout_seconds):
            return cache.get_or_compute(
                presolve_code,
                view,
                seg_start,
                dyn_inst,
                seed,
                max_artifact_bytes=config.max_artifact_bytes,
            )
    except TimeoutError as exc:
        return PresolveRunResult(
            ok=False,
            artifact=None,
            elapsed_sec=time.perf_counter() - t0,
            error=str(exc),
        )


def _proxy_dynamic_instance(
    dyn_inst: DynamicInstance,
    view: InstanceView,
    horizon: int,
) -> DynamicInstance:
    """Static proxy of the remaining sub-problem (selection environment).

    The proxy uses the view's demand estimate and current inventory with a
    horizon of ``horizon``; there are no demand changes inside the proxy.
    """
    proxy_inst = dataclasses.replace(
        dyn_inst.initial,
        lam=np.array(view.lam, copy=True),
        lam0=float(view.lam0),
        S=np.array(view.S, copy=True),
        T=int(horizon),
    )
    return DynamicInstance.from_static(proxy_inst)


def _evaluate_candidate_on_proxy(
    pair: PairSpec,
    proxy_dyn: DynamicInstance,
    artifact: Artifact | None,
    sel_seeds: list[int],
) -> float:
    """Forward-simulate one candidate on the proxy; mean cost over seeds."""
    horizon = proxy_dyn.T
    costs: list[float] = []
    for sel_seed in sel_seeds:
        proxy_arrivals: list[tuple[int, int, int]] = []
        wrapper = make_dynamic_dispatcher_with_artifacts(
            pair.dispatch_code,
            proxy_dyn,
            {},
            epoch=horizon,
            observed_arrivals=proxy_arrivals,
            estimate_window=_PROXY_ESTIMATE_WINDOW,
        )
        sim = simulate_dynamic_with_artifacts(
            proxy_dyn,
            wrapper,
            {0: artifact},
            epoch=horizon,
            seed=sel_seed,
            policy_name="proxy_eval",
            observed_arrivals=proxy_arrivals,
        )
        costs.append(sim.total_cost)
    return float(np.mean(costs))


def _select_pair(
    dyn_inst: DynamicInstance,
    pairs: list[PairSpec],
    view: InstanceView,
    config: DeploymentConfig,
    cache: DynamicPresolveCache,
    seg_start: int,
    seed: int,
    *,
    incumbent_idx: int,
    current_artifact: Artifact | None,
    blocked: set[int] | None = None,
) -> tuple[int, dict[str, float], Artifact | None, list[int]]:
    """Select the pair with the lowest proxy cost (with hysteresis).

    Every candidate's presolve runs on the CURRENT real view (so its own
    demand-estimation logic applies, D2); the resulting artifact is then
    forward-simulated on a static proxy of the remaining sub-problem.
    ``blocked`` pairs are skipped without computation.
    Returns (chosen_index, selection_costs, chosen_artifact, failed_indices).
    """
    blocked = blocked or set()
    horizon = config.proxy_horizon or min(
        view.periods_remaining, 5 * config.segment_len
    )
    horizon = max(1, min(horizon, view.periods_remaining))
    proxy_dyn = _proxy_dynamic_instance(dyn_inst, view, horizon)

    rng_sel = np.random.default_rng([seed, seg_start, _SELECTION_RNG_SALT])
    sel_seeds = [
        int(rng_sel.integers(0, 2**31)) for _ in range(config.n_selection_seeds)
    ]

    costs: dict[str, float] = {}
    artifacts: dict[int, Artifact | None] = {}
    failed: list[int] = []
    for idx, pair in enumerate(pairs):
        if idx in blocked:
            costs[pair.name] = float("inf")
            artifacts[idx] = None
            continue
        presolve_result = _get_presolve_with_limit(
            cache, pair.presolve_code, view, seg_start, dyn_inst, seed, config
        )
        if not presolve_result.ok:
            costs[pair.name] = float("inf")
            artifacts[idx] = None
            failed.append(idx)
            continue
        artifacts[idx] = presolve_result.artifact
        try:
            with _time_limit(config.presolve_timeout_seconds):
                costs[pair.name] = _evaluate_candidate_on_proxy(
                    pair, proxy_dyn, presolve_result.artifact, sel_seeds
                )
        except Exception:
            costs[pair.name] = float("inf")
            failed.append(idx)

    finite = {
        i: costs[p.name] for i, p in enumerate(pairs) if np.isfinite(costs[p.name])
    }
    if not finite:
        # All candidates failed: keep the incumbent pair and its artifact.
        return incumbent_idx, costs, current_artifact, failed

    best_idx = min(finite, key=lambda i: finite[i])
    if (
        best_idx != incumbent_idx
        and incumbent_idx in finite
        and finite[best_idx] > finite[incumbent_idx] * (1.0 - config.selection_margin)
    ):
        best_idx = incumbent_idx
    return best_idx, costs, artifacts[best_idx], failed


def resolve_deployment_seeds(
    dyn_inst: DynamicInstance,
    seeds: list[int] | None,
) -> list[int]:
    """Resolve deployment seeds, mirroring the evaluator's convention.

    Explicit ``seeds`` win; otherwise the instance's recorded ``seed_order``
    is used (fallback: ``[101]``).
    """
    if seeds is not None:
        return list(seeds)
    seed_order = dyn_inst.meta.get("seed_order")
    if seed_order is not None:
        return [int(seed_order)]
    return [101]
