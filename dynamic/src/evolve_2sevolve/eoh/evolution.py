"""Bounded-channel EoH-style evolution for v4."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.evolve_2sevolve.baselines import SCORE_DISPATCH, SIMPLE_PRESOLVE
from src.evolve_2sevolve.code_extractor import (
    extract_and_validate_dispatch,
    extract_and_validate_presolve,
)
from src.evolve_2sevolve.evaluator import DynamicPresolveCache, evaluate_dynamic_pair
from src.evolve_2sevolve.interface import run_presolve
from src.evolve_2sevolve.population import IdFactory, dedupe_population, sort_population, tournament_select
from src.evolve_2sevolve.prompts import (
    build_dispatch_init_prompt,
    build_dispatch_mutate_prompt,
    build_presolve_init_prompt,
    build_presolve_mutate_prompt,
)
from src.evolve_2sevolve.types import PairEvalResult, PairIndividual
from src.scenarios.dynamic_instance import DynamicInstance
from src.utils.llm_client import LLMResponse, get_response


def _fmt_gap(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}"


@dataclass
class EoHConfig:
    """Configuration for bounded-channel evolution."""

    pop_size: int = 6
    n_presolve_init: int = 1
    min_presolve_methods: int = 0
    max_iters: int = 5
    max_api_calls: int = 30
    dispatch_attempts: int = 3
    min_dispatch_attempts: int = 5
    max_dispatch_attempts: int = 12
    dispatch_adapt_patience: int = 3
    min_random_info_gain: float = 0.005
    random_info_gain_growth: float = 0.001
    presolve_offspring: int = 4
    dispatch_offspring: int = 4
    llm_concurrency: int = 8
    eval_concurrency: int = 4
    elite_size: int = 2
    tournament_size: int = 3
    eval_seeds: list[int] = field(default_factory=lambda: [101])
    evaluation_timeout_seconds: float | None = 300.0
    early_stop_patience: int | None = 3
    early_stop_min_iters: int = 3
    early_stop_tol: float = 1e-6
    backend: str = "api"
    model: str = "deepseek-v4-pro"
    temperature: float = 0.9
    max_tokens: int = 40000
    llm_timeout_seconds: float = 600.0
    max_helpers: int = 5
    usage_gate: bool = False
    dlp_regret_enabled: bool = False
    checkpoint_dir: Path | None = None
    verbose: bool = True
    epoch: int = 200  # 决策周期：每个 epoch 包含的 arrival 数量
    baseline_name: str = "simple_non_dlp"
    baseline_presolve_code: str = SIMPLE_PRESOLVE
    baseline_dispatch_code: str = SCORE_DISPATCH


@dataclass(frozen=True)
class _LLMCallResult:
    content: str
    call_id: int


@dataclass(frozen=True)
class _IndividualSpec:
    presolve_code: str
    dispatch_code: str
    origin: str
    dispatch_attempt: int
    parent_ids: tuple[int, ...] = ()
    group: int | None = None


@dataclass
class _PresolveLearnability:
    """Adaptive learnability tracker for a single presolve code."""

    presolve_digest: str
    attempts: int = 0
    best_cost: float = float("inf")
    best_random_gap: float = float("-inf")
    best_shuffled_gap: float = float("-inf")
    last_improvement_attempt: int = 0
    abandoned: bool = False
    artifact_description: str = ""
    artifact_form: str = ""

    def random_gap_threshold(self, min_gain: float, growth: float) -> float:
        """Required relative random gap increases with the number of attempts."""
        return min_gain + self.attempts * growth

    def record_attempt(
        self,
        cost: float,
        random_gap: float | None,
        shuffled_gap: float | None,
    ) -> bool:
        """Record one adaptation attempt. Returns True if best random gap improved."""
        self.attempts += 1
        improved = False
        if cost < self.best_cost - 1e-9:
            self.best_cost = cost
        if random_gap is not None and random_gap > self.best_random_gap + 1e-9:
            self.best_random_gap = random_gap
            self.last_improvement_attempt = self.attempts
            improved = True
        if shuffled_gap is not None and shuffled_gap > self.best_shuffled_gap + 1e-9:
            self.best_shuffled_gap = shuffled_gap
        return improved

    def should_continue(
        self,
        min_attempts: int,
        max_attempts: int,
        patience: int,
    ) -> bool:
        """Return True if we should attempt another dispatch adaptation."""
        if self.attempts >= max_attempts:
            return False
        if self.attempts < min_attempts:
            return True
        # After minimum attempts, stop if no improvement in random gap for patience rounds.
        return (self.attempts - self.last_improvement_attempt) < patience

    def is_learnable(self, min_gain: float, growth: float) -> bool:
        """Return True if the presolve has demonstrated enough information value."""
        if self.abandoned:
            return False
        threshold = self.random_gap_threshold(min_gain, growth)
        # best_random_gap is already a relative gap: (cost_random - cost_real) / cost_real.
        return self.best_random_gap > threshold


class TwoStageEoHEngine:
    """Small 2sEvolve engine with fixed-presolve dispatch adaptation."""

    def __init__(
        self,
        cfg: EoHConfig,
        train_instances: list[DynamicInstance],
        *,
        val_instances: list[DynamicInstance] | None = None,
        dlp_costs: dict[int, float] | None = None,
        val_dlp_costs: dict[int, float] | None = None,
    ):
        if cfg.dispatch_attempts < 1:
            raise ValueError("dispatch_attempts must be at least 1")
        if cfg.max_dispatch_attempts < cfg.min_dispatch_attempts:
            raise ValueError("max_dispatch_attempts must be >= min_dispatch_attempts")
        if cfg.min_dispatch_attempts < 1:
            raise ValueError("min_dispatch_attempts must be at least 1")
        if cfg.dispatch_adapt_patience < 0:
            raise ValueError("dispatch_adapt_patience cannot be negative")
        if cfg.min_presolve_methods < 0:
            raise ValueError("min_presolve_methods cannot be negative")
        if cfg.min_presolve_methods > 0 and cfg.pop_size // cfg.min_presolve_methods < 1:
            raise ValueError("pop_size too small for requested min_presolve_methods")
        if cfg.presolve_offspring < 0 or cfg.dispatch_offspring < 0:
            raise ValueError("offspring counts cannot be negative")
        if cfg.llm_concurrency < 1 or cfg.eval_concurrency < 1:
            raise ValueError("concurrency values must be at least 1")
        if cfg.epoch < 1:
            raise ValueError("epoch must be at least 1")
        self.cfg = cfg
        self.train_instances = train_instances
        self.val_instances = val_instances or []
        self.dlp_costs = dlp_costs or {}
        self.val_dlp_costs = val_dlp_costs or {}
        self.cache = DynamicPresolveCache(cfg.checkpoint_dir / "presolve_cache" if cfg.checkpoint_dir else None)
        self.val_cache = DynamicPresolveCache(
            cfg.checkpoint_dir / "validation_cache" if cfg.checkpoint_dir else None
        )
        self.ids = IdFactory()
        self.population: list[PairIndividual] = []
        self.api_calls = 0
        self.iteration = 0
        self.llm_log: list[dict[str, Any]] = []
        self.validation_history: list[dict[str, Any]] = []
        self.best_stop_cost = float("inf")
        self.iters_without_improvement = 0
        self._api_lock = threading.Lock()
        self._log_lock = threading.Lock()
        self._presolve_learnability: dict[str, _PresolveLearnability] = {}
        if cfg.checkpoint_dir:
            cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            (cfg.checkpoint_dir / "llm_raw").mkdir(parents=True, exist_ok=True)
            (cfg.checkpoint_dir / "extracted").mkdir(parents=True, exist_ok=True)
            (cfg.checkpoint_dir / "individuals").mkdir(parents=True, exist_ok=True)

    def run(self) -> PairIndividual:
        if not self.population:
            self._init_population()
            self._record_validation()
            self._prime_early_stop()
            self._save_checkpoint()

        for it in range(1, self.cfg.max_iters + 1):
            if self.api_calls >= self.cfg.max_api_calls:
                self._log("API call budget exhausted.")
                break
            self.iteration = it
            self._log(f"\n=== 2sEvolve generation {it}/{self.cfg.max_iters} ===")
            previous_population = list(self.population)
            offspring = self._generate_generation_offspring(previous_population)
            self.population = self._select_survivors(previous_population, offspring)
            # Preserve presolve-method diversity without changing _select_survivors.
            self.population = self._enforce_presolve_diversity(self.population)
            self._supplement_presolve_methods_if_needed()
            self.population = dedupe_population(self.population)[: self.cfg.pop_size]
            sort_population(self.population)
            self._log(
                f"best cost={self.population[0].result.cost_real:,.2f} "
                f"usage={self.population[0].result.usage_passed}"
            )
            self._record_validation()
            self._save_checkpoint()
            if self._update_early_stop():
                break

        return self.population[0]

    def _init_population(self) -> None:
        self._log("Initializing 2sEvolve population")
        baseline = self._evaluate_individual(
            self.cfg.baseline_presolve_code,
            self.cfg.baseline_dispatch_code,
            origin="baseline",
            dispatch_attempt=0,
        )
        self.population.append(baseline)

        # Generate initial presolve bundles up to n_presolve_init.
        self._generate_presolve_init_bundles(
            target_count=self.cfg.n_presolve_init,
            origin_prefix="init_presolve",
        )

        if not self.population:
            raise RuntimeError("Failed to initialize any 2sEvolve individuals")

        # Enforce minimum presolve-method diversity and per-method caps.
        self.population = self._enforce_presolve_diversity(self.population)
        self._supplement_presolve_methods_if_needed()

        self.population = dedupe_population(self.population)[: self.cfg.pop_size]
        sort_population(self.population)

    def _generate_presolve_init_bundles(
        self,
        target_count: int,
        origin_prefix: str,
        start_index: int = 1,
    ) -> int:
        """Generate up to *target_count* new presolve+dispatch bundles.

        Presolve codes are generated in parallel; dispatch adaptation is done
        sequentially because each adaptation may consume multiple API calls.
        Returns the number of bundles successfully added to self.population.
        """
        bundle_size = 1 + self.cfg.max_dispatch_attempts
        init_count = min(
            target_count,
            self._remaining_api_budget() // max(bundle_size, 1),
        )
        if init_count <= 0:
            self._log("  No API budget for new presolve bundles")
            return 0
        if init_count < target_count:
            self._log(
                f"  Budget supports {init_count}/{target_count} new presolve bundles"
            )

        presolve_jobs = [
            (self._generate_initial_presolve, (start_index + pidx,))
            for pidx in range(init_count)
        ]
        presolve_codes = self._run_parallel(presolve_jobs, self.cfg.llm_concurrency)

        added = 0
        for offset, presolve_code in enumerate(presolve_codes):
            if presolve_code is None:
                continue
            if self.api_calls >= self.cfg.max_api_calls:
                self._log("  API budget exhausted before dispatch adaptation")
                break
            pidx = start_index + offset
            ind = self._adapt_dispatch_for_presolve(
                presolve_code,
                parent=None,
                origin=f"{origin_prefix}_{pidx}",
                group=pidx,
            )
            if ind is not None:
                self.population.append(ind)
                added += 1
        return added

    def _initialize_presolve_bundle(
        self,
        origin: str,
        group: int | None = None,
    ) -> PairIndividual | None:
        """Generate one new presolve and adapt dispatch for it.

        This is the reusable building block used both during initialization
        and when diversity enforcement needs to inject fresh presolve methods.
        """
        presolve_code = self._generate_initial_presolve(0)
        if presolve_code is None:
            return None
        if self.api_calls >= self.cfg.max_api_calls:
            self._log("  API budget exhausted before dispatch adaptation")
            return None
        return self._adapt_dispatch_for_presolve(
            presolve_code,
            parent=None,
            origin=origin,
            group=group,
        )

    def _generate_generation_offspring(
        self,
        population_snapshot: list[PairIndividual],
    ) -> list[PairIndividual]:
        # Worst-case budget: one LLM call per presolve mutation + up to
        # max_dispatch_attempts adapters; one LLM call per dispatch-only mutation.
        bundle_size = 1 + self.cfg.max_dispatch_attempts
        remaining = self._remaining_api_budget()
        dispatch_reserve = min(
            self.cfg.dispatch_offspring,
            max(0, remaining - bundle_size),
        )
        presolve_count = min(
            self.cfg.presolve_offspring,
            (remaining - dispatch_reserve) // max(bundle_size, 1),
        )
        remaining -= presolve_count * bundle_size
        dispatch_count = min(self.cfg.dispatch_offspring, remaining)
        self._log(
            f"  batch: presolve_offspring={presolve_count} "
            f"dispatch_offspring={dispatch_count}"
        )

        presolve_parents = [
            tournament_select(population_snapshot, self.cfg.tournament_size)
            for _ in range(presolve_count)
        ]
        dispatch_parents = [
            tournament_select(population_snapshot, self.cfg.tournament_size)
            for _ in range(dispatch_count)
        ]

        # Mutate presolves in parallel.
        presolve_jobs = [
            (self._mutate_presolve, (parent,)) for parent in presolve_parents
        ]
        presolve_codes = self._run_parallel(presolve_jobs, self.cfg.llm_concurrency)

        # Mutate dispatches sequentially for fixed-presolve parents.
        dispatch_specs: list[_IndividualSpec] = []
        for parent in dispatch_parents:
            if self.api_calls >= self.cfg.max_api_calls:
                self._log("  API budget exhausted before dispatch-only mutations")
                break
            tracker = self._get_or_create_learnability(parent.presolve_code)
            dispatch_code = self._mutate_dispatch(
                parent.presolve_code,
                parent,
                artifact_description=tracker.artifact_description,
                artifact_form=tracker.artifact_form,
            )
            if dispatch_code is not None:
                dispatch_specs.append(
                    _IndividualSpec(
                        presolve_code=parent.presolve_code,
                        dispatch_code=dispatch_code,
                        origin="dispatch_only_mutation",
                        dispatch_attempt=0,
                        parent_ids=(parent.id,),
                    )
                )

        # Adapt dispatch for each new presolve sequentially.
        for group, (parent, presolve_code) in enumerate(
            zip(presolve_parents, presolve_codes, strict=True),
            start=1,
        ):
            if presolve_code is None:
                continue
            if self.api_calls >= self.cfg.max_api_calls:
                self._log("  API budget exhausted during dispatch adaptation")
                break
            ind = self._adapt_dispatch_for_presolve(
                presolve_code,
                parent=parent,
                origin="presolve_mutation",
                group=group,
            )
            if ind is not None:
                dispatch_specs.append(
                    _IndividualSpec(
                        presolve_code=ind.presolve_code,
                        dispatch_code=ind.dispatch_code,
                        origin=ind.origin,
                        dispatch_attempt=ind.dispatch_attempt,
                        parent_ids=ind.parent_ids,
                        group=group,
                    )
                )

        # Evaluate all non-abandoned specs.
        if not dispatch_specs:
            return []
        evaluated = self._evaluate_specs(dispatch_specs)
        offspring: list[PairIndividual] = [
            ind
            for ind, spec in zip(evaluated, dispatch_specs, strict=True)
            if spec.origin == "dispatch_only_mutation"
        ]
        groups = sorted({spec.group for spec in dispatch_specs if spec.group is not None})
        for group in groups:
            members = [
                ind
                for ind, spec in zip(evaluated, dispatch_specs, strict=True)
                if spec.group == group
            ]
            if members:
                offspring.append(max(members, key=lambda ind: ind.fitness))
        return offspring

    def _presolve_digest(self, presolve_code: str) -> str:
        return hashlib.sha256(presolve_code.strip().encode("utf-8")).hexdigest()[:16]

    def _probe_presolve_artifact(
        self,
        presolve_code: str,
    ) -> tuple[str, str]:
        """Run presolve on the first training instance at arrival 0.

        Returns (description, form) or empty strings if presolve fails.
        """
        if not self.train_instances:
            return "", ""
        dyn_inst = self.train_instances[0]
        view = dyn_inst.view(0, dyn_inst.initial.S.copy(), [])
        result = run_presolve(
            presolve_code,
            view,
            max_artifact_bytes=2_000_000,
        )
        if not result.ok or result.artifact is None:
            return "", ""
        return result.artifact.description or "", result.artifact.form or ""

    def _get_or_create_learnability(self, presolve_code: str) -> _PresolveLearnability:
        digest = self._presolve_digest(presolve_code)
        if digest not in self._presolve_learnability:
            description, form = self._probe_presolve_artifact(presolve_code)
            self._presolve_learnability[digest] = _PresolveLearnability(
                presolve_digest=digest,
                artifact_description=description,
                artifact_form=form,
            )
        return self._presolve_learnability[digest]

    def _relative_random_gap(self, result: PairEvalResult) -> float | None:
        """Relative information gain over random artifact: (random - real) / real."""
        if (
            result.cost_random is None
            or not np.isfinite(result.cost_random)
            or not np.isfinite(result.cost_real)
            or result.cost_real <= 0
        ):
            return None
        return (result.cost_random - result.cost_real) / result.cost_real

    def _relative_shuffled_gap(self, result: PairEvalResult) -> float | None:
        """Relative information gain over shuffled artifact: (shuffled - real) / real."""
        if (
            result.cost_shuffled is None
            or not np.isfinite(result.cost_shuffled)
            or not np.isfinite(result.cost_real)
            or result.cost_real <= 0
        ):
            return None
        return (result.cost_shuffled - result.cost_real) / result.cost_real

    def _generate_initial_presolve(self, index: int) -> str | None:
        call = self._try_llm(
            build_presolve_init_prompt(self.cfg.max_helpers),
            phase=f"presolve_init_{index}",
        )
        if call is None:
            return None
        code, msg = extract_and_validate_presolve(
            call.content,
            max_helpers=self.cfg.max_helpers,
        )
        self._save_extraction(
            phase=f"presolve_init_{index}",
            call_id=call.call_id,
            ok=code is not None,
            message=msg,
            code=code,
        )
        if code is None:
            self._log(f"presolve init extraction failed: {msg}")
        return code

    def _generate_dispatch_adapter(
        self,
        presolve_code: str,
        attempt: int,
        *,
        attempt_count: int | None = None,
        artifact_description: str = "",
        artifact_form: str = "",
    ) -> str | None:
        phase = f"dispatch_adapt_{attempt}"
        call = self._try_llm(
            build_dispatch_init_prompt(
                presolve_code,
                self.cfg.max_helpers,
                attempt_index=attempt,
                attempt_count=attempt_count or self.cfg.max_dispatch_attempts,
                artifact_description=artifact_description,
                artifact_form=artifact_form,
            ),
            phase=phase,
        )
        if call is None:
            return None
        code, msg = extract_and_validate_dispatch(
            call.content,
            max_helpers=self.cfg.max_helpers,
        )
        self._save_extraction(
            phase=phase,
            call_id=call.call_id,
            ok=code is not None,
            message=msg,
            code=code,
        )
        if code is None:
            self._log(f"dispatch adaptation extraction failed: {msg}")
        return code

    def _mutate_presolve(self, parent: PairIndividual) -> str | None:
        prompt = build_presolve_mutate_prompt(
            parent.presolve_code,
            parent.result,
            self.cfg.max_helpers,
        )
        call = self._try_llm(prompt, phase="presolve_mutate")
        if call is None:
            return None
        code, msg = extract_and_validate_presolve(
            call.content,
            max_helpers=self.cfg.max_helpers,
        )
        self._save_extraction(
            phase="presolve_mutate",
            call_id=call.call_id,
            ok=code is not None,
            message=msg,
            code=code,
        )
        if code is None:
            self._log(f"presolve mutation extraction failed: {msg}")
        return code

    def _mutate_dispatch(
        self,
        presolve_code: str,
        parent: PairIndividual,
        *,
        artifact_description: str = "",
        artifact_form: str = "",
    ) -> str | None:
        prompt = build_dispatch_mutate_prompt(
            presolve_code,
            parent.dispatch_code,
            parent.result,
            self.cfg.max_helpers,
            artifact_description=artifact_description,
            artifact_form=artifact_form,
        )
        call = self._try_llm(prompt, phase="dispatch_mutate")
        if call is None:
            return None
        code, msg = extract_and_validate_dispatch(
            call.content,
            max_helpers=self.cfg.max_helpers,
        )
        self._save_extraction(
            phase="dispatch_mutate",
            call_id=call.call_id,
            ok=code is not None,
            message=msg,
            code=code,
        )
        if code is None:
            self._log(f"dispatch mutation extraction failed: {msg}")
        return code

    def _adapt_dispatch_for_presolve(
        self,
        presolve_code: str,
        parent: PairIndividual | None,
        origin: str,
        *,
        group: int | None = None,
    ) -> PairIndividual | None:
        """Sequentially adapt dispatchers for a fixed presolve with early stopping.

        Returns the best individual found, or None if the presolve is abandoned
        because it never demonstrated sufficient information value.
        """
        tracker = self._get_or_create_learnability(presolve_code)
        if tracker.abandoned:
            self._log(f"  presolve already abandoned (digest={tracker.presolve_digest})")
            return None

        artifact_description, artifact_form = (
            tracker.artifact_description,
            tracker.artifact_form,
        )
        presolve_id = parent.id if parent is not None else 0
        parent_ids = (presolve_id,) if presolve_id else ()

        best_individual: PairIndividual | None = None
        best_cost = float("inf")

        self._log(
            f"  adapting dispatch for presolve digest={tracker.presolve_digest} "
            f"(min={self.cfg.min_dispatch_attempts}, max={self.cfg.max_dispatch_attempts}, "
            f"patience={self.cfg.dispatch_adapt_patience})"
        )

        while tracker.should_continue(
            self.cfg.min_dispatch_attempts,
            self.cfg.max_dispatch_attempts,
            self.cfg.dispatch_adapt_patience,
        ):
            if self.api_calls >= self.cfg.max_api_calls:
                self._log("  API budget exhausted during dispatch adaptation")
                break

            attempt = tracker.attempts + 1
            dispatch_code = self._generate_dispatch_adapter(
                presolve_code,
                attempt,
                attempt_count=self.cfg.max_dispatch_attempts,
                artifact_description=artifact_description,
                artifact_form=artifact_form,
            )
            if dispatch_code is None:
                # Count a failed extraction as an attempt with no improvement.
                tracker.record_attempt(float("inf"), None, None)
                continue

            ind = self._evaluate_individual(
                presolve_code,
                dispatch_code,
                origin=origin,
                dispatch_attempt=attempt,
                parent_ids=parent_ids,
            )

            random_gap = self._relative_random_gap(ind.result)
            shuffled_gap = self._relative_shuffled_gap(ind.result)
            improved = tracker.record_attempt(
                ind.result.cost_real,
                random_gap,
                shuffled_gap,
            )

            self._log(
                f"    attempt {attempt}: cost={ind.result.cost_real:,.2f} "
                f"random_gap={_fmt_gap(random_gap)} shuffled_gap={_fmt_gap(shuffled_gap)} "
                f"best_random_gap={_fmt_gap(tracker.best_random_gap)} "
                f"improved={improved}"
            )

            if ind.result.cost_real < best_cost - self.cfg.early_stop_tol:
                best_cost = ind.result.cost_real
                best_individual = ind

        # Final learnability verdict.
        if not tracker.is_learnable(
            self.cfg.min_random_info_gain,
            self.cfg.random_info_gain_growth,
        ):
            tracker.abandoned = True
            self._log(
                f"  presolve abandoned: best relative random_gap "
                f"{tracker.best_random_gap:.4f} "
                f"below threshold "
                f"{tracker.random_gap_threshold(self.cfg.min_random_info_gain, self.cfg.random_info_gain_growth):.4f}"
            )
            if best_individual is not None:
                # Keep it in the pool but mark it as failed usage for selection.
                best_individual.result.cost_real = float("inf")
                best_individual.result.usage_passed = False
            return best_individual

        self._log(
            f"  presolve learnable: best relative random_gap "
            f"{tracker.best_random_gap:.4f} "
            f"above threshold "
            f"{tracker.random_gap_threshold(self.cfg.min_random_info_gain, self.cfg.random_info_gain_growth):.4f}"
        )
        return best_individual

    def _evaluate_individual(
        self,
        presolve_code: str,
        dispatch_code: str,
        *,
        origin: str,
        dispatch_attempt: int,
        parent_ids: tuple[int, ...] = (),
    ) -> PairIndividual:
        spec = _IndividualSpec(
            presolve_code=presolve_code,
            dispatch_code=dispatch_code,
            origin=origin,
            dispatch_attempt=dispatch_attempt,
            parent_ids=parent_ids,
        )
        return self._evaluate_specs([spec])[0]

    def _evaluate_specs(self, specs: list[_IndividualSpec]) -> list[PairIndividual]:
        if not specs:
            return []
        individuals = [
            PairIndividual(
                id=self.ids.next(),
                presolve_code=spec.presolve_code,
                dispatch_code=spec.dispatch_code,
                generation=self.iteration,
                origin=spec.origin,
                dispatch_attempt=spec.dispatch_attempt,
                parent_ids=spec.parent_ids,
            )
            for spec in specs
        ]
        jobs = [(self._evaluate_preallocated, (ind,)) for ind in individuals]
        self._run_parallel(jobs, self.cfg.eval_concurrency)
        for ind in individuals:
            if ind.result is None:
                message = "evaluation task ended without a result"
                ind.result = PairEvalResult(
                    presolve_code=ind.presolve_code,
                    dispatch_code=ind.dispatch_code,
                    name=f"2sevolve_{ind.id}",
                    cost_real=float("inf"),
                    n_arrivals=0,
                    n_split_orders=0,
                    n_fictitious_units=0,
                    avg_boxes_per_order=0.0,
                    warnings=[message],
                    error=message,
                )
                self._save_individual(ind)
        return individuals

    def _evaluate_preallocated(self, ind: PairIndividual) -> PairIndividual:
        try:
            result = evaluate_dynamic_pair(
                ind.presolve_code,
                ind.dispatch_code,
                self.train_instances,
                self.cfg.eval_seeds,
                name=f"2sevolve_{ind.id}",
                cache=self.cache,
                usage_gate=self.cfg.usage_gate,
                dlp_costs=self.dlp_costs,
                epoch=self.cfg.epoch,
                timeout_seconds=self.cfg.evaluation_timeout_seconds,
            )
        except Exception as exc:
            message = f"evaluation worker failed: {exc}"
            result = PairEvalResult(
                presolve_code=ind.presolve_code,
                dispatch_code=ind.dispatch_code,
                name=f"2sevolve_{ind.id}",
                cost_real=float("inf"),
                n_arrivals=0,
                n_split_orders=0,
                n_fictitious_units=0,
                avg_boxes_per_order=0.0,
                warnings=[message],
                error=message,
            )
        ind.result = result
        self._save_individual(ind)
        log_msg = (
            f"  eval #{ind.id} attempt={ind.dispatch_attempt} cost={result.cost_real:,.2f} "
            f"usage={result.usage_passed}"
        )
        if result.error:
            log_msg += f" error={result.error[:200]}"
        elif result.warnings:
            log_msg += f" warnings={'; '.join(result.warnings)[:200]}"
        self._log(log_msg)
        return ind

    def _run_parallel(
        self,
        jobs: list[tuple[Any, tuple[Any, ...]]],
        max_workers: int,
    ) -> list[Any]:
        if not jobs:
            return []
        if max_workers <= 1 or len(jobs) == 1:
            results = []
            for func, args in jobs:
                try:
                    results.append(func(*args))
                except Exception as exc:
                    self._log(f"  [PARALLEL TASK FAIL] {func.__name__}: {exc}")
                    results.append(None)
            return results

        results: list[Any] = [None] * len(jobs)
        with ThreadPoolExecutor(max_workers=min(max_workers, len(jobs))) as executor:
            future_to_index = {
                executor.submit(func, *args): index
                for index, (func, args) in enumerate(jobs)
            }
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                try:
                    results[index] = future.result()
                except Exception as exc:
                    func = jobs[index][0]
                    self._log(f"  [PARALLEL TASK FAIL] {func.__name__}: {exc}")
        return results

    def _remaining_api_budget(self) -> int:
        with self._api_lock:
            return max(0, self.cfg.max_api_calls - self.api_calls)

    def _select_survivors(
        self,
        previous: list[PairIndividual],
        offspring: list[PairIndividual],
    ) -> list[PairIndividual]:
        """Protect previous elites, then fill remaining slots by global fitness."""
        old_ranked = dedupe_population(previous)
        protected = old_ranked[: min(self.cfg.elite_size, self.cfg.pop_size)]
        ranked_pool = dedupe_population([*previous, *offspring])
        survivors = list(protected)
        seen = {ind.code_key for ind in survivors}
        for ind in ranked_pool:
            if ind.code_key in seen:
                continue
            survivors.append(ind)
            seen.add(ind.code_key)
            if len(survivors) >= self.cfg.pop_size:
                break
        sort_population(survivors)
        return survivors

    def _enforce_presolve_diversity(
        self,
        population: list[PairIndividual],
    ) -> list[PairIndividual]:
        """Cap each presolve method and ensure minimum presolve-method diversity.

        If *min_presolve_methods* is configured, each distinct presolve digest
        keeps at most ``pop_size // min_presolve_methods`` top-fitness individuals.
        The global best individual is always preserved, even if its presolve is
        over-represented.
        """
        n = self.cfg.min_presolve_methods
        if n <= 0:
            return list(population)

        cap = max(1, self.cfg.pop_size // n)
        groups: dict[str, list[PairIndividual]] = {}
        for ind in population:
            digest = self._presolve_digest(ind.presolve_code)
            groups.setdefault(digest, []).append(ind)

        # Always keep the global best, regardless of caps.
        best = min(population, key=lambda ind: ind.result.cost_real)
        best_digest = self._presolve_digest(best.presolve_code)

        result: list[PairIndividual] = []
        for digest, inds in groups.items():
            sort_population(inds)
            if digest == best_digest:
                # Reserve a slot for the global best, then cap the rest.
                kept = [inds[0]]
                kept.extend(inds[1:cap])
            else:
                kept = inds[:cap]
            result.extend(kept)

        # Deduplicate and re-sort.
        result = dedupe_population(result)
        sort_population(result)
        return result

    def _supplement_presolve_methods_if_needed(self) -> None:
        """If too few presolve methods survive diversity enforcement, generate more.

        This repeatedly calls the init bundle generator until we either reach
        the required number of distinct presolve methods or run out of API budget.
        """
        n = self.cfg.min_presolve_methods
        if n <= 0:
            return

        bundle_size = 1 + self.cfg.max_dispatch_attempts
        for round_idx in range(10):  # safety bound
            digests = {
                self._presolve_digest(ind.presolve_code)
                for ind in self.population
            }
            missing = n - len(digests)
            if missing <= 0:
                break
            budget = self._remaining_api_budget()
            if budget < bundle_size:
                self._log(
                    f"  Cannot supplement presolve methods: need {bundle_size} "
                    f"API calls, have {budget}"
                )
                break
            self._log(
                f"  Presolve diversity supplement round {round_idx + 1}: "
                f"have {len(digests)}/{n} presolve methods, generating {missing} more"
            )
            added = self._generate_presolve_init_bundles(
                target_count=missing,
                origin_prefix=f"diversity_supplement_r{round_idx + 1}",
                start_index=1,
            )
            if added == 0:
                break
            # Re-apply diversity caps after supplementing.
            self.population = self._enforce_presolve_diversity(self.population)

        digests = {
            self._presolve_digest(ind.presolve_code)
            for ind in self.population
        }
        if len(digests) < n:
            self._log(
                f"  Warning: only {len(digests)}/{n} presolve methods available "
                f"after supplementation"
            )

    def _record_validation(self) -> None:
        if not self.val_instances or not self.population:
            return
        best = self.population[0]
        result = evaluate_dynamic_pair(
            best.presolve_code,
            best.dispatch_code,
            self.val_instances,
            self.cfg.eval_seeds,
            name=f"2sevolve_validation_gen_{self.iteration}",
            cache=self.val_cache,
            run_counterfactuals=False,
            dlp_costs=self.val_dlp_costs,
            epoch=self.cfg.epoch,
            timeout_seconds=self.cfg.evaluation_timeout_seconds,
        )
        record = {
            "iteration": self.iteration,
            "individual_id": best.id,
            "cost": result.cost_real,
            "regret": result.regret,
            "error": result.error,
        }
        self.validation_history.append(record)
        self._log(f"  validation cost={result.cost_real:,.2f}")

    def _current_stop_cost(self) -> float:
        if self.validation_history:
            return float(self.validation_history[-1]["cost"])
        return float(self.population[0].result.cost_real)

    def _prime_early_stop(self) -> None:
        self.best_stop_cost = self._current_stop_cost()
        self.iters_without_improvement = 0

    def _update_early_stop(self) -> bool:
        if self.cfg.early_stop_patience is None:
            return False
        current = self._current_stop_cost()
        if current < self.best_stop_cost - self.cfg.early_stop_tol:
            self.best_stop_cost = current
            self.iters_without_improvement = 0
        else:
            self.iters_without_improvement += 1
        if (
            self.iteration >= self.cfg.early_stop_min_iters
            and self.iters_without_improvement >= self.cfg.early_stop_patience
        ):
            source = "validation" if self.validation_history else "training"
            self._log(
                f"[EARLY STOP] No {source} improvement for "
                f"{self.iters_without_improvement} generations."
            )
            return True
        return False

    def _llm(
        self,
        prompt: str,
        *,
        phase: str,
        temperature: float | None = None,
    ) -> _LLMCallResult:
        with self._api_lock:
            if self.api_calls >= self.cfg.max_api_calls:
                raise RuntimeError("API call budget exhausted")
            self.api_calls += 1
            call_id = self.api_calls
            iteration = self.iteration
        t0 = time.perf_counter()
        extra: dict[str, Any] = {
            "timeout": self.cfg.llm_timeout_seconds,
            "return_details": True,
        }
        if self.cfg.model.lower().startswith("deepseek"):
            extra["thinking"] = {"type": "enabled"}
        try:
            details = get_response(
                prompt,
                backend=self.cfg.backend,
                model=self.cfg.model,
                temperature=self.cfg.temperature if temperature is None else temperature,
                max_tokens=self.cfg.max_tokens,
                **extra,
            )
            if not isinstance(details, LLMResponse):
                raise TypeError(f"Expected LLMResponse, got {type(details).__name__}")
        except Exception as exc:
            record = {
                "call_id": call_id,
                "iteration": iteration,
                "phase": phase,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "error": str(exc),
                "model": self.cfg.model,
                "backend": self.cfg.backend,
            }
            with self._api_lock:
                self.llm_log.append(record)
            self._save_llm_call(record, prompt=prompt, details=None)
            raise
        elapsed = time.perf_counter() - t0
        record = {
            "call_id": call_id,
            "iteration": iteration,
            "phase": phase,
            "elapsed_sec": round(elapsed, 2),
            "prompt_length": len(prompt),
            "response_length": len(details.content),
            "reasoning_length": len(details.reasoning_content),
            "finish_reason": details.finish_reason,
            "usage": details.usage,
            "max_tokens": self.cfg.max_tokens,
            "timeout_seconds": self.cfg.llm_timeout_seconds,
            "empty_final_content": not bool(details.content.strip()),
            "model": self.cfg.model,
            "backend": self.cfg.backend,
        }
        with self._api_lock:
            self.llm_log.append(record)
        self._save_llm_call(record, prompt=prompt, details=details)
        self._log(
            f"  LLM #{call_id} {phase} took {elapsed:.1f}s "
            f"finish={details.finish_reason} reasoning_chars={len(details.reasoning_content)} "
            f"content_chars={len(details.content)}"
        )
        return _LLMCallResult(content=details.content, call_id=call_id)

    def _try_llm(
        self,
        prompt: str,
        *,
        phase: str,
        temperature: float | None = None,
    ) -> _LLMCallResult | None:
        try:
            call = self._llm(prompt, phase=phase, temperature=temperature)
            if not call.content.strip():
                self._log(
                    f"  [LLM FAIL] {phase}: empty final content; inspect "
                    "reasoning.txt, raw_response.json, and finish_reason"
                )
                return None
            return call
        except Exception as exc:
            self._log(f"  [LLM FAIL] {phase}: {exc}")
            return None

    def _save_llm_call(
        self,
        record: dict[str, Any],
        *,
        prompt: str,
        details: LLMResponse | None,
    ) -> None:
        if self.cfg.checkpoint_dir is None:
            return
        call_id = int(record["call_id"])
        phase = str(record["phase"])
        call_dir = self.cfg.checkpoint_dir / "llm_raw" / f"{call_id:04d}_{phase}"
        call_dir.mkdir(parents=True, exist_ok=True)
        (call_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        (call_dir / "response.txt").write_text(
            details.content if details is not None else "",
            encoding="utf-8",
        )
        (call_dir / "reasoning.txt").write_text(
            details.reasoning_content if details is not None else "",
            encoding="utf-8",
        )
        if details is not None:
            with open(call_dir / "raw_response.json", "w", encoding="utf-8") as f:
                json.dump(details.raw, f, indent=2, default=str)
        with open(call_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, default=str)

    def _save_extraction(
        self,
        *,
        phase: str,
        call_id: int,
        ok: bool,
        message: str,
        code: str | None,
        index: int = 0,
    ) -> None:
        if self.cfg.checkpoint_dir is None:
            return
        stem = f"{call_id:04d}_{phase}_{index:02d}"
        out_dir = self.cfg.checkpoint_dir / "extracted"
        meta = {
            "call_id": call_id,
            "phase": phase,
            "index": index,
            "ok": ok,
            "message": message,
            "code_path": f"{stem}.py" if code is not None else None,
        }
        if code is not None:
            (out_dir / f"{stem}.py").write_text(code, encoding="utf-8")
        with open(out_dir / f"{stem}.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=str)

    def _save_individual(self, ind: PairIndividual) -> None:
        if self.cfg.checkpoint_dir is None:
            return
        out_dir = self.cfg.checkpoint_dir / "individuals" / f"{ind.id:05d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "presolve.py").write_text(ind.presolve_code, encoding="utf-8")
        (out_dir / "dispatch.py").write_text(ind.dispatch_code, encoding="utf-8")
        meta = {
            "id": ind.id,
            "origin": ind.origin,
            "generation": ind.generation,
            "parent_ids": list(ind.parent_ids),
            "dispatch_attempt": ind.dispatch_attempt,
            "result": asdict(ind.result) if ind.result else None,
        }
        with open(out_dir / "result.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=str)

    def _save_checkpoint(self) -> None:
        if self.cfg.checkpoint_dir is None:
            return
        data = {
            "iteration": self.iteration,
            "api_calls": self.api_calls,
            "config": {
                "pop_size": self.cfg.pop_size,
                "n_presolve_init": self.cfg.n_presolve_init,
                "min_presolve_methods": self.cfg.min_presolve_methods,
                "max_iters": self.cfg.max_iters,
                "max_api_calls": self.cfg.max_api_calls,
                "dispatch_attempts": self.cfg.dispatch_attempts,
                "presolve_offspring": self.cfg.presolve_offspring,
                "dispatch_offspring": self.cfg.dispatch_offspring,
                "llm_concurrency": self.cfg.llm_concurrency,
                "eval_concurrency": self.cfg.eval_concurrency,
                "elite_size": self.cfg.elite_size,
                "eval_seeds": self.cfg.eval_seeds,
                "evaluation_timeout_seconds": self.cfg.evaluation_timeout_seconds,
                "early_stop_patience": self.cfg.early_stop_patience,
                "early_stop_min_iters": self.cfg.early_stop_min_iters,
                "early_stop_tol": self.cfg.early_stop_tol,
                "backend": self.cfg.backend,
                "model": self.cfg.model,
                "temperature": self.cfg.temperature,
                "max_tokens": self.cfg.max_tokens,
                "llm_timeout_seconds": self.cfg.llm_timeout_seconds,
                "max_helpers": self.cfg.max_helpers,
                "usage_gate": self.cfg.usage_gate,
                "dlp_regret_enabled": self.cfg.dlp_regret_enabled,
                "baseline_name": self.cfg.baseline_name,
            },
            "population": [
                {
                    "id": ind.id,
                    "origin": ind.origin,
                    "generation": ind.generation,
                    "parent_ids": list(ind.parent_ids),
                    "dispatch_attempt": ind.dispatch_attempt,
                    "presolve_code": ind.presolve_code,
                    "dispatch_code": ind.dispatch_code,
                    "result": asdict(ind.result) if ind.result else None,
                }
                for ind in self.population
            ],
            "validation_history": self.validation_history,
            "early_stopping": {
                "best_cost": self.best_stop_cost,
                "iterations_without_improvement": self.iters_without_improvement,
            },
        }
        path = self.cfg.checkpoint_dir / "summary.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)
        with self._api_lock:
            llm_log = sorted(self.llm_log, key=lambda item: int(item["call_id"]))
        if llm_log:
            with open(self.cfg.checkpoint_dir / "llm_log.json", "w", encoding="utf-8") as f:
                json.dump(llm_log, f, indent=2, default=str)

    def _log(self, msg: str) -> None:
        with self._log_lock:
            if self.cfg.verbose:
                print(msg)
