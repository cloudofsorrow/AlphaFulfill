"""Bounded-channel EoH-style evolution for v7 (forked from v6).

v6/v7 differences from v4 (wall-clock optimizations, behavior preserved):
1. Dispatch adaptation generates/evaluates candidates in parallel batches
   instead of a strictly serial LLM -> eval loop, and multiple presolve
   groups are adapted concurrently.
2. Dispatch-only mutations are issued in parallel (they are independent).
3. The best individual returned by dispatch adaptation is no longer
   re-evaluated, and an in-memory evaluation cache keyed by
   (presolve_digest, dispatch_digest) skips duplicate evaluations.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import random
import shutil
import uuid
import threading
import time
from functools import partial
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from static.src.evolve_v7.baselines import SCORE_DISPATCH, SIMPLE_PRESOLVE
from static.src.evolve_v7.code_extractor import (
    extract_and_validate_dispatch,
    extract_and_validate_presolve,
)
from static.src.evolve_v7.consistency_checker import check_population
from static.src.evolve_v7.evaluator import PresolveCache, code_digest, evaluate_pair
from static.src.evolve_v7.interface import run_presolve
from static.src.evolve_v7.population import IdFactory, dedupe_population, sort_population, tournament_select
from static.src.evolve_v7.prompts import (
    build_dispatch_init_prompt,
    build_dispatch_mutate_prompt,
    build_presolve_init_prompt,
    build_presolve_mutate_prompt,
)
from static.src.evolve_v7.types import PairEvalResult, PairIndividual
from static.src.scenarios.jasin_sinha import Instance
from static.src.utils.consistency_tags import (
    ConsistencyTagIndex,
    active_tags as active_consistency_tags,
    deactivate_tag_dicts as deactivate_consistency_tag_dicts,
    inherit_tags as inherit_consistency_tags,
    normalize_tags as normalize_consistency_tags,
    upsert_issue_tag,
    write_individual_consistency_tags,
)
from static.src.utils.human_tags import (
    HumanTagIndex,
    active_tags,
    deactivate_tag_dicts,
    inherit_tags,
    normalize_tags,
    write_individual_tags,
)
from static.src.utils.llm_client import LLMResponse, get_response, trace_transport
from experiment_store import (EventLog, atomic_json, commit_checkpoint, latest_checkpoint,
    read_json, sha256, text_hash, utc_now, verify_events)


def _fmt_gap(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}"


def _result_from_dict(data: dict[str, Any] | None) -> PairEvalResult | None:
    """Rebuild a PairEvalResult from its JSON-serialized dictionary form."""
    if data is None:
        return None
    return PairEvalResult(**data)


_ARTIFACT_ID_RE = re.compile(r"Artifact\s*\(\s*id\s*=\s*[\"']([^\"']+)[\"']")
def _artifact_id_of_code(presolve_code: str) -> str:
    """Extract the Artifact id literal from presolve code (cheap, no execution)."""
    match = _ARTIFACT_ID_RE.search(presolve_code)
    return match.group(1) if match else "?"


@dataclass
class V4EoHConfig:
    """Configuration for bounded-channel evolution."""

    pop_size: int = 6
    n_presolve_init: int = 1
    min_presolve_methods: int = 0
    presolve_init_guidance: str = "guided"  # "guided" assigns one direction per init call; "free" gives none
    max_iters: int = 5
    max_api_calls: int = 30
    # Dispatch adaptation samples per presolve per session, generated as one
    # parallel batch. Attempts are independent (no feedback between them), so
    # a single batch is the whole adaptation.
    dispatch_adapt_batch_size: int = 4
    adapt_concurrency: int = 4
    min_random_info_gain: float = 0.005
    random_info_gain_growth: float = 0.001
    presolve_offspring: int = 4
    dispatch_offspring: int = 4
    llm_concurrency: int = 8
    eval_concurrency: int = 4

    elite_size: int = 2
    tournament_size: int = 3
    # Multi-objective survivor selection. With the default ("cost",) and
    # tol 0 the behavior is byte-identical to the legacy single-objective
    # cost sort. With more objectives (any of "cost", "dispatch_time",
    # "presolve_time") and tol > 0, survivors after elite protection are
    # filled by fuzzy Pareto fronts: A dominates B iff A is no worse than
    # B*(1+tol) on every objective and strictly better than B*(1-tol) on at
    # least one — i.e. cost may regress within tol if times clearly improve.
    select_objectives: tuple[str, ...] = ("cost",)
    select_tol: float = 0.0
    eval_seeds: list[int] = field(default_factory=lambda: [101])
    evaluation_timeout_seconds: float | None = 600.0
    early_stop_patience: int | None = 3
    early_stop_min_iters: int = 3
    early_stop_tol: float = 1e-6
    early_stop_relative_tol: float = 0.0
    backend: str = "api"
    model: str = "deepseek-v4-pro"
    temperature: float = 0.9
    max_tokens: int = 80000
    llm_timeout_seconds: float = 600.0
    llm_max_retries: int = 10
    reasoning_effort: str = "high"
    thinking_budget: int | None = None
    stream: bool = False
    # None means no artificial source-structure cap. Safety validation still
    # rejects dangerous imports and calls in the extractor.
    max_helpers: int | None = None
    usage_gate: bool = False
    dlp_regret_enabled: bool = False
    # How much dispatch-stage visibility presolve prompts get:
    # "none" (metrics only), "contract" (dispatch behavior summary), or
    # "code" (summary plus the currently paired dispatch code).
    presolve_dispatch_context: str = "contract"
    # Post-generation intent-vs-implementation consistency checker. Runs after
    # each generation over the whole population, in parallel (batch <= 16),
    # with an independent model at temperature 0. Does not consume the
    # evolution API-call budget.
    consistency_checker_enabled: bool = True
    checker_model: str = "gpt-6.1-sol"
    checker_batch_size: int = 16
    # Reserved: when True, individuals judged inconsistent go through a repair
    # stage after the verdict. The repair stage is not implemented yet.
    checker_repair_enabled: bool = False
    # Hard-rule list injected verbatim into every generation prompt. Each run
    # keeps its own evolving copy at <run_dir>/rules.md (see rules_base.md).
    rules_path: Path | None = None
    checkpoint_dir: Path | None = None
    verbose: bool = True
    baseline_name: str = "simple_non_dlp"
    baseline_presolve_code: str = SIMPLE_PRESOLVE
    baseline_dispatch_code: str = SCORE_DISPATCH


class GeneratedCode(str):
    """A normal source string carrying its exact generating call through batching."""
    def __new__(cls, value, call_id=None):
        code = super().__new__(cls, value)
        code.call_id = call_id
        return code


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
    human_tags: list[dict[str, Any]] = field(default_factory=list)
    consistency_tags: list[dict[str, Any]] = field(default_factory=list)
    review_metadata: dict[str, Any] = field(default_factory=dict)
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
    artifact_id: str = ""
    artifact_description: str = ""
    artifact_form: str = ""
    attempt_records: list[dict[str, Any]] = field(default_factory=list)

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

    def is_learnable(self, min_gain: float, growth: float) -> bool:
        """Return True if the presolve has demonstrated enough information value."""
        if self.abandoned:
            return False
        threshold = self.random_gap_threshold(min_gain, growth)
        # best_random_gap is already a relative gap: (cost_random - cost_real) / cost_real.
        return self.best_random_gap > threshold

    def failure_mode(self) -> str:
        """Classify why this presolve failed the learnability standard."""
        if self.best_random_gap == float("-inf"):
            return "all_attempts_crashed"
        if self.best_random_gap < -0.001:
            return "artifact_harmful_negative_gap"
        if self.best_random_gap < 0.001:
            return "artifact_ignored_gap_near_zero"
        return "weak_signal_below_threshold"


class BoundedChannelEoHEngine:
    """Small v4 engine with fixed-presolve dispatch adaptation."""

    def __init__(
        self,
        cfg: V4EoHConfig,
        train_instances: list[Instance],
        *,
        val_instances: list[Instance] | None = None,
        dlp_costs: dict[int, float] | None = None,
        val_dlp_costs: dict[int, float] | None = None,
    ):
        if cfg.dispatch_adapt_batch_size < 1:
            raise ValueError("dispatch_adapt_batch_size must be at least 1")
        if cfg.adapt_concurrency < 1:
            raise ValueError("adapt_concurrency must be at least 1")
        if cfg.llm_max_retries < 1:
            raise ValueError("llm_max_retries must be at least 1")
        if cfg.min_presolve_methods < 0:
            raise ValueError("min_presolve_methods cannot be negative")
        if cfg.min_presolve_methods > 0 and cfg.pop_size // cfg.min_presolve_methods < 1:
            raise ValueError("pop_size too small for requested min_presolve_methods")
        if cfg.presolve_offspring < 0 or cfg.dispatch_offspring < 0:
            raise ValueError("offspring counts cannot be negative")
        if cfg.llm_concurrency < 1 or cfg.eval_concurrency < 1:
            raise ValueError("concurrency values must be at least 1")
        if cfg.presolve_dispatch_context not in ("none", "contract", "code"):
            raise ValueError("presolve_dispatch_context must be one of: none, contract, code")
        self.cfg = cfg
        self.events = EventLog(cfg.checkpoint_dir) if cfg.checkpoint_dir else None
        self._checkpoint_phase = "working"
        self._code_calls: dict[str, list[int]] = {}
        self._individual_code_sources: dict[int, dict] = {}
        self._eval_cache_sources: dict[tuple[str, str], int] = {}
        self.train_instances = train_instances
        self.val_instances = val_instances or []
        self.dlp_costs = dlp_costs or {}
        self.val_dlp_costs = val_dlp_costs or {}
        self.cache = PresolveCache(cfg.checkpoint_dir / "presolve_cache" if cfg.checkpoint_dir else None)
        self.val_cache = PresolveCache(
            cfg.checkpoint_dir / "validation_cache" if cfg.checkpoint_dir else None
        )
        self.ids = IdFactory()
        self.population: list[PairIndividual] = []
        self.api_calls = 0
        self.iteration = 0
        self.llm_log: list[dict[str, Any]] = []
        self.validation_history: list[dict[str, Any]] = []
        # One record per presolve adaptation-session verdict (see
        # _record_presolve_verdict); persisted in summary.json and
        # presolve_history.json for post-hoc effectiveness analysis.
        self.presolve_history: list[dict[str, Any]] = []
        # One entry per generation consistency-check batch; persisted in
        # summary.json (trimmed) and consistency/gen_XXX.json (full).
        self.consistency_history: list[dict[str, Any]] = []
        self.human_review_rounds: list[dict[str, Any]] = []
        self.merged_from_runs: list[dict[str, Any]] = []
        self.best_stop_cost = float("inf")
        self.best_stop_objectives: dict[str, float] = {}
        self.iters_without_improvement = 0
        self._api_lock = threading.Lock()
        self._llm_slots = threading.BoundedSemaphore(cfg.llm_concurrency)
        self._log_lock = threading.Lock()
        self._id_lock = threading.Lock()
        self._eval_cache_lock = threading.Lock()
        # (presolve_digest, dispatch_digest) -> PairEvalResult as plain dict.
        self._eval_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._presolve_learnability: dict[str, _PresolveLearnability] = {}
        # Hard rules injected into every generation prompt (empty = disabled).
        self._rules_text = ""
        if cfg.rules_path is not None:
            self._rules_text = Path(cfg.rules_path).read_text(encoding="utf-8")
        # One snapshot per generation: population diversity and offspring mix.
        self.generation_stats: list[dict[str, Any]] = []
        # Authentication and authorization failures cannot recover through
        # evolutionary retries.  Record them across parallel jobs so a run
        # never reaches a misleading baseline-only "completed" result.
        self._fatal_llm_error: str | None = None
        if cfg.checkpoint_dir:
            cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            (cfg.checkpoint_dir / "llm_raw").mkdir(parents=True, exist_ok=True)
            (cfg.checkpoint_dir / "extracted").mkdir(parents=True, exist_ok=True)
            (cfg.checkpoint_dir / "individuals").mkdir(parents=True, exist_ok=True)

    def resume(self) -> bool:
        """Restore engine state from the latest checkpoint if available.

        Returns True when a checkpoint was successfully loaded, False otherwise.
        """
        if self.cfg.checkpoint_dir is None:
            self._log("No checkpoint_dir configured; cannot resume.")
            return False

        root = self.cfg.checkpoint_dir
        try:
            data, checkpoint_path = latest_checkpoint(root)
        except FileNotFoundError:
            if not (root / "manifest.json").is_file():
                return False
            # A first attempt interrupted before generation zero committed.
            # Restart initialization, retaining all spent calls and reserved IDs.
            data = {}
            checkpoint_path = None
        if data.get("runtime_state") is not None:
            cache_files = data["runtime_state"].get("presolve_cache_sha256", {})
            for relative, expected in cache_files.items():
                if not (root / relative).is_file() or sha256(root / relative) != expected:
                    raise ValueError(f"checkpoint presolve cache changed: {relative}")
            for label in ("presolve_cache", "validation_cache"):
                for path in (root / label).glob("*.pkl"):
                    relative = str(path.relative_to(root))
                    if relative not in cache_files:
                        archive = root / "recovery" / ("cache-" + uuid.uuid4().hex) / relative
                        archive.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(path), archive)
                        if self.events:
                            self.events.append("uncommitted_cache_archived", path=relative,
                                               archive=str(archive.relative_to(root)))
        self._checkpoint_phase = data.get("checkpoint_phase", "legacy")
        state = data.get("runtime_state", {})
        self._presolve_learnability = {
            key: _PresolveLearnability(**value)
            for key, value in state.get("presolve_learnability", {}).items()}
        self._eval_cache = {tuple(row["key"]): row["result"] for row in state.get("eval_cache", [])}
        self._eval_cache_sources = {tuple(row["key"]): row["id"] for row in state.get("eval_cache_sources", [])}
        self._code_calls = state.get("code_calls", {})
        self._individual_code_sources = {int(k): v for k, v in state.get("individual_code_sources", {}).items()}
        if "dlp_costs" in state:
            self.dlp_costs = {int(k): v for k, v in state["dlp_costs"].items()}
            self.val_dlp_costs = {int(k): v for k, v in state["val_dlp_costs"].items()}
        if "numpy_random" in state:
            rng = state["numpy_random"]
            np.random.set_state((rng[0], np.array(rng[1], dtype=np.uint32), rng[2], rng[3], rng[4]))
        if "python_random" in state:
            def tuples(x):
                return tuple(tuples(v) for v in x) if isinstance(x, list) else x
            random.setstate(tuples(state["python_random"]))
        self.iteration = data.get("iteration", 0)
        self.api_calls = data.get("api_calls", 0)
        self.validation_history = data.get("validation_history", [])
        self.presolve_history = data.get("presolve_history", [])
        self.generation_stats = data.get("generation_stats", [])
        self.consistency_history = data.get("consistency_history", [])
        self.human_review_rounds = data.get("human_review_rounds", [])
        self.merged_from_runs = data.get("merged_from_runs", [])

        early_stop = data.get("early_stopping", {}) or {}
        self.best_stop_cost = early_stop.get("best_cost", float("inf"))
        self.best_stop_objectives = early_stop.get("best_objectives", {})
        self.iters_without_improvement = early_stop.get(
            "iterations_without_improvement", 0
        )

        self.population = []
        max_id = 0
        for ind_data in data.get("population", []):
            result = _result_from_dict(ind_data.get("result"))
            ind = PairIndividual(
                id=ind_data["id"],
                presolve_code=ind_data["presolve_code"],
                dispatch_code=ind_data["dispatch_code"],
                result=result,
                generation=ind_data.get("generation", 0),
                parent_ids=tuple(ind_data.get("parent_ids", [])),
                origin=ind_data.get("origin", "init"),
                dispatch_attempt=ind_data.get("dispatch_attempt", 0),
                human_tags=normalize_tags(ind_data.get("human_tags", [])),
                consistency_tags=normalize_consistency_tags(ind_data.get("consistency_tags", [])),
                review_metadata=copy.deepcopy(
                    ind_data.get("review_metadata")
                    or {
                        key: ind_data[key]
                        for key in ("source_run", "source_id")
                        if key in ind_data
                    }
                ),
            )
            self.population.append(ind)
            if ind.id > max_id:
                max_id = ind.id

        # Retain reservations and costs made AFTER the last complete checkpoint.
        disk_ids = [int(p.name) for p in (root / "individuals").iterdir() if p.is_dir() and p.name.isdigit()]
        self.ids._next = max([max_id, state.get("ids_next", 0), *disk_ids])
        self.llm_log = []
        for meta in sorted((root / "llm_raw").glob("*/meta.json")):
            record = read_json(meta)
            self.llm_log.append(record)
            self.api_calls = max(self.api_calls, int(record["call_id"]))
        self.llm_log.sort(key=lambda r: r["call_id"])
        reserved_ids = [int(p.name.split("_", 1)[0]) for p in (root / "llm_raw").iterdir()
                        if p.is_dir() and p.name.split("_", 1)[0].isdigit()]
        self.api_calls = max([self.api_calls, *reserved_ids])
        if self.events:
            self.events.append("checkpoint_restored", path=str(checkpoint_path.relative_to(root)) if checkpoint_path else None,
                               iteration=self.iteration, api_calls=self.api_calls, ids_next=self.ids._next)
        sort_population(self.population)
        self._log(
            f"Resumed from checkpoint: iteration={self.iteration}, "
            f"api_calls={self.api_calls}, population={len(self.population)}"
        )
        if self.population and self.events:
            applied = {r.get("event_sha256") for r in self.human_review_rounds}
            by_id = {ind.id: ind for ind in self.population}
            for event in verify_events(root):
                if event["type"] != "human_review" or event["sha256"] in applied:
                    continue
                payload = event["payload"]
                if payload["generation"] != self.iteration:
                    raise ValueError("pending human review refers to a different recovered generation")
                for identifier, tags in payload.get("tag_updates", {}).items():
                    if int(identifier) not in by_id:
                        raise ValueError(f"review candidate is missing from checkpoint: {identifier}")
                    by_id[int(identifier)].human_tags = normalize_tags(tags)
                self.human_review_rounds.append({**payload, "event_seq": event["seq"], "event_sha256": event["sha256"]})
                self.events.append("human_review_replayed", source_event_sha256=event["sha256"])
        if self.population:
            # Rebuild mutable views after rolling back an interrupted generation,
            # even when the remaining API budget is already zero.
            self._checkpoint_phase = "generation_complete"
            for ind in self.population:
                self._save_individual(ind)
            self._save_checkpoint()
        return True

    def run(self) -> PairIndividual:
        if not self.population:
            self._checkpoint_phase = "working"
            self._init_population()
            self._raise_if_fatal_llm_error()
            self._record_generation_stats([])
            self._record_validation()
            self._prime_early_stop()
            self._save_checkpoint()
            self._run_consistency_checks()
            self._checkpoint_phase = "generation_complete"
            self._save_checkpoint()

        if self.api_calls >= self.cfg.max_api_calls:
            self._log("API call budget already exhausted.")
            if not self.population:
                raise RuntimeError("No population and no API budget available.")
            sort_population(self.population)
            return self.population[0]

        start_iter = self.iteration + 1
        for it in range(start_iter, self.cfg.max_iters + 1):
            if self.api_calls >= self.cfg.max_api_calls:
                self._log("API call budget exhausted.")
                break
            self.iteration = it
            self._checkpoint_phase = "working"
            if self.events:
                self.events.append("generation_started", iteration=it, population_ids=[i.id for i in self.population])
            self._log(f"\n=== v7 generation {it}/{self.cfg.max_iters} ===")
            previous_population = list(self.population)
            offspring = self._generate_generation_offspring(previous_population)
            self._raise_if_fatal_llm_error()
            self.population = self._select_survivors(previous_population, offspring)
            # Preserve presolve-method diversity without changing _select_survivors.
            self.population = self._enforce_presolve_diversity(self.population)
            self._supplement_presolve_methods_if_needed()
            self._drop_nonviable()
            self.population = dedupe_population(self.population)[: self.cfg.pop_size]
            sort_population(self.population)
            self._log(
                f"best cost={self.population[0].result.cost_real:,.2f} "
                f"usage={self.population[0].result.usage_passed}"
            )
            self._log_presolve_stats()
            self._record_generation_stats(offspring)
            self._record_validation()
            self._save_checkpoint()
            self._run_consistency_checks()
            stopped = self._update_early_stop()
            self._checkpoint_phase = "generation_complete"
            self._save_checkpoint()
            if stopped:
                break

        return self.population[0]

    def _init_population(self) -> None:
        self._log("Initializing v7 population")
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
            raise RuntimeError("Failed to initialize any v4 individuals")

        # Enforce minimum presolve-method diversity and per-method caps.
        self.population = self._enforce_presolve_diversity(self.population)
        self._supplement_presolve_methods_if_needed()
        self._drop_nonviable()

        self.population = dedupe_population(self.population)[: self.cfg.pop_size]
        sort_population(self.population)

    def _generate_presolve_init_bundles(
        self,
        target_count: int,
        origin_prefix: str,
        start_index: int = 1,
    ) -> int:
        """Generate up to *target_count* new presolve+dispatch bundles.

        Presolve codes are generated in parallel; each presolve then gets one
        parallel batch of dispatch adaptations. Returns the number of bundles
        successfully added to self.population.
        """
        bundle_size = 1 + self.cfg.dispatch_adapt_batch_size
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

        if self.api_calls >= self.cfg.max_api_calls:
            self._log("  API budget exhausted before dispatch adaptation")
            return 0
        # Adapt dispatch for each new presolve concurrently (deduped by digest).
        adapt_jobs = []
        seen_digests: set[str] = set()
        for offset, presolve_code in enumerate(presolve_codes):
            if presolve_code is None:
                continue
            digest = self._presolve_digest(presolve_code)
            if digest in seen_digests:
                continue
            seen_digests.add(digest)
            pidx = start_index + offset
            adapt_jobs.append(
                (
                    partial(
                        self._adapt_dispatch_for_presolve,
                        presolve_code,
                        None,
                        f"{origin_prefix}_{pidx}",
                        group=pidx,
                    ),
                    (),
                )
            )
        adapted = self._run_parallel(adapt_jobs, self.cfg.adapt_concurrency)
        added = 0
        for ind in adapted:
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
        # Human/consistency-directed mutations occupy the configured offspring
        # slots.  They do not create extra slots, so treatment and control arms
        # retain the same per-generation generation-call ceiling.
        bundle_size = 1 + self.cfg.dispatch_adapt_batch_size
        tagged_parents = self._active_tagged_parents(population_snapshot)
        remaining = self._remaining_api_budget()
        dispatch_slots = min(self.cfg.dispatch_offspring, remaining)
        presolve_slots = min(
            self.cfg.presolve_offspring,
            max(0, remaining - dispatch_slots) // max(bundle_size, 1),
        )
        remaining -= presolve_slots * bundle_size + dispatch_slots
        mandatory_presolve = min(len(tagged_parents), presolve_slots)
        mandatory_dispatch = min(len(tagged_parents), dispatch_slots)

        if (tagged_parents and
                (mandatory_presolve < len(tagged_parents) or mandatory_dispatch < len(tagged_parents))):
            self._log(
                "  [TAG WARN] offspring slots cannot mutate every active-tagged "
                f"individual in both branches: tagged={len(tagged_parents)} "
                f"presolve_slots={mandatory_presolve} dispatch_slots={mandatory_dispatch}"
            )
        random_presolve = presolve_slots - mandatory_presolve
        random_dispatch = dispatch_slots - mandatory_dispatch

        presolve_parents = tagged_parents[:mandatory_presolve]
        presolve_parents.extend(
            tournament_select(population_snapshot, self.cfg.tournament_size)
            for _ in range(random_presolve)
        )
        dispatch_parents = tagged_parents[:mandatory_dispatch]
        dispatch_parents.extend(
            tournament_select(population_snapshot, self.cfg.tournament_size)
            for _ in range(random_dispatch)
        )
        self._log(
            f"  batch: presolve_offspring={len(presolve_parents)} "
            f"dispatch_offspring={len(dispatch_parents)} "
            f"(human_tagged={len(tagged_parents)}, mandatory_presolve={mandatory_presolve}, "
            f"mandatory_dispatch={mandatory_dispatch})"
        )

        # Mutate presolves in parallel.
        presolve_jobs = [
            (self._mutate_presolve, (parent,)) for parent in presolve_parents
        ]
        presolve_codes = self._run_parallel(presolve_jobs, self.cfg.llm_concurrency)

        # Pre-create learnability trackers sequentially (the artifact probe result
        # is cached per digest), then issue dispatch-only mutations in parallel.
        trackers = [
            self._get_or_create_learnability(parent.presolve_code)
            for parent in dispatch_parents
        ]
        if not dispatch_parents or self.api_calls >= self.cfg.max_api_calls:
            if dispatch_parents:
                self._log("  API budget exhausted before dispatch-only mutations")
            dispatch_codes: list[str | None] = [None] * len(dispatch_parents)
        else:
            dispatch_jobs = [
                (
                    partial(
                        self._mutate_dispatch,
                        parent.presolve_code,
                        parent,
                        artifact_description=tracker.artifact_description,
                        artifact_form=tracker.artifact_form,
                    ),
                    (),
                )
                for parent, tracker in zip(dispatch_parents, trackers, strict=True)
            ]
            dispatch_codes = self._run_parallel(dispatch_jobs, self.cfg.llm_concurrency)
        dispatch_specs: list[_IndividualSpec] = []
        for parent, dispatch_code in zip(dispatch_parents, dispatch_codes, strict=True):
            if dispatch_code is not None:
                pending_human = self._pending_human_tags(parent.human_tags)
                pending_consistency = self._pending_consistency_tags(parent.consistency_tags)
                dispatch_specs.append(
                    _IndividualSpec(
                        presolve_code=parent.presolve_code,
                        dispatch_code=dispatch_code,
                        origin=(
                            "human_tag_dispatch_mutation"
                            if pending_human
                            else (
                                "consistency_fix_dispatch_mutation"
                                if pending_consistency
                                else "dispatch_only_mutation"
                            )
                        ),
                        dispatch_attempt=0,
                        parent_ids=(parent.id,),
                        human_tags=self._inherit_human_tags(parent),
                        consistency_tags=self._inherit_consistency_tags(parent),
                        review_metadata=self._inherit_review_metadata(parent),
                    )
                )

        # Adapt dispatch for each new presolve concurrently (deduped by digest).
        # Adapted individuals are already evaluated inside the adaptation loop,
        # so they enter the offspring pool directly without re-evaluation.
        if self.api_calls >= self.cfg.max_api_calls:
            self._log("  API budget exhausted during dispatch adaptation")
            adapted: list[PairIndividual | None] = []
        else:
            adapt_jobs = []
            seen_digests: set[str] = set()
            for group, (parent, presolve_code) in enumerate(
                zip(presolve_parents, presolve_codes, strict=True),
                start=1,
            ):
                if presolve_code is None:
                    continue
                digest = self._presolve_digest(presolve_code)
                if digest in seen_digests:
                    continue
                seen_digests.add(digest)
                adapt_jobs.append(
                    (
                        partial(
                            self._adapt_dispatch_for_presolve,
                            presolve_code,
                            parent,
                            (
                                "human_tag_presolve_mutation"
                                if self._pending_human_tags(parent.human_tags)
                                else (
                                    "consistency_fix_presolve_mutation"
                                    if self._pending_consistency_tags(parent.consistency_tags)
                                    else "presolve_mutation"
                                )
                            ),
                            group=group,
                        ),
                        (),
                    )
                )
            adapted = self._run_parallel(adapt_jobs, self.cfg.adapt_concurrency)

        offspring: list[PairIndividual] = [ind for ind in adapted if ind is not None]
        if dispatch_specs:
            offspring.extend(self._evaluate_specs(dispatch_specs))
        return offspring

    def _active_tagged_parents(
        self,
        population_snapshot: list[PairIndividual],
    ) -> list[PairIndividual]:
        """Return current population members carrying active human or consistency tags."""
        tagged = [
            ind
            for ind in population_snapshot
            if self._pending_human_tags(ind.human_tags)
            or self._pending_consistency_tags(ind.consistency_tags)
        ]
        sort_population(tagged)
        return tagged

    def _presolve_digest(self, presolve_code: str) -> str:
        return hashlib.sha256(presolve_code.strip().encode("utf-8")).hexdigest()[:16]

    def _probe_presolve_artifact(
        self,
        presolve_code: str,
    ) -> tuple[str, str, str]:
        """Run presolve on the first training instance to extract artifact metadata.

        Returns (id, description, form) or empty strings if presolve fails.
        """
        if not self.train_instances:
            return "", "", ""
        result = run_presolve(
            presolve_code,
            self.train_instances[0],
            max_artifact_bytes=2_000_000,
        )
        if not result.ok or result.artifact is None:
            return "", "", ""
        artifact = result.artifact
        return artifact.id or "", artifact.description or "", artifact.form or ""

    def _get_or_create_learnability(self, presolve_code: str) -> _PresolveLearnability:
        digest = self._presolve_digest(presolve_code)
        if digest not in self._presolve_learnability:
            artifact_id, description, form = self._probe_presolve_artifact(presolve_code)
            self._presolve_learnability[digest] = _PresolveLearnability(
                presolve_digest=digest,
                artifact_id=artifact_id,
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
            build_presolve_init_prompt(
                self.cfg.max_helpers,
                dispatch_context=self.cfg.presolve_dispatch_context,
                rules_text=self._rules_text,
                guidance=self.cfg.presolve_init_guidance,
                direction_index=index,
            ),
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
        return GeneratedCode(code, call.call_id) if code is not None else None

    def _generate_dispatch_adapter(
        self,
        presolve_code: str,
        attempt: int,
        *,
        attempt_count: int | None = None,
        artifact_description: str = "",
        artifact_form: str = "",
        parent_tags: list[dict[str, Any]] | None = None,
        parent_consistency_tags: list[dict[str, Any]] | None = None,
    ) -> str | None:
        phase = f"dispatch_adapt_{attempt}"
        call = self._try_llm(
            build_dispatch_init_prompt(
                presolve_code,
                self.cfg.max_helpers,
                attempt_index=attempt,
                attempt_count=attempt_count or self.cfg.dispatch_adapt_batch_size,
                artifact_description=artifact_description,
                artifact_form=artifact_form,
                rules_text=self._rules_text,
                human_tags=self._pending_human_tags(parent_tags),
                consistency_tags=self._pending_consistency_tags(parent_consistency_tags),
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
        return GeneratedCode(code, call.call_id) if code is not None else None

    def _inherit_human_tags(self, parent: PairIndividual | None) -> list[dict[str, Any]]:
        """Deep-copy a parent's human review tags for an offspring spec."""
        if parent is None:
            return []
        return inherit_tags(parent.human_tags)

    def _inherit_consistency_tags(self, parent: PairIndividual | None) -> list[dict[str, Any]]:
        """Deep-copy a parent's checker-raised consistency tags for an offspring spec."""
        if parent is None:
            return []
        return inherit_consistency_tags(parent.consistency_tags)

    def _pending_human_tags(self, tags: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        """Return only unresolved tags for prompt injection."""
        return active_tags(tags)

    def _pending_consistency_tags(self, tags: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        """Return only unresolved consistency tags for prompt injection."""
        return active_consistency_tags(tags)

    def _inherit_review_metadata(self, parent: PairIndividual | None) -> dict[str, Any]:
        """Deep-copy source-review metadata for descendants."""
        if parent is None:
            return {}
        return copy.deepcopy(parent.review_metadata)

    def _mutate_presolve(self, parent: PairIndividual) -> str | None:
        prompt = build_presolve_mutate_prompt(
            parent.presolve_code,
            parent.result,
            self.cfg.max_helpers,
            dispatch_context=self.cfg.presolve_dispatch_context,
            parent_dispatch_code=parent.dispatch_code,
            rules_text=self._rules_text,
            human_tags=self._pending_human_tags(parent.human_tags),
            consistency_tags=self._pending_consistency_tags(parent.consistency_tags),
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
        return GeneratedCode(code, call.call_id) if code is not None else None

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
            rules_text=self._rules_text,
            human_tags=self._pending_human_tags(parent.human_tags),
            consistency_tags=self._pending_consistency_tags(parent.consistency_tags),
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
        return GeneratedCode(code, call.call_id) if code is not None else None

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
            f"(one batch of {self.cfg.dispatch_adapt_batch_size} independent samples)"
        )

        # Adaptation is a single parallel batch of independent dispatch samples:
        # an attempt's prompt contains only its own index, never previous
        # results, so sequential "keep trying while improving" batches add no
        # information. One batch is the whole adaptation.
        batch_size = min(
            self.cfg.dispatch_adapt_batch_size,
            self._remaining_api_budget(),
        )
        if batch_size <= 0:
            self._log("  API budget exhausted before dispatch adaptation")
            return None
        base_attempt = tracker.attempts
        batch_jobs = [
            (
                partial(
                    self._generate_dispatch_adapter,
                    presolve_code,
                    base_attempt + offset + 1,
                    attempt_count=self.cfg.dispatch_adapt_batch_size,
                    artifact_description=artifact_description,
                    artifact_form=artifact_form,
                    parent_tags=self._inherit_human_tags(parent),
                    parent_consistency_tags=self._inherit_consistency_tags(parent),
                ),
                (),
            )
            for offset in range(batch_size)
        ]
        batch_codes = self._run_parallel(batch_jobs, self.cfg.llm_concurrency)

        batch_specs = [
            _IndividualSpec(
                presolve_code=presolve_code,
                dispatch_code=code,
                origin=origin,
                dispatch_attempt=base_attempt + offset + 1,
                parent_ids=parent_ids,
                human_tags=self._inherit_human_tags(parent),
                consistency_tags=self._inherit_consistency_tags(parent),
                review_metadata=self._inherit_review_metadata(parent),
            )
            for offset, code in enumerate(batch_codes)
            if code is not None
        ]
        batch_evaluated = iter(self._evaluate_specs(batch_specs))

        for offset, dispatch_code in enumerate(batch_codes):
            attempt = base_attempt + offset + 1
            if dispatch_code is None:
                # Count a failed extraction as an attempt with no improvement.
                tracker.record_attempt(float("inf"), None, None)
                tracker.attempt_records.append(
                    {
                        "attempt": attempt,
                        "individual_id": None,
                        "cost_real": None,
                        "random_gap": None,
                        "shuffled_gap": None,
                        "error": "code extraction failed",
                    }
                )
                continue

            ind = next(batch_evaluated)

            random_gap = self._relative_random_gap(ind.result)
            shuffled_gap = self._relative_shuffled_gap(ind.result)
            improved = tracker.record_attempt(
                ind.result.cost_real,
                random_gap,
                shuffled_gap,
            )
            tracker.attempt_records.append(
                {
                    "attempt": attempt,
                    "individual_id": ind.id,
                    "cost_real": (
                        ind.result.cost_real
                        if np.isfinite(ind.result.cost_real)
                        else None
                    ),
                    "random_gap": random_gap,
                    "shuffled_gap": shuffled_gap,
                    "error": ind.result.error,
                }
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
            self._record_presolve_verdict(tracker, parent, origin, learnable=False)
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

        self._record_presolve_verdict(tracker, parent, origin, learnable=True)
        self._log(
            f"  presolve learnable: best relative random_gap "
            f"{tracker.best_random_gap:.4f} "
            f"above threshold "
            f"{tracker.random_gap_threshold(self.cfg.min_random_info_gain, self.cfg.random_info_gain_growth):.4f}"
        )
        return best_individual

    def _record_presolve_verdict(
        self,
        tracker: _PresolveLearnability,
        parent: PairIndividual | None,
        origin: str,
        *,
        learnable: bool,
    ) -> None:
        """Append a structured per-presolve verdict record to presolve_history.

        These records feed post-hoc evolution-effectiveness analysis (see
        static/scripts/old/presolve_eff_check.py for the offline equivalent).
        """
        parent_digest = None
        parent_artifact_id = ""
        if parent is not None:
            parent_digest = self._presolve_digest(parent.presolve_code)
            parent_tracker = self._presolve_learnability.get(parent_digest)
            if parent_tracker is not None:
                parent_artifact_id = parent_tracker.artifact_id
        if tracker.artifact_id and parent_artifact_id:
            artifact_id_changed: bool | None = tracker.artifact_id != parent_artifact_id
        else:
            artifact_id_changed = None

        errors = [r["error"] for r in tracker.attempt_records if r.get("error")]
        dominant_error = max(set(errors), key=errors.count) if errors else None

        threshold = tracker.random_gap_threshold(
            self.cfg.min_random_info_gain, self.cfg.random_info_gain_growth
        )
        record = {
            "generation": self.iteration,
            "origin": origin,
            "presolve_digest": tracker.presolve_digest,
            "artifact_id": tracker.artifact_id,
            "parent_digest": parent_digest,
            "parent_artifact_id": parent_artifact_id or None,
            "artifact_id_changed": artifact_id_changed,
            "n_attempts": tracker.attempts,
            "best_cost": tracker.best_cost if np.isfinite(tracker.best_cost) else None,
            "best_random_gap": (
                tracker.best_random_gap if tracker.best_random_gap > float("-inf") else None
            ),
            "best_shuffled_gap": (
                tracker.best_shuffled_gap if tracker.best_shuffled_gap > float("-inf") else None
            ),
            "threshold": threshold,
            "learnable": learnable,
            "failure_mode": None if learnable else tracker.failure_mode(),
            "dominant_error": dominant_error,
            "attempts": list(tracker.attempt_records),
        }
        self.presolve_history.append(record)
        if self.events:
            self.events.append("presolve_verdict", **record)
        self._log(
            f"  presolve verdict: digest={tracker.presolve_digest} "
            f"artifact_id={tracker.artifact_id or '?'} attempts={tracker.attempts} "
            f"learnable={learnable}"
            + ("" if learnable else f" failure_mode={record['failure_mode']}")
        )

    def _log_presolve_stats(self) -> None:
        """Log cumulative presolve-verdict statistics for the run so far."""
        if not self.presolve_history:
            return
        verdicts = self.presolve_history
        n_fail = sum(1 for r in verdicts if not r["learnable"])
        mode_counts: dict[str, int] = {}
        for r in verdicts:
            if r["failure_mode"]:
                mode_counts[r["failure_mode"]] = mode_counts.get(r["failure_mode"], 0) + 1
        modes = ", ".join(f"{k}={v}" for k, v in sorted(mode_counts.items())) or "-"
        self._log(
            f"  presolve stats: {n_fail}/{len(verdicts)} adaptation sessions failed "
            f"({n_fail / len(verdicts):.3f}); failure modes: {modes}"
        )

    def _record_generation_stats(self, offspring: list[PairIndividual]) -> None:
        """Snapshot population diversity and offspring mix for this generation."""
        digests = {self._presolve_digest(ind.presolve_code) for ind in self.population}
        artifact_ids = sorted(
            {_artifact_id_of_code(ind.presolve_code) for ind in self.population}
        )
        costs = [
            ind.result.cost_real
            for ind in self.population
            if ind.result is not None and np.isfinite(ind.result.cost_real)
        ]
        by_origin: dict[str, int] = {}
        for ind in offspring:
            key = ind.origin.rsplit("_", 1)[0] if ind.origin.startswith("init_presolve_") else ind.origin
            by_origin[key] = by_origin.get(key, 0) + 1
        stat = {
            "iteration": self.iteration,
            "population_size": len(self.population),
            "distinct_presolve": len(digests),
            "distinct_artifact_ids": len(artifact_ids),
            "artifact_ids": artifact_ids,
            "cost_min": min(costs) if costs else None,
            "cost_max": max(costs) if costs else None,
            "n_offspring": len(offspring),
            "offspring_by_origin": by_origin,
        }
        self.generation_stats.append(stat)
        self._log(
            f"  diversity: distinct_presolve={stat['distinct_presolve']} "
            f"artifact_ids={stat['distinct_artifact_ids']} "
            f"pop_cost_spread={stat['cost_min']:.0f}..{stat['cost_max']:.0f}"
            if costs
            else f"  diversity: distinct_presolve={stat['distinct_presolve']} "
            f"artifact_ids={stat['distinct_artifact_ids']} (no finite costs)"
        )
        if self._pareto_active():
            objs = self._current_stop_objectives()
            parts = " ".join(f"{name}_best={value:.4g}" for name, value in objs.items())
            self._log(f"  objectives: cost_best={self._current_stop_cost():.2f} {parts}")

    def _run_consistency_checks(self) -> None:
        """Audit every population individual with the independent checker model.

        Runs after each generation (and once after initialization). Checker
        calls use ``cfg.checker_model`` at temperature 0 and never count
        against the evolution API-call budget. Failures are logged, never
        raised.
        """
        if not self.cfg.consistency_checker_enabled or not self.population:
            return
        # The baseline pair is trusted hand-written reference code; auditing it
        # every generation only adds noise to the report.
        to_check = [ind for ind in self.population if ind.origin != "baseline"]
        if not to_check:
            return
        t0 = time.perf_counter()
        try:
            records = check_population(
                to_check,
                model=self.cfg.checker_model,
                backend=self.cfg.backend,
                batch_size=self.cfg.checker_batch_size,
                timeout=self.cfg.llm_timeout_seconds,
                trace_dir=(self.cfg.checkpoint_dir / "checker_calls" / f"gen_{self.iteration:05d}") if self.cfg.checkpoint_dir else None,
            )
        except Exception as exc:
            self._log(f"  [CHECKER FAIL] generation {self.iteration}: {exc}")
            return
        elapsed = time.perf_counter() - t0
        inconsistent = [
            r for r in records
            if r.get("parse_ok")
            and (r.get("presolve_consistent") is False or r.get("dispatch_consistent") is False)
        ]
        failed = [r for r in records if not r.get("parse_ok")]
        self._log(
            f"  consistency check gen {self.iteration}: "
            f"{len(records) - len(inconsistent) - len(failed)} consistent, "
            f"{len(inconsistent)} inconsistent, {len(failed)} unparsed/failed "
            f"(model={self.cfg.checker_model}, {elapsed:.1f}s)"
        )
        entry = {
            "iteration": self.iteration,
            "checker_model": self.cfg.checker_model,
            "records": records,
        }
        self.consistency_history.append(entry)
        if self.cfg.checkpoint_dir is not None:
            out_dir = self.cfg.checkpoint_dir / "consistency"
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(out_dir / f"gen_{self.iteration:03d}.json", "w", encoding="utf-8") as f:
                json.dump(entry, f, indent=2, default=str)
        if self._apply_checker_tag_deactivations(records):
            self._save_checkpoint()
        if self._upsert_consistency_issue_tags(records):
            self._save_checkpoint()
        if self.cfg.checker_repair_enabled and inconsistent:
            self._repair_inconsistent(inconsistent)

    def _apply_checker_tag_deactivations(self, records: list[dict[str, Any]]) -> bool:
        """Deactivate active human/consistency tags only when the checker says to do so."""
        by_id = {ind.id: ind for ind in self.population}
        changed_any = False
        for record in records:
            if not record.get("parse_ok"):
                continue
            ind = by_id.get(int(record.get("individual_id", -1)))
            if ind is None:
                continue
            for tag_attr, verdict_key, deactivate in (
                ("human_tags", "human_tag_verdicts", deactivate_tag_dicts),
                ("consistency_tags", "consistency_tag_verdicts", deactivate_consistency_tag_dicts),
            ):
                tags = getattr(ind, tag_attr)
                if not tags:
                    continue
                verdicts = [
                    item for item in record.get(verdict_key, [])
                    if isinstance(item, dict) and item.get("deactivate") is True
                ]
                if not verdicts:
                    continue
                tag_ids = {str(item.get("tag_id", "")).strip() for item in verdicts}
                tag_ids.discard("")
                reasons = {
                    str(item.get("tag_id", "")).strip(): str(item.get("reason", "")).strip()
                    for item in verdicts
                    if str(item.get("tag_id", "")).strip()
                }
                updated, changed = deactivate(
                    tags,
                    tag_ids,
                    by=f"checker:{self.cfg.checker_model}",
                    reason_by_id=reasons,
                )
                if changed:
                    setattr(ind, tag_attr, updated)
                    changed_any = True
                    self._save_individual(ind)
                    self._log(
                        f"  {tag_attr} deactivated by checker for individual {ind.id}: {changed}"
                    )
        return changed_any

    def _upsert_consistency_issue_tags(self, records: list[dict[str, Any]]) -> bool:
        """Attach/refresh consistency-fix tags from the latest audit records.

        Only parsed records create tags: judge call failures (parse_ok=False,
        e.g. network outages) are ignored, never treated as inconsistencies.
        """
        by_id = {ind.id: ind for ind in self.population}
        changed_any = False
        for record in records:
            if not record.get("parse_ok"):
                continue
            p_ok = record.get("presolve_consistent")
            d_ok = record.get("dispatch_consistent")
            if p_ok is not False and d_ok is not False:
                continue
            ind = by_id.get(int(record.get("individual_id", -1)))
            if ind is None:
                continue
            scope = "both" if (p_ok is False and d_ok is False) else (
                "presolve" if p_ok is False else "dispatch"
            )
            issues = [
                *(f"[presolve] {t}" for t in (record.get("presolve_issues") or [])),
                *(f"[dispatch] {t}" for t in (record.get("dispatch_issues") or [])),
            ]
            if not issues:
                issues = ["checker flagged inconsistency without details"]
            updated, tag_id, created = upsert_issue_tag(
                ind.consistency_tags,
                scope=scope,
                issues=issues,
                by=f"checker:{self.cfg.checker_model}",
            )
            ind.consistency_tags = updated
            changed_any = True
            self._save_individual(ind)
            self._log(
                f"  consistency tag {'created' if created else 'refreshed'} "
                f"for individual {ind.id}: {tag_id} (scope={scope})"
            )
        return changed_any

    def _repair_inconsistent(self, records: list[dict[str, Any]]) -> None:
        """Repair stage for individuals judged inconsistent. Reserved, not implemented."""
        ids = [r["individual_id"] for r in records]
        self._log(
            f"  [CHECKER] repair enabled but not implemented yet; "
            f"skipping repair for individuals {ids}"
        )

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
            human_tags=[],
            review_metadata={},
        )
        return self._evaluate_specs([spec])[0]

    @staticmethod
    def _pair_cache_key(presolve_code: str, dispatch_code: str) -> tuple[str, str]:
        return (code_digest(presolve_code), code_digest(dispatch_code))

    def _eval_cache_get(
        self,
        presolve_code: str,
        dispatch_code: str,
    ) -> PairEvalResult | None:
        """Return a deep-copied cached evaluation result, or None."""
        key = self._pair_cache_key(presolve_code, dispatch_code)
        with self._eval_cache_lock:
            data = self._eval_cache.get(key)
        if data is None:
            return None
        return PairEvalResult(**copy.deepcopy(data))

    def _eval_cache_put(
        self,
        presolve_code: str,
        dispatch_code: str,
        result: PairEvalResult,
    ) -> None:
        key = self._pair_cache_key(presolve_code, dispatch_code)
        with self._eval_cache_lock:
            self._eval_cache.setdefault(key, asdict(result))

    def _evaluate_specs(self, specs: list[_IndividualSpec]) -> list[PairIndividual]:
        if not specs:
            return []
        individuals: list[PairIndividual] = []
        pending: list[PairIndividual] = []
        for spec in specs:
            with self._id_lock:
                ind_id = self.ids.next()
                if self.cfg.checkpoint_dir:
                    (self.cfg.checkpoint_dir / "individuals" / f"{ind_id:05d}").mkdir(exist_ok=False)
            ind = PairIndividual(
                id=ind_id,
                presolve_code=spec.presolve_code,
                dispatch_code=spec.dispatch_code,
                generation=self.iteration,
                origin=spec.origin,
                dispatch_attempt=spec.dispatch_attempt,
                parent_ids=spec.parent_ids,
                human_tags=normalize_tags(spec.human_tags),
                consistency_tags=normalize_consistency_tags(spec.consistency_tags),
                review_metadata=copy.deepcopy(spec.review_metadata),
            )
            self._save_individual(ind)  # durable reservation before evaluating generated code
            cached = self._eval_cache_get(spec.presolve_code, spec.dispatch_code)
            if cached is not None:
                cached.name = f"v4_{ind.id}"
                ind.result = cached
                key = self._pair_cache_key(spec.presolve_code, spec.dispatch_code)
                ind.review_metadata["evaluation_cache_source_id"] = self._eval_cache_sources.get(key)
                self._save_individual(ind)
                self._log(
                    f"  eval #{ind.id} attempt={ind.dispatch_attempt} "
                    f"cost={cached.cost_real:,.2f} usage={cached.usage_passed} (cache hit)"
                )
            else:
                pending.append(ind)
            individuals.append(ind)
        jobs = [(self._evaluate_preallocated, (ind,)) for ind in pending]
        self._run_parallel(jobs, self.cfg.eval_concurrency)
        for ind in pending:
            if ind.result is None:
                message = "evaluation task ended without a result"
                ind.result = PairEvalResult(
                    presolve_code=ind.presolve_code,
                    dispatch_code=ind.dispatch_code,
                    name=f"v4_{ind.id}",
                    cost_real=float("inf"),
                    n_arrivals=0,
                    n_split_orders=0,
                    n_fictitious_units=0,
                    avg_boxes_per_order=0.0,
                    warnings=[message],
                    error=message,
                )
                self._save_individual(ind)
            else:
                self._eval_cache_put(ind.presolve_code, ind.dispatch_code, ind.result)
                self._eval_cache_sources.setdefault(self._pair_cache_key(ind.presolve_code, ind.dispatch_code), ind.id)
        return individuals

    def _evaluate_preallocated(self, ind: PairIndividual) -> PairIndividual:
        try:
            result = evaluate_pair(
                ind.presolve_code,
                ind.dispatch_code,
                self.train_instances,
                self.cfg.eval_seeds,
                trace_path=(self.cfg.checkpoint_dir / "individuals" / f"{ind.id:05d}" / "evaluations.jsonl") if self.cfg.checkpoint_dir else None,
                name=f"v4_{ind.id}",
                cache=self.cache,
                usage_gate=self.cfg.usage_gate,
                dlp_costs=self.dlp_costs,
                timeout_seconds=self.cfg.evaluation_timeout_seconds,
            )
        except Exception as exc:
            message = f"evaluation worker failed: {exc}"
            result = PairEvalResult(
                presolve_code=ind.presolve_code,
                dispatch_code=ind.dispatch_code,
                name=f"v4_{ind.id}",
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

    @staticmethod
    def _is_viable(ind: PairIndividual) -> bool:
        """Only successfully evaluated individuals may occupy population slots."""
        return ind.result is not None and math.isfinite(ind.result.cost_real)

    def _select_survivors(
        self,
        previous: list[PairIndividual],
        offspring: list[PairIndividual],
    ) -> list[PairIndividual]:
        """Protect previous elites, then fill remaining slots.

        Non-viable individuals (no result or non-finite cost, i.e. crashed
        evaluations, usage-gate failures, non-learnable presolves) are
        excluded from both elite protection and the fill pool — even when
        fewer than ``pop_size`` viable individuals remain. The last resort
        is keeping them only when no viable individual exists at all.

        Legacy mode (default): fill by global fitness (cost). Multi-objective
        mode (``select_objectives`` has >1 entries and ``select_tol`` > 0):
        fill by fuzzy Pareto fronts over the configured objectives, so a
        slightly worse cost within ``select_tol`` can be traded for clearly
        better secondary objectives (e.g. dispatch/presolve runtime).
        """
        viable_previous = [ind for ind in previous if self._is_viable(ind)]
        viable_offspring = [ind for ind in offspring if self._is_viable(ind)]
        dropped = (len(previous) - len(viable_previous)) + (len(offspring) - len(viable_offspring))
        if dropped:
            self._log(
                f"  selection: excluded {dropped} non-viable individuals (non-finite cost)"
            )
        if not viable_previous and not viable_offspring:
            viable_previous, viable_offspring = list(previous), list(offspring)
        old_ranked = dedupe_population(viable_previous)
        protected = old_ranked[: min(self.cfg.elite_size, self.cfg.pop_size)]
        ranked_pool = dedupe_population([*viable_previous, *viable_offspring])
        survivors = list(protected)
        seen = {ind.code_key for ind in survivors}
        ordered = ranked_pool
        if self._pareto_active():
            self._backfill_objectives(ranked_pool)
            ordered = self._pareto_order(ranked_pool)
        for ind in ordered:
            if ind.code_key in seen:
                continue
            survivors.append(ind)
            seen.add(ind.code_key)
            if len(survivors) >= self.cfg.pop_size:
                break
        sort_population(survivors)
        return survivors

    def _drop_nonviable(self) -> None:
        """Drop non-viable individuals from the population (init/supplement path).

        New presolve bundles enter the population directly without passing
        ``_select_survivors``; drop any that failed evaluation so broken code
        never occupies a population slot. Keeps the population unchanged when
        no viable individual exists at all.
        """
        viable = [ind for ind in self.population if self._is_viable(ind)]
        if viable and len(viable) < len(self.population):
            self._log(
                f"  dropped {len(self.population) - len(viable)} non-viable "
                "individuals from population"
            )
            self.population = viable

    _OBJECTIVE_GETTERS = {
        "cost": lambda res: res.cost_real,
        "dispatch_time": lambda res: res.dispatch_time_sec,
        "presolve_time": lambda res: res.presolve_time_sec,
    }

    def _pareto_active(self) -> bool:
        objectives = [o for o in self.cfg.select_objectives if o != "cost"]
        return bool(objectives) and self.cfg.select_tol > 0

    def _objective_vector(self, ind: PairIndividual) -> list[float]:
        """Objective values (minimization); missing metrics become +inf."""
        vec: list[float] = []
        for name in self.cfg.select_objectives:
            getter = self._OBJECTIVE_GETTERS.get(name)
            if getter is None:
                raise ValueError(f"unknown select objective: {name!r}")
            value = getter(ind.result) if ind.result is not None else None
            vec.append(float("inf") if value is None else float(value))
        return vec

    @staticmethod
    def _fuzzy_dominates(av: list[float], bv: list[float], tol: float) -> bool:
        """A dominates B iff no worse than B*(1+tol) everywhere and strictly
        better than B*(1-tol) on at least one objective. Non-finite values
        (failed evaluations) are always worse than finite ones; two non-finite
        values tie on that objective."""
        strictly_better = False
        for a, b in zip(av, bv):
            a_finite = math.isfinite(a)
            b_finite = math.isfinite(b)
            if not b_finite:
                if a_finite:
                    strictly_better = True
                continue
            if not a_finite:
                return False
            scale = max(abs(b), 1e-12)
            if a > b + tol * scale:
                return False
            if a < b - tol * scale:
                strictly_better = True
        return strictly_better

    def _pareto_order(self, pool: list[PairIndividual]) -> list[PairIndividual]:
        """Order the pool by fuzzy non-dominated fronts; cost-ordered within a front."""
        remaining = list(pool)
        ordered: list[PairIndividual] = []
        tol = self.cfg.select_tol
        while remaining:
            vectors = {id(ind): self._objective_vector(ind) for ind in remaining}
            front = [
                ind
                for ind in remaining
                if not any(
                    other is not ind
                    and self._fuzzy_dominates(vectors[id(other)], vectors[id(ind)], tol)
                    for other in remaining
                )
            ]
            front.sort(key=lambda ind: ind.fitness, reverse=True)
            ordered.extend(front)
            front_ids = {id(ind) for ind in front}
            remaining = [ind for ind in remaining if id(ind) not in front_ids]
        return ordered

    def _backfill_objectives(self, pool: list[PairIndividual]) -> None:
        """Lazily measure runtime metrics for individuals lacking them.

        Reuses evaluate_pair with counterfactuals off (one extra real pass;
        presolve is cached). Only the time fields are copied back, so the
        stored cost/usage verdicts stay untouched.
        """
        need = [
            ind
            for ind in pool
            if ind.result is not None
            and np.isfinite(ind.result.cost_real)
            and (ind.result.dispatch_time_sec is None or ind.result.presolve_time_sec is None)
        ]
        if not need:
            return
        self._log(f"  backfilling runtime metrics for {len(need)} individuals")
        jobs = [(self._backfill_one_runtime, (ind,)) for ind in need]
        self._run_parallel(jobs, self.cfg.eval_concurrency)

    def _backfill_one_runtime(self, ind: PairIndividual) -> None:
        try:
            probe = evaluate_pair(
                ind.presolve_code,
                ind.dispatch_code,
                self.train_instances,
                self.cfg.eval_seeds,
                trace_path=(self.cfg.checkpoint_dir / "individuals" / f"{ind.id:05d}" / "evaluations.jsonl") if self.cfg.checkpoint_dir else None,
                name=f"runtime_probe_{ind.id}",
                cache=self.cache,
                run_counterfactuals=False,
                timeout_seconds=self.cfg.evaluation_timeout_seconds,
            )
        except Exception as exc:  # noqa: BLE001 - probe failures only lose the metric
            self._log(f"  runtime probe failed for individual {ind.id}: {exc}")
            return
        if probe.error is not None:
            self._log(f"  runtime probe failed for individual {ind.id}: {probe.error[:120]}")
            return
        ind.result.dispatch_time_sec = probe.dispatch_time_sec
        ind.result.presolve_time_sec = probe.presolve_time_sec
        self._eval_cache_put(ind.presolve_code, ind.dispatch_code, ind.result)
        self._save_individual(ind)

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

        bundle_size = 1 + self.cfg.dispatch_adapt_batch_size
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
        result = evaluate_pair(
            best.presolve_code,
            best.dispatch_code,
            self.val_instances,
            self.cfg.eval_seeds,
            trace_path=(self.cfg.checkpoint_dir / "validation" / f"gen_{self.iteration:05d}_{best.id:05d}_{time.time_ns()}.jsonl") if self.cfg.checkpoint_dir else None,
            name=f"v4_validation_gen_{self.iteration}",
            cache=self.val_cache,
            run_counterfactuals=False,
            dlp_costs=self.val_dlp_costs,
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
        if self.events:
            self.events.append("validation_evaluated", **record)
        self._log(f"  validation cost={result.cost_real:,.2f}")

    def _current_stop_cost(self) -> float:
        if self.validation_history:
            return float(self.validation_history[-1]["cost"])
        return float(self.population[0].result.cost_real)

    def _current_stop_objectives(self) -> dict[str, float]:
        """Population-best value of each configured secondary objective."""
        names = list(self.cfg.select_objectives)
        out: dict[str, float] = {}
        for idx, name in enumerate(names):
            if name == "cost":
                continue
            values = []
            for ind in self.population:
                if ind.result is None:
                    continue
                value = self._objective_vector(ind)[idx]
                if np.isfinite(value):
                    values.append(value)
            out[name] = min(values) if values else float("inf")
        return out

    def _prime_early_stop(self) -> None:
        self.best_stop_cost = self._current_stop_cost()
        self.best_stop_objectives = self._current_stop_objectives()
        self.iters_without_improvement = 0

    def _update_early_stop(self) -> bool:
        if self.cfg.early_stop_patience is None:
            return False
        current = self._current_stop_cost()
        relative_threshold = (
            abs(self.best_stop_cost) * self.cfg.early_stop_relative_tol
            if np.isfinite(self.best_stop_cost)
            else 0.0
        )
        threshold = max(self.cfg.early_stop_tol, relative_threshold)
        improved = current < self.best_stop_cost - threshold
        if not improved and self._pareto_active():
            # In multi-objective phases cost is intentionally held flat, so a
            # clear improvement of any secondary objective also counts.
            current_objs = self._current_stop_objectives()
            for name, value in current_objs.items():
                prev = self.best_stop_objectives.get(name, float("inf"))
                if value < prev * (1 - self.cfg.select_tol):
                    improved = True
                self.best_stop_objectives[name] = min(prev, value)
        if improved:
            self.best_stop_cost = current
            self.iters_without_improvement = 0
        elif self.iteration >= self.cfg.early_stop_min_iters:
            self.iters_without_improvement += 1
        else:
            # ``early_stop_min_iters`` starts the patience window; generations
            # before it establish the best score but do not consume patience.
            self.iters_without_improvement = 0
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
        reserved = {"call_id": call_id, "iteration": iteration, "phase": phase,
                    "status": "reserved", "reserved_at": utc_now(),
                    "model": self.cfg.model, "backend": self.cfg.backend}
        self._save_llm_call(reserved, prompt=prompt, details=None)
        if self.events:
            self.events.append("llm_call_reserved", **reserved, prompt_sha256=text_hash(prompt))
        t0 = time.perf_counter()
        extra: dict[str, Any] = {
            "timeout": self.cfg.llm_timeout_seconds,
            "return_details": True,
        }
        if self.cfg.model.lower().startswith("deepseek"):
            extra.update(
                {
                    "thinking": {"type": "enabled"},
                    "reasoning_effort": self.cfg.reasoning_effort,
                }
            )
        elif self.cfg.model.lower().startswith(("gpt-5.5", "gpt-6")):
            # The portable API client maps this profile to the current
            # Chat Completions token and sampling fields.
            extra["reasoning_effort"] = self.cfg.reasoning_effort
        elif (
            "claude" in self.cfg.model.lower()
            and self.cfg.thinking_budget is not None
            and self.cfg.thinking_budget > 0
        ):
            # Anthropic-style extended thinking for Claude models via OpenAI-compatible relay.
            # budget_tokens must be at least 1024 and strictly less than max_tokens.
            budget = min(self.cfg.thinking_budget, self.cfg.max_tokens - 1024)
            if budget >= 1024:
                extra.update(
                    {
                        "thinking": {
                            "type": "enabled",
                            "budget_tokens": budget,
                        },
                    }
                )
            else:
                self._log(
                    f"  [WARN] thinking_budget too small ({self.cfg.thinking_budget}); "
                    f"disabling Claude thinking. Increase --max-tokens or reduce --thinking-budget."
                )
        if self.cfg.stream:
            extra["stream"] = True
        try:
            transport_path = (self.cfg.checkpoint_dir / "llm_raw" / f"{call_id:04d}_{phase}" / "transport.jsonl") if self.cfg.checkpoint_dir else None
            with self._llm_slots, trace_transport(transport_path):
                details = get_response(
                    prompt,
                    backend=self.cfg.backend,
                    model=self.cfg.model,
                    temperature=self.cfg.temperature if temperature is None else temperature,
                    max_tokens=self.cfg.max_tokens,
                    max_retries=self.cfg.llm_max_retries,
                    **extra,
                )
            if not isinstance(details, LLMResponse):
                raise TypeError(f"Expected LLMResponse, got {type(details).__name__}")
        except Exception as exc:
            record = {
                "call_id": call_id,
                "iteration": iteration,
                "phase": phase,
                "status": "failed",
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
            "status": "completed",
            "elapsed_sec": round(elapsed, 2),
            "prompt_length": len(prompt),
            "response_length": len(details.content),
            "reasoning_length": len(details.reasoning_content),
            "finish_reason": details.finish_reason,
            "usage": details.usage,
            "max_tokens": self.cfg.max_tokens,
            "timeout_seconds": self.cfg.llm_timeout_seconds,
            "max_retries": self.cfg.llm_max_retries,
            "reasoning_effort": self.cfg.reasoning_effort,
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
            response = getattr(exc, "response", None)
            status_code = getattr(response, "status_code", None)
            if status_code in {401, 402, 403}:
                with self._api_lock:
                    self._fatal_llm_error = (
                        f"LLM authentication, authorization, or payment failed during {phase}: HTTP {status_code}. "
                        "Check the configured API key, endpoint, and account balance before retrying."
                    )
            self._log(f"  [LLM FAIL] {phase}: {exc}")
            return None

    def _raise_if_fatal_llm_error(self) -> None:
        with self._api_lock:
            error = self._fatal_llm_error
        if error:
            raise RuntimeError(error)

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
        if record.get("status") == "reserved":
            atomic_json(call_dir / "reservation.json", record, exclusive=True)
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
        atomic_json(call_dir / "meta.json", record)
        if self.events and record.get("status") != "reserved":
            self.events.append("llm_call_finished", **record,
                               artifact_dir=str(call_dir.relative_to(self.cfg.checkpoint_dir)))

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
            digest = text_hash(code)
            with self._log_lock:
                self._code_calls.setdefault(digest, []).append(call_id)
            meta["code_sha256"] = digest
            (out_dir / f"{stem}.py").write_text(code, encoding="utf-8")
        if self.events:
            self.events.append("code_extracted", **meta)
        with open(out_dir / f"{stem}.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=str)

    def _save_individual(self, ind: PairIndividual) -> None:
        if self.cfg.checkpoint_dir is None:
            return
        out_dir = self.cfg.checkpoint_dir / "individuals" / f"{ind.id:05d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, code in (("presolve.py", ind.presolve_code), ("dispatch.py", ind.dispatch_code)):
            path = out_dir / name
            if path.exists() and path.read_text(encoding="utf-8") != code:
                raise ValueError(f"refusing to overwrite individual code: {path}")
            if not path.exists():
                path.write_text(code, encoding="utf-8")
        write_individual_tags(out_dir, ind.human_tags)
        write_individual_consistency_tags(out_dir, ind.consistency_tags)
        meta = {
            "id": ind.id,
            "origin": ind.origin,
            "generation": ind.generation,
            "parent_ids": list(ind.parent_ids),
            "dispatch_attempt": ind.dispatch_attempt,
            "human_tags": copy.deepcopy(ind.human_tags),
            "consistency_tags": copy.deepcopy(ind.consistency_tags),
            "review_metadata": copy.deepcopy(ind.review_metadata),
            "result": asdict(ind.result) if ind.result else None,
        }
        meta["code_sha256"] = {"presolve": text_hash(ind.presolve_code), "dispatch": text_hash(ind.dispatch_code)}
        if ind.id not in self._individual_code_sources:
            sources = {}
            for stage, code in (("presolve", ind.presolve_code), ("dispatch", ind.dispatch_code)):
                digest = text_hash(code)
                call_id = getattr(code, "call_id", None)
                if call_id is None:
                    for parent_id in ind.parent_ids:
                        inherited = self._individual_code_sources.get(parent_id, {}).get(stage, {})
                        if inherited.get("sha256") == digest:
                            call_id = inherited.get("call_id")
                            break
                sources[stage] = {"sha256": digest, "call_id": call_id}
            self._individual_code_sources[ind.id] = sources
        meta["code_provenance"] = self._individual_code_sources[ind.id]
        meta["source_call_ids_by_code"] = {
            stage: self._code_calls.get(digest, []) for stage, digest in meta["code_sha256"].items()}
        atomic_json(out_dir / "result.json", meta)
        if self.events:
            self.events.append("individual_saved", id=ind.id, generation=ind.generation,
                origin=ind.origin, parent_ids=list(ind.parent_ids),
                result={k: v for k, v in asdict(ind.result).items() if k not in ("presolve_code", "dispatch_code")} if ind.result else None,
                code_sha256=meta["code_sha256"], source_call_ids_by_code=meta["source_call_ids_by_code"],
                code_provenance=meta["code_provenance"],
                review_metadata=ind.review_metadata)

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
                "dispatch_adapt_batch_size": self.cfg.dispatch_adapt_batch_size,
                "adapt_concurrency": self.cfg.adapt_concurrency,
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
                "select_objectives": list(self.cfg.select_objectives),
                "select_tol": self.cfg.select_tol,
                "backend": self.cfg.backend,
                "model": self.cfg.model,
                "temperature": self.cfg.temperature,
                "max_tokens": self.cfg.max_tokens,
                "llm_timeout_seconds": self.cfg.llm_timeout_seconds,
                "llm_max_retries": self.cfg.llm_max_retries,
                "reasoning_effort": self.cfg.reasoning_effort,
                "thinking_budget": self.cfg.thinking_budget,
                "max_helpers": self.cfg.max_helpers,
                "usage_gate": self.cfg.usage_gate,
                "dlp_regret_enabled": self.cfg.dlp_regret_enabled,
                "presolve_dispatch_context": self.cfg.presolve_dispatch_context,
                "rules_path": str(self.cfg.rules_path) if self.cfg.rules_path else None,
                "consistency_checker_enabled": self.cfg.consistency_checker_enabled,
                "checker_model": self.cfg.checker_model,
                "checker_batch_size": self.cfg.checker_batch_size,
                "checker_repair_enabled": self.cfg.checker_repair_enabled,
                "baseline_name": self.cfg.baseline_name,
            },
            "population": [
                {
                    "id": ind.id,
                    "origin": ind.origin,
                    "generation": ind.generation,
                    "parent_ids": list(ind.parent_ids),
                    "dispatch_attempt": ind.dispatch_attempt,
                    "human_tags": copy.deepcopy(ind.human_tags),
                    "consistency_tags": copy.deepcopy(ind.consistency_tags),
                    "review_metadata": copy.deepcopy(ind.review_metadata),
                    "presolve_code": ind.presolve_code,
                    "dispatch_code": ind.dispatch_code,
                    "result": asdict(ind.result) if ind.result else None,
                }
                for ind in self.population
            ],
            "validation_history": self.validation_history,
            "presolve_history": self.presolve_history,
            "generation_stats": self.generation_stats,
            "human_review_rounds": copy.deepcopy(self.human_review_rounds),
            "merged_from_runs": copy.deepcopy(self.merged_from_runs),
            "consistency_history": [
                {
                    "iteration": entry["iteration"],
                    "checker_model": entry["checker_model"],
                    "records": [
                        {k: v for k, v in r.items() if k not in ("prompt", "raw_response")}
                        for r in entry["records"]
                    ],
                }
                for entry in self.consistency_history
            ],
            "early_stopping": {
                "best_cost": self.best_stop_cost,
                "iterations_without_improvement": self.iters_without_improvement,
            },
        }
        data["schema_version"] = 1
        data["checkpoint_phase"] = self._checkpoint_phase
        data["config"] = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self.cfg).items()}
        data["runtime_state"] = {
            "ids_next": self.ids._next,
            "dlp_costs": self.dlp_costs, "val_dlp_costs": self.val_dlp_costs,
            "presolve_learnability": {k: asdict(v) for k, v in self._presolve_learnability.items()},
            "eval_cache": [{"key": list(k), "result": v} for k, v in self._eval_cache.items()],
            "eval_cache_sources": [{"key": list(k), "id": v} for k, v in self._eval_cache_sources.items()],
            "code_calls": self._code_calls,
            "individual_code_sources": self._individual_code_sources,
            "presolve_cache_sha256": {
                str(p.relative_to(self.cfg.checkpoint_dir)): sha256(p)
                for label in ("presolve_cache", "validation_cache")
                for p in (self.cfg.checkpoint_dir / label).glob("*.pkl")},
            "numpy_random": [np.random.get_state()[0], np.random.get_state()[1].tolist(), *np.random.get_state()[2:]],
            "python_random": random.getstate(),
        }
        data["early_stopping"]["best_objectives"] = self.best_stop_objectives
        commit_checkpoint(self.cfg.checkpoint_dir, data)
        HumanTagIndex.from_population(self.cfg.checkpoint_dir, self.population).save()
        ConsistencyTagIndex.from_population(self.cfg.checkpoint_dir, self.population).save()
        atomic_json(self.cfg.checkpoint_dir / "presolve_history.json", self.presolve_history)
        with self._api_lock:
            llm_log = sorted(self.llm_log, key=lambda item: int(item["call_id"]))
        atomic_json(self.cfg.checkpoint_dir / "llm_log.json", llm_log)

    def _log(self, msg: str) -> None:
        with self._log_lock:
            if self.cfg.verbose:
                print(msg)
            if self.cfg.checkpoint_dir is not None:
                log_path = self.cfg.checkpoint_dir / "evolve.log"
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
