"""Structural smoke tests for the v4 dual-branch evolution loop."""

from __future__ import annotations

import tempfile
import threading
import time
import types
import unittest
from pathlib import Path

import numpy as np

from static.src.evolve_v7.artifacts import normalize_artifact
from static.src.evolve_v7.baselines import SCORE_DISPATCH, SIMPLE_PRESOLVE
from static.src.evolve_v7.code_extractor import extract_and_validate_presolve
from static.src.evolve_v7.eoh.evolution import (
    BoundedChannelEoHEngine,
    V4EoHConfig,
    _LLMCallResult,
)
from static.src.evolve_v7.prompts import PRESOLVE_DIRECTIONS, build_presolve_init_prompt
from static.src.evolve_v7.types import Artifact, PairEvalResult, PairIndividual
from static.src.scenarios.jasin_sinha import make_instance
from static.src.utils.llm_client import _extract_response, _extract_text


ANNOTATED_SIMPLE_PRESOLVE = """\
# PRESOLVE_PURPOSE: Provide cost and stock scores for online facility selection.
# ARTIFACT_DATA_SCHEMA: numpy float score[K,I,J], where larger is better.
""" + SIMPLE_PRESOLVE


class DualBranchEvolutionTest(unittest.TestCase):
    def test_default_baseline_is_non_dlp(self) -> None:
        cfg = V4EoHConfig()
        self.assertNotIn("solve_dlp", cfg.baseline_presolve_code)
        self.assertEqual(cfg.baseline_name, "simple_non_dlp")

    def test_presolve_init_requests_one_documented_method(self) -> None:
        prompt = build_presolve_init_prompt(max_helpers=5)
        self.assertIn("SINGLE presolve method", prompt)
        self.assertIn("# PRESOLVE_PURPOSE:", prompt)
        self.assertIn("# ARTIFACT_DATA_SCHEMA:", prompt)
        self.assertNotIn("Generate 7", prompt)
        self.assertNotIn("solve_dlp", prompt)
        self.assertNotIn("REFERENCE BASELINE", prompt)

    def test_evolved_presolve_may_call_dlp(self) -> None:
        response = """```python
# PRESOLVE_PURPOSE: Use an optimization result.
# ARTIFACT_DATA_SCHEMA: dict.
def presolve(inst):
    sol = solve_dlp(inst)
    return Artifact(id="x", description="x", form="dict", data={"x": sol})
```"""
        code, message = extract_and_validate_presolve(response)
        self.assertIsNotNone(code)
        self.assertEqual(message, "OK")

    def test_evolved_code_may_import_computational_libraries(self) -> None:
        response = """```python
import scipy.optimize as opt
# PRESOLVE_PURPOSE: Use a standard computational helper.
# ARTIFACT_DATA_SCHEMA: dict.
def presolve(inst):
    return Artifact(id="x", description="x", form="dict", data={"ok": True})
```"""
        code, message = extract_and_validate_presolve(response)
        self.assertIsNotNone(code)
        self.assertEqual(message, "OK")

    def test_evolved_code_rejects_unsafe_import_roots(self) -> None:
        response = """```python
import os
# PRESOLVE_PURPOSE: Unsafe import.
# ARTIFACT_DATA_SCHEMA: dict.
def presolve(inst):
    return Artifact(id="x", description="x", form="dict", data={})
```"""
        code, message = extract_and_validate_presolve(response)
        self.assertIsNone(code)
        self.assertIn("Unsafe import", message)

    def test_checker_can_deactivate_human_tags(self) -> None:
        instance = make_instance(n_regions=4, n_facilities=3, n_items=6, theta=3, seed=3001)
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = V4EoHConfig(
                consistency_checker_enabled=False,
                checkpoint_dir=Path(tmpdir),
                verbose=False,
            )
            engine = BoundedChannelEoHEngine(cfg, [instance])
            ind = PairIndividual(
                id=1,
                presolve_code=ANNOTATED_SIMPLE_PRESOLVE,
                dispatch_code=SCORE_DISPATCH,
                human_tags=[
                    {
                        "id": "tag_split_001",
                        "status": "open",
                        "scope": "dispatch",
                        "title": "Reduce unnecessary split orders",
                        "instruction": "Account for per-order box fees when choosing a facility set.",
                    }
                ],
            )
            engine.population = [ind]
            changed = engine._apply_checker_tag_deactivations(
                [
                    {
                        "individual_id": 1,
                        "parse_ok": True,
                        "human_tag_verdicts": [
                            {
                                "tag_id": "tag_split_001",
                                "deactivate": True,
                                "reason": "dispatch now handles the fixed charge",
                            }
                        ],
                    }
                ]
            )
            self.assertTrue(changed)
            self.assertEqual(engine.population[0].human_tags[0]["status"], "deactivated")
            self.assertEqual(
                engine.population[0].human_tags[0]["deactivated_by"],
                "checker:deepseek-v4-pro",
            )

    def test_active_tagged_parent_gets_mandatory_mutations(self) -> None:
        instance = make_instance(n_regions=4, n_facilities=3, n_items=6, theta=3, seed=3001)
        phases: list[str] = []
        cfg = V4EoHConfig(
            pop_size=4,
            n_presolve_init=0,
            max_iters=1,
            max_api_calls=10,
            dispatch_adapt_batch_size=1,
            # Directed human feedback occupies ordinary offspring slots; give
            # each branch one slot so this test exercises that contract.
            presolve_offspring=1,
            dispatch_offspring=1,
            llm_concurrency=1,
            eval_concurrency=1,
            consistency_checker_enabled=False,
            verbose=False,
            baseline_presolve_code=SIMPLE_PRESOLVE,
            baseline_dispatch_code=SCORE_DISPATCH,
        )
        engine = BoundedChannelEoHEngine(cfg, [instance])

        def fake_llm(
            self: BoundedChannelEoHEngine,
            prompt: str,
            *,
            phase: str,
            temperature: float | None = None,
        ) -> _LLMCallResult:
            del prompt, temperature
            with self._api_lock:
                self.api_calls += 1
                call_id = self.api_calls
            phases.append(phase)
            code = ANNOTATED_SIMPLE_PRESOLVE if phase == "presolve_mutate" else SCORE_DISPATCH
            return _LLMCallResult(content=f"```python\n{code}\n# {phase}\n```", call_id=call_id)

        engine._try_llm = types.MethodType(fake_llm, engine)
        parent = PairIndividual(
            id=7,
            presolve_code=ANNOTATED_SIMPLE_PRESOLVE,
            dispatch_code=SCORE_DISPATCH,
            result=PairEvalResult(
                presolve_code=ANNOTATED_SIMPLE_PRESOLVE,
                dispatch_code=SCORE_DISPATCH,
                name="tagged_parent",
                cost_real=1.0,
                n_arrivals=0,
                n_split_orders=0,
                n_fictitious_units=0,
                avg_boxes_per_order=0.0,
            ),
            human_tags=[
                {
                    "id": "tag_active",
                    "status": "open",
                    "scope": "both",
                    "title": "Human guidance",
                    "instruction": "Try the requested change.",
                }
            ],
        )
        offspring = engine._generate_generation_offspring([parent])
        self.assertIn("presolve_mutate", phases)
        self.assertIn("dispatch_mutate", phases)
        self.assertIn("dispatch_adapt_1", phases)
        self.assertTrue(any(ind.origin == "human_tag_presolve_mutation" for ind in offspring))
        self.assertTrue(any(ind.origin == "human_tag_dispatch_mutation" for ind in offspring))

    def test_reasoning_only_response_keeps_diagnostics(self) -> None:
        raw = {
            "choices": [
                {
                    "message": {"content": "", "reasoning_content": "still thinking"},
                    "finish_reason": "length",
                }
            ],
            "usage": {"completion_tokens": 4096},
        }
        details = _extract_response(raw)
        self.assertEqual(details.content, "")
        self.assertEqual(details.reasoning_content, "still thinking")
        self.assertEqual(details.finish_reason, "length")
        with self.assertRaisesRegex(ValueError, "empty final content"):
            _extract_text(raw)

    def test_generation_has_independent_adapters_and_dispatch_only_branch(self) -> None:
        instance = make_instance(
            n_regions=4,
            n_facilities=3,
            n_items=6,
            theta=3,
            seed=3001,
        )
        phases: list[str] = []
        activity_lock = threading.Lock()
        active_calls = 0
        max_active_calls = 0

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = V4EoHConfig(
                pop_size=8,
                n_presolve_init=1,
                max_iters=1,
                max_api_calls=20,
                dispatch_adapt_batch_size=3,
                presolve_offspring=2,
                dispatch_offspring=2,
                llm_concurrency=4,
                eval_concurrency=2,
                elite_size=1,
                eval_seeds=[101],
                evaluation_timeout_seconds=10.0,
                early_stop_patience=None,
                consistency_checker_enabled=False,  # tests must not call the real LLM
                checkpoint_dir=Path(tmpdir),
                verbose=False,
                baseline_presolve_code=SIMPLE_PRESOLVE,
                baseline_dispatch_code=SCORE_DISPATCH,
            )
            engine = BoundedChannelEoHEngine(cfg, [instance])

            def fake_llm(
                self: BoundedChannelEoHEngine,
                prompt: str,
                *,
                phase: str,
                temperature: float | None = None,
            ) -> _LLMCallResult:
                nonlocal active_calls, max_active_calls
                del prompt, temperature
                with self._api_lock:
                    self.api_calls += 1
                    call_id = self.api_calls
                with activity_lock:
                    active_calls += 1
                    max_active_calls = max(max_active_calls, active_calls)
                try:
                    time.sleep(0.02)
                    phases.append(phase)
                    if phase.startswith("presolve_init"):
                        content = f"```python\n{ANNOTATED_SIMPLE_PRESOLVE}\n# evolved presolve\n```"
                    elif phase == "presolve_mutate":
                        content = f"```python\n{ANNOTATED_SIMPLE_PRESOLVE}\n# evolved presolve mutation {call_id}\n```"
                    else:
                        content = f"```python\n{SCORE_DISPATCH}\n# {phase} call {call_id}\n```"
                    return _LLMCallResult(content=content, call_id=call_id)
                finally:
                    with activity_lock:
                        active_calls -= 1

            engine._try_llm = types.MethodType(fake_llm, engine)
            engine.run()

        self.assertIn("dispatch_adapt_1", phases)
        self.assertIn("dispatch_adapt_2", phases)
        self.assertIn("dispatch_adapt_3", phases)
        self.assertEqual(phases.count("presolve_mutate"), 2)
        self.assertEqual(phases.count("dispatch_mutate"), 2)
        self.assertGreaterEqual(max_active_calls, 2)
        self.assertTrue(any(ind.origin == "baseline" for ind in engine.population))
        self.assertTrue(any(ind.origin == "presolve_mutation" for ind in engine.population))
        self.assertTrue(any(ind.origin == "dispatch_only_mutation" for ind in engine.population))
        self.assertGreaterEqual(
            sum(ind.origin == "presolve_mutation" for ind in engine.population),
            2,
        )
        self.assertGreaterEqual(
            sum(ind.origin == "dispatch_only_mutation" for ind in engine.population),
            2,
        )
        evolved = [
            ind
            for ind in engine.population
            if ind.origin in {"presolve_mutation", "dispatch_only_mutation"}
        ]
        self.assertTrue(all(ind.parent_ids for ind in evolved))

    def test_validation_can_stop_unchanged_evolution(self) -> None:
        train = make_instance(n_regions=4, n_facilities=3, n_items=6, theta=3, seed=3001)
        validation = make_instance(n_regions=4, n_facilities=3, n_items=6, theta=3, seed=3002)

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = V4EoHConfig(
                pop_size=6,
                n_presolve_init=1,
                max_iters=3,
                max_api_calls=20,
                dispatch_adapt_batch_size=1,
                presolve_offspring=1,
                dispatch_offspring=1,
                llm_concurrency=3,
                eval_concurrency=2,
                elite_size=1,
                eval_seeds=[101],
                evaluation_timeout_seconds=None,
                early_stop_patience=1,
                early_stop_min_iters=1,
                consistency_checker_enabled=False,  # tests must not call the real LLM
                checkpoint_dir=Path(tmpdir),
                verbose=False,
                baseline_presolve_code=SIMPLE_PRESOLVE,
                baseline_dispatch_code=SCORE_DISPATCH,
            )
            engine = BoundedChannelEoHEngine(cfg, [train], val_instances=[validation])

            def unchanged_llm(
                self: BoundedChannelEoHEngine,
                prompt: str,
                *,
                phase: str,
                temperature: float | None = None,
            ) -> _LLMCallResult:
                del prompt, temperature
                with self._api_lock:
                    self.api_calls += 1
                    call_id = self.api_calls
                code = (
                    ANNOTATED_SIMPLE_PRESOLVE
                    if phase.startswith("presolve_init") or phase == "presolve_mutate"
                    else SCORE_DISPATCH
                )
                return _LLMCallResult(
                    content=f"```python\n{code}\n# {phase} unchanged\n```",
                    call_id=call_id,
                )

            engine._try_llm = types.MethodType(unchanged_llm, engine)
            engine.run()

        self.assertEqual(engine.iteration, 1)
        self.assertEqual(len(engine.validation_history), 2)
        self.assertEqual(engine.iters_without_improvement, 1)


class PresolveInitGuidanceTest(unittest.TestCase):
    def test_guided_assigns_exactly_one_direction(self) -> None:
        prompt = build_presolve_init_prompt(
            max_helpers=5, guidance="guided", direction_index=2
        )
        self.assertIn("Your assigned direction is", prompt)
        hits = [d for d in PRESOLVE_DIRECTIONS if d in prompt]
        self.assertEqual(hits, [PRESOLVE_DIRECTIONS[1]])

    def test_free_has_no_direction_guidance(self) -> None:
        prompt = build_presolve_init_prompt(max_helpers=5, guidance="free")
        self.assertNotIn("assigned direction", prompt)
        self.assertEqual(sum(1 for d in PRESOLVE_DIRECTIONS if d in prompt), 0)

    def test_direction_rotates_over_init_calls(self) -> None:
        for idx in (1, 7):
            prompt = build_presolve_init_prompt(
                max_helpers=5, guidance="guided", direction_index=idx
            )
            self.assertIn(PRESOLVE_DIRECTIONS[0], prompt)


class ArtifactLimitTest(unittest.TestCase):
    def test_rejects_oversized_artifact(self) -> None:
        big = Artifact(
            id="big",
            description="too large",
            form="ndarray",
            data=np.zeros(100_000),
        )
        with self.assertRaises(ValueError):
            normalize_artifact(big)

    def test_rejects_too_many_top_level_fields(self) -> None:
        grab_bag = Artifact(
            id="grab_bag",
            description="too many fields",
            form="dict",
            data={f"k{i}": [1.0] for i in range(6)},
        )
        with self.assertRaises(ValueError):
            normalize_artifact(grab_bag)

    def test_accepts_main_plus_auxiliary_fields(self) -> None:
        ok = Artifact(
            id="bid_prices",
            description="one main value table with auxiliary scaling",
            form="dict",
            data={"values": [1.0, 2.0], "scale": 1.0, "T": 10},
        )
        self.assertEqual(normalize_artifact(ok).id, "bid_prices")


if __name__ == "__main__":
    unittest.main()


class _ParetoSelectionTestBase(unittest.TestCase):
    def _make_ind(self, ind_id: int, cost: float, dispatch_time=None, presolve_time=None) -> PairIndividual:
        code = f"# PRESOLVE_PURPOSE: x\n# ARTIFACT_DATA_SCHEMA: y\ndef presolve(inst): return None  # {ind_id}"
        dispatch = f"def dispatch(q, j, S, rng, t): return {{}}  # {ind_id}"
        return PairIndividual(
            id=ind_id,
            presolve_code=code,
            dispatch_code=dispatch,
            result=PairEvalResult(
                presolve_code=code,
                dispatch_code=dispatch,
                name=f"ind_{ind_id}",
                cost_real=cost,
                n_arrivals=0,
                n_split_orders=0,
                n_fictitious_units=0,
                avg_boxes_per_order=0.0,
                dispatch_time_sec=dispatch_time,
                presolve_time_sec=presolve_time,
            ),
        )

    def _make_engine(self, tmpdir: str, **overrides) -> BoundedChannelEoHEngine:
        instance = make_instance(n_regions=4, n_facilities=3, n_items=6, theta=3, seed=3001)
        cfg = V4EoHConfig(
            consistency_checker_enabled=False,
            checkpoint_dir=Path(tmpdir),
            verbose=False,
            **overrides,
        )
        return BoundedChannelEoHEngine(cfg, [instance])


class ParetoSelectionTest(_ParetoSelectionTestBase):
    def test_legacy_mode_ignores_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            engine = self._make_engine(tmpdir, pop_size=2, elite_size=1)
            slow_better = self._make_ind(1, 100.0, dispatch_time=10.0, presolve_time=5.0)
            fast_worse = self._make_ind(2, 100.4, dispatch_time=0.1, presolve_time=0.1)
            survivors = engine._select_survivors([slow_better], [fast_worse])
            self.assertEqual([ind.id for ind in survivors], [1, 2])

    def test_pareto_mode_prefers_clearly_faster_within_tol(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            engine = self._make_engine(
                tmpdir,
                pop_size=2,
                elite_size=1,
                select_objectives=("cost", "dispatch_time", "presolve_time"),
                select_tol=0.05,
            )
            elite = self._make_ind(1, 100.0, dispatch_time=10.0, presolve_time=5.0)
            slow = self._make_ind(2, 100.4, dispatch_time=10.0, presolve_time=5.0)
            fast = self._make_ind(3, 101.0, dispatch_time=0.5, presolve_time=0.5)
            survivors = engine._select_survivors([elite, slow], [fast])
            self.assertEqual([ind.id for ind in survivors], [1, 3])

    def test_pareto_mode_rejects_cost_regression_beyond_tol(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            engine = self._make_engine(
                tmpdir,
                pop_size=2,
                elite_size=1,
                select_objectives=("cost", "dispatch_time"),
                select_tol=0.05,
            )
            elite = self._make_ind(1, 100.0, dispatch_time=10.0, presolve_time=5.0)
            slow = self._make_ind(2, 100.4, dispatch_time=10.0, presolve_time=5.0)
            too_costly = self._make_ind(3, 110.0, dispatch_time=0.5, presolve_time=0.5)
            survivors = engine._select_survivors([elite, slow], [too_costly])
            self.assertEqual([ind.id for ind in survivors], [1, 2])

    def test_missing_runtime_is_backfilled(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            engine = self._make_engine(
                tmpdir,
                pop_size=2,
                elite_size=1,
                select_objectives=("cost", "dispatch_time"),
                select_tol=0.05,
            )
            elite = self._make_ind(1, 100.0, dispatch_time=10.0, presolve_time=5.0)
            legacy = self._make_ind(2, 100.4)  # no runtime metrics yet
            fast = self._make_ind(3, 101.0, dispatch_time=0.5, presolve_time=0.5)

            def fake_backfill(self, ind):
                ind.result.dispatch_time_sec = 10.0
                ind.result.presolve_time_sec = 5.0

            engine._backfill_one_runtime = types.MethodType(fake_backfill, engine)
            survivors = engine._select_survivors([elite, legacy], [fast])
            self.assertEqual(legacy.result.dispatch_time_sec, 10.0)
            self.assertEqual([ind.id for ind in survivors], [1, 3])

    def test_fuzzy_dominance_rules(self) -> None:
        dominates = BoundedChannelEoHEngine._fuzzy_dominates
        self.assertTrue(dominates([101.0, 0.5], [100.0, 10.0], 0.05))
        self.assertFalse(dominates([110.0, 0.5], [100.0, 10.0], 0.05))
        self.assertFalse(dominates([101.0, 9.8], [100.0, 10.0], 0.05))
        self.assertTrue(dominates([99.0, 9.0], [100.0, 10.0], 0.05))

    def test_inf_cost_is_always_dominated(self) -> None:
        dominates = BoundedChannelEoHEngine._fuzzy_dominates
        inf = float("inf")
        # finite beats inf regardless of tol arithmetic (inf - tol*inf is nan)
        self.assertTrue(dominates([100.0, 1.0], [inf, inf], 0.05))
        self.assertFalse(dominates([inf, inf], [100.0, 1.0], 0.05))
        self.assertFalse(dominates([inf, inf], [inf, inf], 0.05))
        with tempfile.TemporaryDirectory() as tmpdir:
            engine = ParetoSelectionTest._make_engine(
                None, tmpdir, pop_size=2, elite_size=1,
                select_objectives=("cost", "dispatch_time"), select_tol=0.05,
            )
            elite = ParetoSelectionTest._make_ind(None, 1, 100.0, dispatch_time=10.0, presolve_time=5.0)
            broken = ParetoSelectionTest._make_ind(None, 2, inf)  # crashed dispatch
            healthy = ParetoSelectionTest._make_ind(None, 3, 104.0, dispatch_time=9.0, presolve_time=4.0)
            survivors = engine._select_survivors([elite, broken], [healthy])
            self.assertEqual([ind.id for ind in survivors], [1, 3])

    def test_nonviable_never_backfills_population(self) -> None:
        # Even when fewer than pop_size viable individuals exist, crashed
        # individuals must not fill the remaining slots.
        inf = float("inf")
        with tempfile.TemporaryDirectory() as tmpdir:
            engine = self._make_engine(tmpdir, pop_size=4, elite_size=1)
            elite = self._make_ind(1, 100.0, dispatch_time=10.0, presolve_time=5.0)
            broken = self._make_ind(2, inf)  # crashed dispatch, no metrics
            healthy = self._make_ind(3, 104.0, dispatch_time=9.0, presolve_time=4.0)
            survivors = engine._select_survivors([elite, broken], [healthy])
            self.assertEqual([ind.id for ind in survivors], [1, 3])

    def test_inf_cost_with_fast_times_is_excluded(self) -> None:
        # A crashed/usage-gated individual with fast finite runtimes must not
        # survive on the time objectives alone (the 489-style failure).
        inf = float("inf")
        with tempfile.TemporaryDirectory() as tmpdir:
            engine = self._make_engine(
                tmpdir,
                pop_size=3,
                elite_size=1,
                select_objectives=("cost", "dispatch_time", "presolve_time"),
                select_tol=0.05,
            )
            elite = self._make_ind(1, 100.0, dispatch_time=10.0, presolve_time=5.0)
            fast_broken = self._make_ind(2, inf, dispatch_time=0.1, presolve_time=0.1)
            healthy = self._make_ind(3, 104.0, dispatch_time=9.0, presolve_time=4.0)
            survivors = engine._select_survivors([elite, fast_broken], [healthy])
            self.assertEqual([ind.id for ind in survivors], [1, 3])

    def test_all_nonviable_falls_back_to_keeping_pool(self) -> None:
        inf = float("inf")
        with tempfile.TemporaryDirectory() as tmpdir:
            engine = self._make_engine(tmpdir, pop_size=2, elite_size=1)
            broken1 = self._make_ind(1, inf)
            broken2 = self._make_ind(2, inf)
            survivors = engine._select_survivors([broken1], [broken2])
            self.assertEqual(len(survivors), 2)
