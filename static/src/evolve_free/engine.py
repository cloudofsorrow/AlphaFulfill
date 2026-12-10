"""Generic whole-Python-file generation + tournament + elitist survival.

Reuse V7 bookkeeping, budgets and generation boundaries; remove its OR search
operators. No global patching of V7 or its evaluator is used.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from experiment_store import atomic_json
from static.src.evolve_v7.eoh.evolution import BoundedChannelEoHEngine, V4EoHConfig, _IndividualSpec
from static.src.evolve_v7.population import dedupe_population, tournament_select
from static.src.evolve_v7.code_extractor import extract_code_block
from static.src.utils.llm_client import get_response, trace_transport
from .policy import BASELINE, SENTINEL, evaluate_policy, extract_policy, prompt


@dataclass
class FreePolicyConfig(V4EoHConfig):
    initial_candidates: int = 12
    whole_offspring: int = 8
    search_mode: str = 'free_policy'


class FreePolicyEngine(BoundedChannelEoHEngine):
    def __init__(self, cfg, *args, **kwargs):
        if cfg.min_presolve_methods or cfg.usage_gate:
            raise ValueError('free-policy search cannot enable presolve diversity or usage gates')
        if cfg.initial_candidates < 0 or cfg.whole_offspring < 1:
            raise ValueError('invalid whole-policy candidate counts')
        super().__init__(cfg, *args, **kwargs)

    def _candidate(self, parent=None, direction_index=None):
        phase = 'whole_init' if parent is None else 'whole_mutate'
        pending_human = self._pending_human_tags(parent.human_tags) if parent else []
        pending_consistency = self._pending_consistency_tags(parent.consistency_tags) if parent else []
        call = self._try_llm(prompt(parent, rules=self._rules_text,
                                    direction_index=direction_index,
                                    guidance=self.cfg.presolve_init_guidance,
                                    human_tags=pending_human,
                                    consistency_tags=pending_consistency), phase=phase)
        if call is None:
            return None
        code, reason = extract_policy(call.content)
        self._save_extraction(phase=phase, call_id=call.call_id, ok=code is not None,
                              message=reason, code=code)
        if code is None:
            self._log('whole-policy extraction failed: ' + reason)
            return None
        from static.src.evolve_v7.eoh.evolution import GeneratedCode
        origin = ('human_tag_whole_mutation' if pending_human else
                  ('consistency_fix_whole_mutation' if pending_consistency else phase))
        return _IndividualSpec(
            SENTINEL, GeneratedCode(code, call.call_id), origin, 0,
            parent_ids=(parent.id,) if parent else (),
            human_tags=self._inherit_human_tags(parent),
            consistency_tags=self._inherit_consistency_tags(parent),
            review_metadata=self._inherit_review_metadata(parent),
        )

    def _init_population(self):
        baseline = self._evaluate_individual(SENTINEL, BASELINE, origin='baseline', dispatch_attempt=0)
        self.population = [baseline]
        count = min(self.cfg.initial_candidates, self._remaining_api_budget())
        specs = self._run_parallel(
            [(self._candidate, (None, index + 1)) for index in range(count)],
            self.cfg.llm_concurrency,
        )
        self.population = self._select_survivors([baseline], self._evaluate_specs([s for s in specs if s]))
        self._drop_nonviable()

    def _generate_generation_offspring(self, population):
        count = min(self.cfg.whole_offspring, self._remaining_api_budget())
        # A reviewed lineage gets one mutation slot before tournament sampling.
        # This matches V7's fixed-budget feedback behavior: it redirects slots
        # instead of adding calls, so replay arms remain comparable.
        tagged = self._active_tagged_parents(population)
        mandatory = tagged[:count]
        parents = mandatory + [tournament_select(population) for _ in range(count - len(mandatory))]
        self._log(f'  free batch: whole_offspring={len(parents)} '
                  f'(active_tagged={len(tagged)}, mandatory={len(mandatory)})')
        specs = self._run_parallel([(self._candidate, (p, None)) for p in parents], self.cfg.llm_concurrency)
        return self._evaluate_specs([s for s in specs if s])

    def _evaluate_preallocated(self, ind):
        from .policy import _failure
        trace = self.cfg.checkpoint_dir / 'individuals' / f'{ind.id:05d}' / 'evaluations.jsonl' if self.cfg.checkpoint_dir else None
        try:
            ind.result = evaluate_policy(ind.dispatch_code, self.train_instances, self.cfg.eval_seeds,
                name=f'free_{ind.id}', timeout_seconds=self.cfg.evaluation_timeout_seconds,
                trace_path=trace, dlp_costs=self.dlp_costs)
        except Exception as exc:
            ind.result = _failure(ind.dispatch_code, f'free_{ind.id}', exc)
        self._save_individual(ind)
        self._log(f'  free eval #{ind.id} cost={ind.result.cost_real} error={ind.result.error}')
        return ind

    def _enforce_presolve_diversity(self, population):
        return population

    def _supplement_presolve_methods_if_needed(self):
        pass

    def _log_presolve_stats(self):
        pass

    def _record_generation_stats(self, offspring):
        self.generation_stats.append(dict(iteration=self.iteration, search_mode='free_policy',
            population_size=len(self.population), offspring_count=len(offspring),
            best_cost=self.population[0].result.cost_real, api_calls=self.api_calls))

    def _record_validation(self):
        if self.val_instances:
            raise ValueError('This free-policy protocol is train-only; no V7 validation fallback is permitted')

    def _run_consistency_checks(self):
        if not self.cfg.consistency_checker_enabled or not self.population:
            return
        # Check fulfillment semantics and claims made by each complete policy.
        records = []
        for index in range(0, len(self.population), self.cfg.checker_batch_size):
            candidates = self.population[index:index+self.cfg.checker_batch_size]
            instruction = ('Audit each complete Python policy against the fulfillment task below and its own comments. '
                'Check arrival probabilities, inventory limits, fallback use, per-item shipping cost, per-order box fees, '
                'and the stated objective. Report only concrete semantic contradictions; do not request a particular '
                'algorithm or implementation structure. Return only a JSON list: '
                '[{"id": int, "consistent": bool, "issues": [str]}].\n\n' +
                'Fulfillment task: orders arrive stochastically over a finite horizon. Items may be assigned to '
                'different facilities. Real inventory is limited, decreases after shipment, and is not replenished. '
                'Facility 0 is an unlimited, higher-cost fallback. Each order costs the sum of its item shipping '
                'costs plus one box fee for each facility used by that order; the same fee is charged again on later '
                'orders. Minimize expected total cost. The live inventory supplied to the policy must not be mutated.')
            instruction += '\n' + json.dumps([dict(id=i.id, code=i.dispatch_code) for i in candidates])
            folder = self.cfg.checkpoint_dir / 'checker_calls' / f'gen_{self.iteration:05d}' / f'batch_{index:05d}' if self.cfg.checkpoint_dir else None
            if folder:
                folder.mkdir(parents=True, exist_ok=True)
                (folder/'prompt.txt').write_text(instruction)
            try:
                with trace_transport(folder/'transport.jsonl' if folder else None):
                    response = get_response(instruction, backend=self.cfg.backend,
                        model=self.cfg.checker_model, max_tokens=16000, temperature=0.,
                        timeout=600, max_retries=3, return_details=True)
                if folder:
                    atomic_json(folder/'raw_response.json', response.raw)
                rows = json.loads(extract_code_block(response.content, language='json'))
                if not isinstance(rows, list) or {r['id'] for r in rows} != {i.id for i in candidates}:
                    raise ValueError('checker did not return all candidate IDs')
                for row in rows:
                    if type(row.get('consistent')) is not bool or not isinstance(row.get('issues'), list):
                        raise ValueError('invalid checker verdict schema')
                records.extend(rows)
            except Exception as exc:
                records.extend(dict(id=i.id, consistent=None, issues=[], error=str(exc)) for i in candidates)
                self._log(f'  free-policy checker failed: {type(exc).__name__}')
        self.consistency_history.append(dict(iteration=self.iteration, checker_model=self.cfg.checker_model, records=records))
        if self.cfg.checkpoint_dir:
            (self.cfg.checkpoint_dir/'consistency').mkdir(exist_ok=True)
            atomic_json(self.cfg.checkpoint_dir/'consistency'/f'gen_{self.iteration:05d}.json', records)
