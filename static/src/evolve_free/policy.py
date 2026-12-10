"""Free policy contract, extraction and evaluation on the existing simulator."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from experiment_store import append_jsonl
from static.src.base_algorithm.jasin_sinha.simulator import simulate
from static.src.evolve_v7.code_extractor import _extract_and_validate
from static.src.evolve_v7.interface import compile_dispatch, normalize_assignment
from static.src.evolve_v7.evaluator import instance_id
from static.src.evolve_v7.prompts import PRESOLVE_DIRECTIONS as POLICY_REFERENCE_DIRECTIONS
from static.src.evolve_v7.types import PairEvalResult
from static.src.utils.human_tags import active_tags
from static.src.utils.consistency_tags import active_tags as active_consistency_tags
from static.src.utils.process_timeout import with_process_timeout

SENTINEL = 'def presolve(inst):\n    return None\n'
# Keep the starting policy self-contained, like every generated policy.
BASELINE = '''\
import numpy as np

def dispatch(q, j, S, rng, context, t, T):
    allocation = {}
    for i in inst.order_types[q]:
        best_k = 0
        best_score = float("-inf")
        for k in range(1, inst.n_facilities):
            if S[k, i] <= 0:
                continue
            fixed_share = inst.b[k, j] / max(1, inst.n_items)
            stock_bonus = 0.05 * np.log1p(max(inst.S[k, i], 0))
            score = -(inst.c[k, i, j] + fixed_share) + stock_bonus
            if score > best_score:
                best_score, best_k = score, k
        allocation[i] = best_k
    return allocation
'''

PROBLEM_DESCRIPTION = '''\
Solve this online order-fulfillment problem.

Over a finite horizon, customer orders arrive at random. Each order requests a
set of items for one region. Real facilities have limited initial inventory,
which decreases when they ship items and is never replenished. A fallback
facility can always ship any item, at a higher cost.

For each order, items may come from different facilities. The cost is the sum
of item shipping costs plus one box fee for each facility used by that order.
The box fee is charged again on every later order that uses the same facility.
Assignments must respect the inventory available when the order arrives.
Minimize the expected total cost over the horizon.

The read-only instance is available as `inst`; it exposes `order_types[q]`,
`n_facilities`, `n_items`, initial stock `S[k, i]`, item cost `c[k, i, j]`,
box fee `b[k, j]`, arrival probabilities `lam[q, j]` and `lam0`, and horizon
`T`. The live inventory for an arriving order is supplied separately.
'''

CONTRACT = '''IMPLEMENTATION INTERFACE
Write one complete Python file defining:

    def dispatch(q, j, S, rng, context, t, T):
        ...

Here q and j identify the order type and region, S is the live inventory
(read-only), rng is a random generator, context is None, t is the current
period, and T is the horizon. Return an item-index to facility-index mapping.
Use only permitted computational libraries; do not access files, network, or
subprocesses. Return exactly one fenced Python code block and no prose outside it.
'''

# Optional user-provided implementation notes.
RULES = ''


def _or_guidance(direction_index=None, guidance='guided'):
    if guidance == 'guided' and direction_index is not None:
        direction = POLICY_REFERENCE_DIRECTIONS[(direction_index - 1) % len(POLICY_REFERENCE_DIRECTIONS)]
        return (
            'REFERENCE DIRECTION\n'
            f'- {direction}\n\n'
            'Consider this direction as one possible approach.\n'
        )
    return ('REFERENCE DIRECTIONS\n' + '\n'.join(f'- {item}' for item in POLICY_REFERENCE_DIRECTIONS) + '\n\n'
            'These are optional ideas; choose or combine them as useful.\n')


def _review_sections(human_tags=None, consistency_tags=None):
    """Render unresolved review guidance for a whole-file lineage."""
    lines = []
    human = active_tags(human_tags)
    if human:
        lines.extend([
            'HUMAN-ON-THE-LOOP SUGGESTIONS',
            'The parent carries active human guidance. Apply it while preserving useful ideas.',
            'The guidance does not override simulator semantics or hard rules.',
        ])
        for tag in human:
            label = str(tag.get('id') or 'untitled').strip()
            scope = str(tag.get('scope') or 'both').strip()
            severity = str(tag.get('severity') or 'medium').strip()
            lines.append(f'- {label} [{scope}, {severity}]: {str(tag.get("instruction") or "").strip()}')
            if str(tag.get('rationale') or '').strip():
                lines.append(f'  Rationale: {str(tag["rationale"]).strip()}')
        lines.append('Do not mark a tag resolved in code; a later review decides that.')
    consistency = active_consistency_tags(consistency_tags)
    if consistency:
        lines.extend([
            'CONSISTENCY-FIX REQUESTS',
            'The automated checker found the following concrete issues in this parent. Fix them in this offspring.',
        ])
        for tag in consistency:
            label = str(tag.get('id') or 'untitled').strip()
            lines.append(f'- {label}: {str(tag.get("instruction") or "").strip()}')
    return ('\n'.join(lines) + '\n\n') if lines else ''


def prompt(parent=None, *, rules=RULES, direction_index=None, guidance='guided',
           human_tags=None, consistency_tags=None):
    history = ''
    if parent is not None:
        history = (f'\nCURRENT PYTHON FILE (parent ID {parent.id}; training mean cost: {parent.result.cost_real})\n'
                   f'```python\n{parent.dispatch_code}\n```\n'
                   'Construct an improved complete Python file. You may redesign all of it.\n')
    return (PROBLEM_DESCRIPTION + '\n' + CONTRACT + '\n' + rules + '\n' +
            _review_sections(human_tags, consistency_tags) + history + '\n' +
            _or_guidance(direction_index, guidance))


def extract_policy(text):
    # Reuse the same import/call restrictions, but impose no OR markers or
    # algorithmic helper-count restriction. This is a lint, NOT an OS sandbox.
    return _extract_and_validate(text, required_name='dispatch',
        required_args=['q', 'j', 'S', 'rng', 'context', 't', 'T'],
        required_markers=[], max_helpers=1_000_000, allowed_imports=None)


def _failure(code, name, error):
    return PairEvalResult(SENTINEL, code, name, float('inf'), 0, 0, 0, 0., error=str(error)[:2000])


def _timeout(code, instances, seeds, *, name='free', trace_path=None,
             timeout_seconds=None, dlp_costs=None, timeout_error):
    if trace_path:
        append_jsonl(Path(trace_path), {'type': 'timeout', 'error': str(timeout_error)})
    return _failure(code, name, timeout_error)


def evaluate_policy(code, instances, seeds, *, name='free', trace_path=None,
                    timeout_seconds=None, dlp_costs=None):
    result = _evaluate_policy_worker(code, instances, seeds, name=name,
        trace_path=trace_path, timeout_seconds=timeout_seconds, dlp_costs=dlp_costs)
    # Large generated programs must not travel back through the child Queue:
    # the shared timeout helper joins before draining it. Return only compact
    # metrics from the worker and restore already-known code in the parent.
    result.presolve_code, result.dispatch_code = SENTINEL, code
    return result


@with_process_timeout(timeout_param='timeout_seconds', on_timeout=_timeout)
def _evaluate_policy_worker(code, instances, seeds, *, name='free', trace_path=None,
                            timeout_seconds=None, dlp_costs=None):
    del timeout_seconds
    def trace(kind, **fields):
        if trace_path:
            append_jsonl(Path(trace_path), {'type': kind, **fields})
    if not instances or not seeds:
        return _failure('', name, 'instances and seeds must be nonempty')
    costs, setup_times, simulation_times = [], [], []
    arrivals = splits = fictitious = boxes = 0
    trace('evaluation_started', interface='free-policy-v1', seeds=seeds,
          instances=[instance_id(i) for i in instances], counterfactuals=False)
    for inst in instances:
        for seed in seeds:
            try:
                start = time.perf_counter()
                fn = compile_dispatch(code, inst)
                setup_times.append(time.perf_counter()-start)
                def dispatcher(q, j, S, rng, t):
                    return normalize_assignment(fn(q, j, S, rng, None, t, int(inst.T)), inst, q)
                start = time.perf_counter()
                result = simulate(inst, dispatcher, policy_name=name, seed=seed, pass_period=True)
                elapsed = time.perf_counter()-start
                simulation_times.append(elapsed)
                costs.append(float(result.total_cost))
                arrivals += result.n_arrivals
                splits += result.n_split_orders
                fictitious += result.n_fictitious_units
                boxes += result.n_boxes
                trace('simulation', instance=instance_id(inst), seed=seed, variant='real',
                      cost=float(result.total_cost), elapsed_sec=elapsed,
                      n_arrivals=result.n_arrivals, n_split_orders=result.n_split_orders,
                      n_fictitious_units=result.n_fictitious_units, n_boxes=result.n_boxes,
                      initialization_sec=setup_times[-1])
            except Exception as exc:
                trace('simulation_failed', instance=instance_id(inst), seed=seed,
                      variant='real', error=str(exc))
                return _failure('', name, exc)
    n = len(costs)
    result = PairEvalResult(SENTINEL, '', name, float(np.mean(costs)),
        arrivals//n, splits//n, fictitious//n, boxes/max(arrivals, 1),
        dispatch_time_sec=float(np.mean(simulation_times)),
        presolve_time_sec=float(np.mean(setup_times)))
    # presolve_time_sec is a compatibility field for module initialization;
    # there is no separately evolved presolve and no artifact counterfactual.
    if dlp_costs:
        per_instance = [float(np.mean(costs[i*len(seeds):(i+1)*len(seeds)]))
                        for i in range(len(instances))]
        ratios = [c/dlp_costs[i] for i, c in enumerate(per_instance) if dlp_costs.get(i, 0)>0]
        result.regret = float(np.mean(ratios)) if ratios else None
    trace('evaluation_completed', cost_real=result.cost_real, error=None)
    return result
