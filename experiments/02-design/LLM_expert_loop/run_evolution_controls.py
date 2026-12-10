#!/usr/bin/env python3
"""Run the no-expert continuation from each Human fork and replay its test costs."""
from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from decision_engine import BoundedChannelEoHEngine, V4EoHConfig
from experiment_store import (ManagedRun, RunLock, atomic_json, capture_console,
    commit_checkpoint, latest_checkpoint, read_json, recover_journal_tail,
    seal_artifacts, sha256, snapshot_panel, verify_events, verify_run)
from expert_loop_unrestricted import redact
from formal_loop_decision import public_endpoint
from static.src.evolve_v7.run_eoh_v7 import _compute_dlp_costs, _load_instances_from_dir

FORKS = (5, 11, 15)
MAX_GENERATION = 19
PATIENCE = 3
OUTPUT = HERE / 'analysis/human_branch_tree_with_evolution'
CONTROLS = HERE / 'control/evolution-controls-001'


def run_name(generation):
    return f'human-evolution-001-g{generation:03d}'


class EvolutionControl(BoundedChannelEoHEngine):
    def _remaining_api_budget(self) -> int:
        # Keep integer batch arithmetic in the parent engine. Each batch has
        # its full configured slots, independently of cumulative call counts.
        bundle = 1 + self.cfg.dispatch_adapt_batch_size
        return max(self.cfg.n_presolve_init, self.cfg.presolve_offspring, 1) * bundle + self.cfg.dispatch_offspring

    def _current_stop_cost(self) -> float:
        return min((float(ind.result.cost_real) for ind in self.population
                    if ind.result is not None and math.isfinite(ind.result.cost_real)),
                   default=math.inf)

    def _update_early_stop(self) -> bool:
        current = self._current_stop_cost()
        if current < self.best_stop_cost - self.cfg.early_stop_tol:
            self.best_stop_cost = current
            self.iters_without_improvement = 0
        else:
            self.iters_without_improvement += 1
        return self.iters_without_improvement >= PATIENCE


def initialize(generation, run):
    parent = HERE / 'runs' / f'human-astra-high-001-g{generation:03d}'
    source = next(event['payload'] for event in verify_events(parent)
                  if event['type'] == 'checkpoint_committed'
                  and event['payload']['iteration'] == generation
                  and event['payload']['phase'] == 'generation_complete')
    anchor = parent / source['path']
    if sha256(anchor) != source['sha256']:
        raise ValueError('fork checkpoint checksum mismatch')
    checkpoint = read_json(anchor)
    if checkpoint.get('human_review_rounds') or checkpoint['runtime_state']['presolve_cache_sha256']:
        raise ValueError('expected the original pre-review Human fork')
    archive = verify_run(parent)
    if not archive['ok']:
        raise ValueError(archive['errors'])
    manifest = read_json(parent / 'manifest.json')
    for name, digest in manifest['code_sha256'].items():
        if name.startswith('static/src/') or name == 'solver_backend.py':
            if sha256(HERE.parents[2] / name) != digest:
                raise ValueError(f'static evolution dependency changed: {name}')
    if sha256(parent / 'provenance/expert_sources/decision_engine.py') != sha256(HERE / 'decision_engine.py'):
        raise ValueError('evolution engine differs from the archived comparison engine')
    plan = read_json(HERE / 'control' / parent.name / 'plan.json')
    if sha256(HERE / 'control' / parent.name / 'plan.json') != read_json(
            HERE / 'control' / parent.name / 'config.json')['plan_sha256']:
        raise ValueError('comparison plan checksum mismatch')
    phases = [phase for phase in plan['phases'] if phase['until_generation'] > generation]
    if phases[-1]['until_generation'] != MAX_GENERATION:
        raise ValueError('comparison plan must end at g019')
    setup = dict(fork=generation, max_generation=MAX_GENERATION, patience=PATIENCE,
        stop_metric='minimum finite training cost of current population', max_api_calls=None,
        retain_checker=True, expert_guidance=False, source_checkpoint=str(anchor),
        source_checkpoint_sha256=source['sha256'], phases=phases,
        runner_sha256=sha256(Path(__file__)), engine_sha256=sha256(HERE / 'decision_engine.py'))
    for phase in phases:
        phase.update(max_api_calls=None, early_stop_patience=PATIENCE)
    store = ManagedRun(run)
    store.initialize(setup, kind='evolution_control')
    for name in ('run_evolution_controls.py', 'decision_engine.py'):
        shutil.copyfile(HERE / name, run / 'provenance' / name)
    shutil.copyfile(anchor, run / 'provenance/human_start_checkpoint.json')
    shutil.copyfile(parent / 'rules.md', run / 'rules.md')
    inputs = read_json(parent / 'inputs.json')
    if sha256(run / 'rules.md') != inputs['initial_rules_sha256']:
        raise ValueError('copied rules differ from source')
    train = snapshot_panel(parent / 'inputs/train', run / 'inputs/train')
    if train != inputs['panels']['train']:
        raise ValueError('copied training panel differs from source')
    inputs['code_sha256'] = read_json(run / 'manifest.json')['code_sha256']
    atomic_json(run / 'inputs.json', inputs)
    store.events.append('inputs_snapshotted', sha256=sha256(run / 'inputs.json'), panels={'train': train})
    for ind in checkpoint['population']:
        ind['human_tags'] = []
    checkpoint['config'].update(checkpoint_dir=str(run), rules_path=str(run / 'rules.md'),
        max_api_calls=None, early_stop_patience=PATIENCE)
    best = min(ind['result']['cost_real'] for ind in checkpoint['population']
               if ind['result'] is not None and math.isfinite(ind['result']['cost_real']))
    checkpoint['early_stopping'] = dict(best_cost=best, best_objectives={}, iterations_without_improvement=0)
    for directory in ('llm_raw', 'individuals'):
        (run / directory).mkdir()
    commit_checkpoint(run, checkpoint)
    store.events.append('control_fork_initialized', **setup)
    atomic_json(run / 'status.json', {'state': 'ready', 'generation': generation})
    seal_artifacts(run)


def execute(generation):
    from static.src.config import CONFIG

    run = HERE / 'runs' / run_name(generation)
    store = ManagedRun(run)
    with RunLock(run):
        if not (run / 'manifest.json').exists():
            initialize(generation, run)
        recover_journal_tail(run)
        store.verify_inputs_and_code()
        setup = read_json(run / 'manifest.json')['arguments']
        if setup['runner_sha256'] != sha256(Path(__file__)) or setup['engine_sha256'] != sha256(HERE / 'decision_engine.py'):
            raise ValueError('control runner or engine differs from the frozen source')
        checkpoint, _ = latest_checkpoint(run)
        if checkpoint['iteration'] >= MAX_GENERATION:
            reason = 'generation_limit'
        elif checkpoint['early_stopping']['iterations_without_improvement'] >= PATIENCE:
            reason = 'early_stop'
        else:
            reason = None
        if reason and read_json(run / 'status.json')['state'] == 'completed' and verify_run(run)['ok']:
            return
        endpoints = read_json(run / 'inputs.json')['endpoints']
        for label, route in [('main', CONFIG.deepseek), ('checker', CONFIG.api)]:
            if not route.url or not route.api_key or public_endpoint(route.url) != endpoints[label]:
                raise ValueError(f'{label} API route is missing credentials or differs from the frozen route')
        store.start(setup, resume=True)
        try:
            with capture_console(store.attempt / 'console.log'):
                if not reason:
                    train = _load_instances_from_dir(run / 'inputs/train')
                    values = copy.deepcopy(checkpoint['config'])
                    # Parent runtime comparisons accept infinity. The persisted
                    # experiment plan records the absent cap as JSON null.
                    values.update(checkpoint_dir=run, rules_path=run / 'rules.md', max_api_calls=math.inf,
                                  early_stop_patience=PATIENCE, verbose=True)
                    engine = EvolutionControl(V4EoHConfig(**values), train)
                    engine.resume()
                    if engine.cfg.dlp_regret_enabled and not engine.dlp_costs:
                        engine.dlp_costs = _compute_dlp_costs(train)
                    for phase in setup['phases']:
                        if engine.iteration >= phase['until_generation']:
                            continue
                        engine.cfg.max_iters = phase['until_generation']
                        engine.cfg.select_objectives = tuple(phase['select_objectives'])
                        engine.cfg.select_tol = phase['select_tol']
                        engine.cfg.checker_model = phase['checker_model']
                        store.events.append('control_phase_started', generation=engine.iteration, phase=phase)
                        engine.run()
                        if engine.iters_without_improvement >= PATIENCE:
                            break
                    reason = 'generation_limit' if engine.iteration >= MAX_GENERATION else 'early_stop'
                final, _ = latest_checkpoint(run)
                if final['iteration'] < MAX_GENERATION and final['early_stopping']['iterations_without_improvement'] < PATIENCE:
                    raise RuntimeError('control exited before reaching a stop condition')
                print(f"Control completed at g{final['iteration']:03d} ({reason}).")
            store.finish('completed', generation=final['iteration'], stop_reason=reason,
                best_train_cost=final['early_stopping']['best_cost'],
                generations_without_improvement=final['early_stopping']['iterations_without_improvement'],
                new_generator_calls=final['api_calls'] - read_json(run / 'provenance/human_start_checkpoint.json')['api_calls'])
        except BaseException as exc:
            store.finish('interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=redact(str(exc)))
            raise


def finish_tree():
    print('Waiting for completed and sealed control runs.', flush=True)
    while True:
        states = [CONTROLS / f'g{g:03d}.json' for g in FORKS]
        if all(path.exists() for path in states):
            outcomes = [read_json(path) for path in states]
            if all(result['exit_code'] == 0 for result in outcomes):
                for g in FORKS:
                    report = verify_run(HERE / 'runs' / run_name(g))
                    if not report['ok']:
                        raise RuntimeError(report['errors'])
                break
            print('A control failed. Waiting for a successful retry from its checkpoint.', flush=True)
            for path, result in zip(states, outcomes):
                print(path.name, result, flush=True)
            while all(path.exists() and read_json(path) == result for path, result in zip(states, outcomes)):
                time.sleep(60)
        else:
            time.sleep(60)
    subprocess.run([sys.executable, str(HERE / 'compare_human_branch_tree.py'), '--with-evolution-controls',
                    '--output', str(OUTPUT), '--workers', '12'], cwd=HERE.parents[2], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['initialize', 'run', 'finish-tree'])
    parser.add_argument('--generation', type=int, choices=FORKS)
    args = parser.parse_args()
    if args.task == 'finish-tree':
        finish_tree()
        return
    if args.generation is None:
        parser.error('--generation is required')
    run = HERE / 'runs' / run_name(args.generation)
    if args.task == 'initialize':
        with RunLock(run):
            initialize(args.generation, run)
        return
    marker = CONTROLS / f'g{args.generation:03d}.json'
    with RunLock(CONTROLS / f'g{args.generation:03d}'):
        marker.unlink(missing_ok=True)
        try:
            execute(args.generation)
        except BaseException as exc:
            atomic_json(marker, dict(exit_code=1, error_type=type(exc).__name__))
            raise SystemExit(redact(str(exc))) from None
        atomic_json(marker, dict(exit_code=0, **read_json(run / 'status.json')))


if __name__ == '__main__':
    main()
