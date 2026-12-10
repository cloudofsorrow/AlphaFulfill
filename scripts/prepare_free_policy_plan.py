"""Prepare a matched free-policy batch plan; never launch paid searches."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment_store import atomic_json, sha256
from scripts.build_capability_plan import build_plan
from scripts.run_batch import validate_plan


def prepare(config, selected=None, replicates=None, evolution_seed_base=None):
    c = json.loads(json.dumps(config))
    if replicates is not None:
        available = {str(x) for x in c.get('replicates', [])}
        missing = set(replicates) - available
        if missing:
            raise ValueError(f'unknown replicates: {sorted(missing)}; available={sorted(available)}')
        c['replicates'] = [x for x in c['replicates'] if x in replicates]
    args = c['common_args']
    def count(flag):
        return int(args[args.index(flag)+1])
    adapter_count = count('--dispatch-adapt-batch-size')
    initial_count = count('--n-presolve-init') * (1 + adapter_count)
    offspring_count = count('--presolve-offspring') * (1 + adapter_count) + count('--dispatch-offspring')
    removed = {'--presolve-dispatch-context',
               '--n-presolve-init', '--min-presolve-methods', '--presolve-offspring',
               '--dispatch-offspring', '--dispatch-adapt-batch-size', '--adapt-concurrency'}
    filtered = []
    index = 0
    while index < len(args):
        if args[index] in removed:
            index += 2
        else:
            filtered.append(args[index]); index += 1
    for flag, value in [('--experiment', '02-design/R-two-stage-search'), ('--arm', 'free-policy-no-human-v1')]:
        filtered[filtered.index(flag)+1] = value
    filtered += ['--initial-candidates', str(initial_count), '--whole-offspring', str(offspring_count)]
    c['common_args'] = filtered
    plan = build_plan(c, selected_models=selected)
    plan.update(protocol_id='free-policy-no-human-v1', comparison='full OR design bundle vs whole-program search')
    for job in plan['jobs']:
        job['runner'] = 'free_policy'
        if evolution_seed_base is not None:
            replicate = job['args'][job['args'].index('--replicate') + 1]
            try:
                offset = int(replicate)
            except ValueError as exc:
                raise ValueError('numeric replicate labels are required when assigning evolution seeds') from exc
            job['args'] += ['--evolution-seed', str(evolution_seed_base + offset)]
    validate_plan(plan)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'experiments/01-capability/nohuman-formal-v1.json')
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--replicates', nargs='+', help='subset of formal replicate labels')
    parser.add_argument('--evolution-seed-base', type=int,
                        help='assign deterministic, distinct evolution seeds: base + replicate number')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    plan = prepare(json.loads(args.config.read_text()), set(args.models) if args.models else None,
                   set(args.replicates) if args.replicates else None,
                   args.evolution_seed_base)
    plan['source_config'] = dict(path=str(args.config.resolve()), sha256=sha256(args.config))
    atomic_json(args.out, plan, exclusive=True)
    print(f'Prepared {len(plan["jobs"])} jobs; no experiment launched: {args.out}')


if __name__ == '__main__':
    main()
