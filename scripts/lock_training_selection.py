"""Lock a train-only terminal policy before held-out testing; no evaluation calls."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment_store import (ManagedRun, RunLock, atomic_json, read_json, sha256, verify_run)
from scripts.select_terminal import candidate_pool


def select(roots, out, *, pool='generation_bests_final'):
    out = out.resolve()
    artifacts = out.with_suffix('.artifacts')
    if out.exists() or artifacts.exists():
        raise FileExistsError('selection output already exists')
    roots = [p.resolve() for p in roots]
    if not roots or len(roots) != len(set(roots)):
        raise ValueError('source runs must be nonempty and distinct')
    with RunLock(artifacts):
        store = ManagedRun(artifacts)
        arguments = dict(run_dirs=[str(p) for p in roots], pool=pool,
            rule='minimum recorded training mean cost, tie smallest ID; no validation or held-out reads')
        store.initialize(arguments, kind='terminal_selection')
        store.start(arguments)
        try:
            results = []
            for root in roots:
                with RunLock(root):
                    check = verify_run(root)
                    if not check['ok'] or read_json(root/'status.json')['state'] != 'completed':
                        raise ValueError('selection requires a completed intact source run')
                    manifest = read_json(root/'manifest.json')
                    candidates, checkpoint = candidate_pool(root, pool)
                    if not candidates:
                        raise ValueError('no valid candidates')
                    chosen = min(candidates, key=lambda i: (i['result']['cost_real'], i['id']))
                    directory = artifacts/'policies'/manifest['run_id']/f'{chosen["id"]:05d}'
                    directory.mkdir(parents=True)
                    for stage in ('presolve', 'dispatch'):
                        (directory/(stage+'.py')).write_text(chosen[stage+'_code'])
                    selected = dict(individual_id=chosen['id'], policy_dir=str(directory),
                        mean_training_cost=chosen['result']['cost_real'],
                        **{stage+'_sha256':sha256(directory/(stage+'.py')) for stage in ('presolve', 'dispatch')})
                    results.append(dict(run_dir=str(root), run_id=manifest['run_id'],
                        manifest_sha256=sha256(root/'manifest.json'), checkpoint=checkpoint,
                        selected_id=chosen['id'], selected=selected,
                        policy_kind=manifest.get('metadata', {}).get('search_mode', 'v7'),
                        training_panel=read_json(root/'inputs.json')['panels']['train'],
                        eval_seeds=read_json(root/'inputs.json')['eval_seeds'],
                        candidates=[dict(individual_id=i['id'], mean_training_cost=i['result']['cost_real']) for i in candidates]))
            report = dict(schema_version=1, selection_basis='training', rule=arguments['rule'],
                          pool=pool, artifacts_dir=str(artifacts), runs=results, ok=True)
            atomic_json(out, report, exclusive=True)
            store.events.append('selection_locked', path=str(out), sha256=sha256(out))
            store.finish('completed')
            return report
        except BaseException as exc:
            store.finish('failed', error=str(exc))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dirs', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pool', choices=['generation_bests_final', 'last3', 'final', 'survivors'],
                        default='generation_bests_final')
    args = parser.parse_args()
    select(args.run_dirs, args.out, pool=args.pool)
    print(f'Locked training-only selection: {args.out}; no model or simulation call.')


if __name__ == '__main__':
    main()
