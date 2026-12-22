"""Replay Codex's saved submission batches on the shared expert-figure test panel."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from pathlib import Path
import re

from compare_human_branch_tree import aggregate
import compare_test_populations as replay
from experiment_store import RunLock, atomic_json, read_json, sha256


HERE = Path(__file__).resolve().parent
SOURCE = replay.ROOT / 'experiments/01-capability/E-autonomous-agent-baseline/codex-autonomous-evolve'
REFERENCE = HERE / 'analysis/human_branch_tree_with_evolution'
OUTPUT = HERE / 'reverse_astra_deepseek-001/analysis/cross-model-study/codex-autonomous-evolve'
METHOD = 'codex_autonomous'
SUBMISSIONS = {1: 1, 2: 2, 3: 4, 4: 4, 5: 3, 6: 3, 7: 3}
NO_PRESOLVE = 'def presolve(inst):\n    return None\n'
DISPATCH_ADAPTER = '''
_saved_codex_dispatch = dispatch

def dispatch(q, j, S, rng, artifact, t, T):
    return _saved_codex_dispatch(q, j, S, rng, None, t, T)
'''


def load_reference():
    reference = read_json(REFERENCE / 'protocol.json')
    fingerprint = reference['fingerprint']
    protocol = {key: value for key, value in reference.items() if key not in ('fingerprint', 'max_generation', 'runs')}
    if replay.digest(protocol) != fingerprint or protocol['source_sha256'] != replay.source_fingerprint():
        raise ValueError('The simulator or reference protocol has changed')
    paths = [Path(name) for name in protocol['panel']]
    for relative, expected in protocol['panel_files'].items():
        if sha256(paths[0].parent / relative) != expected:
            raise ValueError(f'Changed test input: {relative}')
    dlp = read_json(REFERENCE / 'dlp.json')
    if dlp['instances'] != [path.name for path in paths] or len(dlp['costs']) != len(paths):
        raise ValueError('The DLP costs do not match the shared test panel')
    return protocol, fingerprint, dlp['costs']


def load_batches(output, protocol, fingerprint):
    members, jobs = [], {}
    for record in sorted((SOURCE / 'exploration/evaluations').glob('*/result.json')):
        meta = read_json(record)
        label = re.fullmatch(r'g(\d+)-.+', meta['label'])
        if label is None or meta['panel'] != 'basic_20' or meta['status'] != 'completed':
            raise ValueError(f'Expected a successful full training submission: {record}')
        generation = int(label.group(1))
        path = record.with_name('policy.py')
        if sha256(path) != meta['policy_sha256']:
            raise ValueError(f'Policy snapshot does not match its training record: {path}')
        codes = dict(presolve=NO_PRESOLVE, dispatch=path.read_text() + '\n' + DISPATCH_ADAPTER)
        code_key = replay.digest(codes)
        key = replay.digest(dict(protocol=fingerprint, code=code_key))
        jobs[key] = dict(key=key, code_key=code_key, codes=codes, protocol=protocol, output=str(output))
        members.append(dict(method=METHOD, generation=generation, candidate_id=meta['label'],
                            code_key=code_key, job_key=key, train_cost=meta['mean_cost'],
                            snapshot=str(path), policy_sha256=meta['policy_sha256']))
    if Counter(member['generation'] for member in members) != SUBMISSIONS:
        raise ValueError('The saved submission count differs from the seven-batch training report')
    return members, jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    output = args.output.resolve()
    (output / 'cache').mkdir(parents=True, exist_ok=True)
    with RunLock(output):
        protocol, fingerprint, dlp_costs = load_reference()
        members, jobs = load_batches(output, protocol, fingerprint)
        atomic_json(output / 'protocol.json', dict(**protocol, fingerprint=fingerprint,
                                                   source=str(SOURCE), members=members))
        results = {}
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
            tasks = {}
            for key, job in jobs.items():
                cache = output / 'cache' / f'{key}.json'
                stored = read_json(cache) if cache.is_file() else None
                if stored and stored['complete']:
                    results[key] = stored
                else:
                    tasks[pool.submit(replay.evaluate_job, job, dlp_costs)] = key
            print(f'{len(members)} submissions across 7 batches on {len(protocol["panel"])} instances '
                  f'× {len(protocol["seeds"])} seeds, {len(tasks)} policy replays queued', flush=True)
            for future in as_completed(tasks):
                result = future.result()
                results[tasks[future]] = result
                print(result['code_key'][:12], result['mean_cost'], result['error'], flush=True)
        points = aggregate(output, members, results, [dict(method=METHOD, kind='codex', fork_generation=0)])
        if any(point['successful_candidates'] != point['population_size'] for point in points):
            raise SystemExit('Some Codex submissions failed on the shared panel')
        print(output / 'generation_best_cost.csv', flush=True)


if __name__ == '__main__':
    main()
