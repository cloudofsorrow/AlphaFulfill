"""Verify archived numbers or replay the frozen actors on CPU."""
import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
M = json.loads((ROOT / 'manifest.json').read_text())


def verify_file(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Input mismatch: {path}')


def archived(method):
    path = ROOT / 'records' / method
    model = M['models'][method]
    verify_file(ROOT / 'weights' / model['weights'], model['sha256'])
    scores = json.loads((path / 'selection.json').read_text())['scores']
    best = min(scores, key=lambda x: statistics.fmean(x['costs']))
    if best['checkpoint'] != model['selected']:
        raise ValueError('Checkpoint selection mismatch')
    with (path / 'seed_results.csv').open() as f:
        rows = list(csv.DictReader(f))
    ix = {(r['panel'], r['instance'], int(r['arrival_seed'])): r for r in rows}
    expected = {(tier, name, seed) for tier, names in M['bounds'].items()
                for name in names for seed in M['seeds']}
    if len(rows) != 150 or set(ix) != expected:
        raise ValueError('Incomplete, duplicate or unpaired results')
    for (tier, name, _), row in ix.items():
        dlp = M['bounds'][tier][name]
        ratio = float(row['total_cost']) / dlp
        latency = 1000 * float(row['online_dispatch_s']) / int(row['arrivals'])
        if (row['status'] != 'ok' or float(row['dlp_cost']) != dlp
                or not math.isclose(ratio, float(row['regret_vs_dlp']), rel_tol=1e-12)
                or not math.isclose(latency, float(row['online_ms_per_order']), rel_tol=1e-12)):
            raise ValueError(f'Invalid record: {row}')
    return ix


def trial(job):
    import torch
    from dispatch import make_policy
    from instance import Instance
    from simulator import simulate
    torch.set_num_threads(1)
    method, tier, name, seed, expected = job
    instance = Instance.load(ROOT / 'instances' / name)
    ckpt = ROOT / 'weights' / M['models'][method]['weights']
    policy = make_policy(instance, checkpoint_path=ckpt)
    elapsed = 0

    def timed(q, j, stock, rng, period):
        nonlocal elapsed
        start = time.perf_counter_ns()
        decision = policy(q, j, stock, rng, period)
        elapsed += time.perf_counter_ns() - start
        return decision

    key = f"{seed}:{expected['algorithm_id']}".encode()
    policy_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') % (2**32 - 1)
    with torch.inference_mode():
        result = simulate(instance, timed, pass_period=True, record_orders=True,
                          arrival_seed=seed, policy_seed=policy_seed)
    if (result.n_arrivals != int(expected['arrivals']) or result.n_units != int(expected['units'])
            or not math.isclose(result.total_cost, float(expected['total_cost']), abs_tol=1e-6, rel_tol=0)):
        raise ValueError(f'Cost or arrival mismatch for {method} {name} seed {seed}')
    return dict(method=method, tier=tier, instance=name, seed=seed, cost=result.total_cost,
                ratio=result.total_cost/M['bounds'][tier][name],
                ms_per_order=elapsed/1e6/result.n_arrivals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--methods', nargs='+', choices=list(M['models']), default=['hdpo', 'ppo'])
    parser.add_argument('--replay', choices=['sample', 'full'])
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, help='Optional new CSV of recomputed trials')
    args = parser.parse_args()
    for name, files in M['instances'].items():
        for file, sha in files.items():
            verify_file(ROOT/'instances'/name/file, sha)
    with (ROOT / 'records/paired_replay.csv').open() as f:
        paired_rows = list(csv.DictReader(f))
    timings = {(r['method'], r['tier'], r['instance'], int(r['seed'])): r for r in paired_rows}
    if len(timings) != 300 or len(paired_rows) != 300:
        raise ValueError('Invalid paired replay')
    jobs = []
    paired = {}
    for method in args.methods:
        ix = archived(method)
        print(method, M['models'][method]['selected'])
        for tier, names in M['bounds'].items():
            sub = [r for k, r in ix.items() if k[0] == tier]
            ratio = statistics.fmean(float(r['regret_vs_dlp']) for r in sub)
            latency = statistics.fmean(float(r['online_ms_per_order']) for r in sub)
            if method in ('hdpo', 'ppo'):
                matched = [timings[(method,) + key] for key in ix if key[0] == tier]
                for r in matched:
                    row = ix[tier, r['instance'], int(r['seed'])]
                    if not math.isclose(float(r['cost']), float(row['total_cost']), rel_tol=0, abs_tol=1e-6):
                        raise ValueError('Paired replay cost mismatch')
                latency = statistics.fmean(float(r['ms_per_order']) for r in matched)
            print(f'  {tier:5} {ratio:.7f} Cost/DLP   {latency:.4f} ms/order')
            for name in sorted(names):
                for seed in M['seeds']:
                    key = tier, name, seed
                    row = ix[key]
                    signature = tuple(row[f] for f in ['arrivals', 'units', 'dlp_cost'])
                    if paired.setdefault(key, signature) != signature:
                        raise ValueError(f'Trial mismatch for {key}')
                    if args.replay == 'full' or (name == min(names) and seed == M['seeds'][0]):
                        jobs.append((method, *key, row))
    if not args.replay:
        return
    import torch
    torch.set_num_threads(1)
    # Interleave the two methods on each instance and arrival stream.
    jobs.sort(key=lambda j: (j[3], j[1], j[2], j[0]))
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(trial, jobs))
    print(f'Matched archived costs in {len(results)} simulations.')
    if args.output:
        with args.output.open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)


if __name__ == '__main__':
    main()
