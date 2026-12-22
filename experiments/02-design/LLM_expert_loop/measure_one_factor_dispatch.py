"""Replay the one-factor panel to measure wall time inside each dispatcher call."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import complexity_one_factor as stress
from experiment_store import RunLock, atomic_json, read_json


TIMING_FIELDS = ('dispatch_total_sec', 'dispatch_ms_per_order')


def publish(output, paths, points, slots, timed, errors):
    cache = output / 'cache'
    outcomes = {}
    for slot in slots:
        name, method, seed = slot
        old = cache / f'{name}-{method}-{seed}.json'
        if old.is_file():
            result = read_json(old)
            if slot in timed:
                row = timed[slot]
                if row['arrivals'] != result['arrivals'] or not math.isclose(row['cost'], result['cost'], abs_tol=1e-8, rel_tol=1e-12):
                    raise ValueError(f'Timed replay changed the outcome for {slot}')
                result.update({field: row[field] for field in TIMING_FIELDS})
            outcomes[slot] = result
        elif slot in timed:
            outcomes[slot] = timed[slot]
    with RunLock(output):
        bounds = {name: read_json(cache / f'dlp-{name}.json') for name in paths}
        scores = stress.summarize(output, paths, points, outcomes, bounds)
        stress.plot(output, scores)
        atomic_json(output / 'dispatch_timing_progress.json', dict(completed=len(timed), total=len(slots),
                    cost_completed=len(outcomes), errors=errors))
        if len(outcomes) == len(slots):
            atomic_json(output / 'progress.json', dict(completed=len(outcomes), total=len(slots),
                                                       bounds=len(bounds), errors=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=stress.OUTPUT)
    parser.add_argument('--workers', type=int, default=40)
    parser.add_argument('--timeout', type=int, default=7200)
    args = parser.parse_args()
    if min(args.workers, args.timeout) < 1:
        parser.error('workers and timeout must be positive')
    output = args.output.resolve()
    cache = output / 'dispatch-cache'
    with RunLock(cache):
        protocol = read_json(output / 'protocol.json')
        policies, sources = stress.frozen_policies()
        if sources != protocol['policies'] or stress.replay.source_fingerprint() != protocol['source_sha256']:
            raise ValueError('The saved timing panel no longer matches its original policies or simulator')
        policies['codex']['dispatch'] = stress.single_thread_highs(policies['codex']['dispatch'])
        warehouse_dispatch = stress.warehouse_codex_route(policies['codex']['dispatch'], output)
        if (stress.replay.digest(policies['codex']['dispatch']) != protocol['codex_dispatch_sha256']
                or stress.replay.digest(warehouse_dispatch) != protocol['warehouse_codex_dispatch_sha256']):
            raise ValueError('The Codex implementation differs from the cost benchmark')
        timing_protocol = dict(benchmark_signature=protocol['signature'], timer='perf_counter around prepared dispatcher',
                               unit='milliseconds per arrival', aggregation='equal weight per instance and arrival seed')
        timing_manifest = cache / 'protocol.json'
        if timing_manifest.is_file() and read_json(timing_manifest) != timing_protocol:
            raise ValueError('Cached dispatch times use a different benchmark or timing method')
        atomic_json(timing_manifest, timing_protocol)
        paths = {row['instance']: (row['case'], Path(row['path'])) for row in protocol['dimensions']}
        slots = [(name, method, seed) for name in paths for seed in protocol['arrival_seeds'] for method in policies]
        slots.sort(key=lambda slot: paths[slot[0]][0] == 'warehouses_20')
        timed, errors = {}, []
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
            queued = {}
            for name, method, seed in slots:
                case, path = paths[name]
                slot = (name, method, seed)
                result = cache / f'{name}-{method}-{seed}.json'
                if result.is_file():
                    timed[slot] = read_json(result)
                    continue
                artifact = output / 'cache' / f'{name}-{method}.pkl'
                if not artifact.is_file():
                    raise FileNotFoundError(f'Missing frozen presolve artifact: {artifact}')
                dispatch = warehouse_dispatch if method == 'codex' and case.startswith('warehouses_') else policies[method]['dispatch']
                future = pool.submit(stress.run_seed, path, dispatch, artifact, seed, result, timeout_seconds=args.timeout)
                queued[future] = slot
            publish(output, paths, protocol['points'], slots, timed, errors)
            print(f'{len(queued)}/{len(slots)} online timing runs queued', flush=True)
            last = monotonic()
            for future in as_completed(queued):
                slot = queued[future]
                try:
                    timed[slot] = future.result()
                except Exception as exc:
                    errors.append(dict(instance=slot[0], method=slot[1], seed=slot[2], message=str(exc)))
                    print(slot, exc, flush=True)
                if monotonic() - last >= 30 or len(timed) == 150:
                    publish(output, paths, protocol['points'], slots, timed, errors)
                    print(f'{len(timed)}/{len(slots)} dispatch timing runs completed', flush=True)
                    last = monotonic()
        publish(output, paths, protocol['points'], slots, timed, errors)
        if errors:
            raise SystemExit(f'{len(errors)} dispatch timing replays failed')
        print(output / 'cost_and_runtime.svg', flush=True)


if __name__ == '__main__':
    main()
