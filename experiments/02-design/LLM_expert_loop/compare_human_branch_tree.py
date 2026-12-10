#!/usr/bin/env python3
"""Held-out COST trajectories of the Human trunk and six independent forks.

Shares the frozen evaluator/cache protocol; selects by mean cost, not regret.
Does not run evolution, call models, or write to any experimental session/run.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing as mp
from pathlib import Path
import shutil
import statistics
import time

import compare_test_populations as replay
from experiment_store import RunLock, atomic_json, read_json, sha256

HERE = Path(__file__).resolve().parent


def branches(with_evolution_controls=False):
    specs = [dict(method='human', label='Human expert', kind='human', fork_generation=0,
                  run=str(replay.HUMAN))]
    for generation in (5, 11, 15):
        methods = [('astra', 'human-astra-high-001', 'Astra'),
                   ('hint', 'human-hint-astra-high-001', 'Astra + human insight')]
        if with_evolution_controls:
            methods.append(('evolution', 'human-evolution-001', 'Evolution'))
        for kind, prefix, label in methods:
            specs.append(dict(method=f'{kind}_g{generation:03d}', label=f'{label} @ g{generation:03d}',
                kind=kind, fork_generation=generation, run=str(HERE / 'runs' / f'{prefix}-g{generation:03d}')))
    return specs


def check_fork_membership(members, specs):
    def population(method, generation):
        return {(r['candidate_id'], r['code_key']) for r in members
                if r['method'] == method and r['generation'] == generation}
    for spec in specs[1:]:
        g = spec['fork_generation']
        if not population(spec['method'], g) or population(spec['method'], g) != population('human', g):
            raise ValueError(f'{spec["method"]}: branch does not start from the Human population at g{g}')


def aggregate(output, members, results, specs):
    candidates, tests, groups = [], [], {}
    for member in members:
        result = results.get(member['job_key'])
        status = 'pending' if result is None else 'ok' if result['complete'] else 'failed'
        row = dict(**member, status=status, mean_cost=result['mean_cost'] if result else None,
            mean_regret=result['mean_regret'] if result else None, error=result.get('error') if result else None)
        candidates.append(row)
        groups.setdefault((member['method'], member['generation']), []).append(row)
        if result:
            tests.extend(dict(**member, **test) for test in result['tests'])
    metadata = {s['method']: s for s in specs}
    points = []
    for (method, g), group in sorted(groups.items()):
        good = [r for r in group if r['status'] == 'ok']
        best = min(good, key=lambda r: (r['mean_cost'], r['candidate_id'])) if good else None
        pending = sum(r['status'] == 'pending' for r in group)
        points.append(dict(method=method, kind=metadata[method]['kind'],
            fork_generation=metadata[method]['fork_generation'], generation=g,
            status='pending' if pending else 'ok' if best else 'all_failed',
            population_size=len(group), successful_candidates=len(good),
            failed_candidates=sum(r['status'] == 'failed' for r in group), pending_candidates=pending,
            best_candidate_id=best['candidate_id'] if best else None,
            best_mean_cost=best['mean_cost'] if best else None,
            mean_regret_of_cost_winner=best['mean_regret'] if best else None,
            best_code_key=best['code_key'] if best else None))
    replay.write_csv(output / 'generation_best_cost.csv', points, list(points[0]))
    replay.write_csv(output / 'candidates.csv', candidates, list(candidates[0]))
    replay.write_csv(output / 'tests.csv', tests, ['method', 'generation', 'candidate_id', 'code_key',
        'job_key', 'instance', 'seed', 'cost', 'dlp', 'regret', 'simulation_seconds'])
    return points


def reuse_cache(output, jobs, protocol, sources):
    reused = []
    fingerprint = replay.digest(protocol)
    for source in sources:
        if not (source / 'protocol.json').exists():
            continue
        old = read_json(source / 'protocol.json')
        if old.get('fingerprint') != fingerprint:
            continue
        for key, job in jobs.items():
            target = output / 'cache' / f'{key}.json'
            candidate = source / 'cache' / f'{key}.json'
            if target.exists() or not candidate.exists():
                continue
            record = read_json(candidate)
            if record['job_key'] != key or record['code_key'] != job['code_key']:
                raise ValueError(f'cache identity mismatch: {candidate}')
            for stage, code in job['codes'].items():
                if (source / 'code' / job['code_key'] / f'{stage}.py').read_text() != code:
                    raise ValueError(f'cache code mismatch: {candidate}')
            shutil.copyfile(candidate, target)
            reused.append(dict(job_key=key, source=str(candidate), sha256=sha256(candidate)))
    existing = read_json(output / 'cache_reuse.json') if (output / 'cache_reuse.json').exists() else []
    atomic_json(output / 'cache_reuse.json', existing + reused)
    return len(reused)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'analysis/human_branch_tree')
    parser.add_argument('--max-generation', type=int, default=19)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--timeout-seconds', type=float, default=600)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--retry-failed', action='store_true')
    parser.add_argument('--with-evolution-controls', action='store_true')
    args = parser.parse_args()
    if args.max_generation < 15 or args.workers < 1 or args.timeout_seconds <= 0:
        parser.error('the full three-node tree requires max-generation >= 15 and positive workers/timeout')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    specs = branches(args.with_evolution_controls)
    with RunLock(output):
        panel = sorted(p for p in (replay.ROOT / 'static/data/instances/basic_test20').iterdir()
                       if p.is_dir() and (p / 'arrays.npz').exists())[:5]
        protocol, jobs, members = replay.prepare({s['method']: Path(s['run']) for s in specs},
            output, args.max_generation, panel, [111, 222], args.timeout_seconds)
        check_fork_membership(members, specs)
        for spec in specs:
            spec['last_generation'] = max(r['generation'] for r in members if r['method'] == spec['method'])
            state_path = HERE / 'control' / Path(spec['run']).name / 'state.json'
            if spec['kind'] == 'evolution':
                status = read_json(Path(spec['run']) / 'status.json')
                if status['state'] != 'completed':
                    raise ValueError(f"Evolution control is not complete: {spec['method']}")
                spec['run_state'] = status['stop_reason']
            else:
                spec['run_state'] = read_json(state_path)['state'] if state_path.exists() else 'historical_complete'
        atomic_json(output / 'branches.json', specs)
        atomic_json(output / 'analysis_protocol.json', dict(
            metric='min over current survivors of mean cost across all 5 instances x 2 seeds',
            incomplete_candidates='excluded; no partial-panel mean', cumulative_best=False,
            generation_zero='initialized population', max_generation=args.max_generation,
            evaluator_protocol_sha256=sha256(output / 'protocol.json'),
            analysis_source_sha256=sha256(Path(__file__)), branch_nodes=[5, 11, 15]))
        (output / 'cache').mkdir(exist_ok=True)
        sources = [HERE / 'analysis/test_comparison_full19']
        if args.with_evolution_controls and output != HERE / 'analysis/human_branch_tree':
            sources.insert(0, HERE / 'analysis/human_branch_tree')
        reused = reuse_cache(output, jobs, protocol, sources)
        results = {}
        for key, job in jobs.items():
            path = output / 'cache' / f'{key}.json'
            if path.exists():
                record = read_json(path)
                if record['job_key'] != key or record['code_key'] != job['code_key']:
                    raise ValueError('cached identity changed')
                if record['complete'] or not args.retry_failed:
                    results[key] = record
        pending = [job for key, job in jobs.items() if key not in results]
        print(json.dumps(dict(unique_pairs=len(jobs), population_memberships=len(members),
            generations=len({(r['method'],r['generation']) for r in members}), reused_now=reused,
            cached=len(results), pending_pairs=len(pending), new_simulations=len(pending)*10,
            workers=args.workers), ensure_ascii=False), flush=True)
        if args.prepare_only:
            return
        from static.src.scenarios.jasin_sinha import Instance
        from static.src.base_algorithm.jasin_sinha.dlp import solve_dlp
        dlp_path = output / 'dlp.json'
        existing_dlp = HERE / 'analysis/test_comparison_full19/dlp.json'
        panel_key = replay.digest(protocol['panel_files'])
        old = read_json(dlp_path) if dlp_path.exists() else read_json(existing_dlp)
        if old.get('panel_key') == panel_key and old.get('source_sha256') == protocol['source_sha256']:
            bounds = old['costs']
        else:
            bounds = [float(solve_dlp(Instance.load(p), threads=1, output_flag=0).optimal_cost) for p in panel]
        if not all(math.isfinite(v) and v > 0 for v in bounds):
            raise ValueError('invalid DLP bounds')
        atomic_json(dlp_path, dict(panel_key=panel_key, source_sha256=protocol['source_sha256'],
            instances=[p.name for p in panel], costs=bounds))
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
            futures = {pool.submit(replay.evaluate_job, job, bounds): job for job in pending}
            for future in as_completed(futures):
                job = futures[future]
                results[job['key']] = future.result()
                if len(results) % 10 == 0 or len(results) == len(jobs):
                    aggregate(output, members, results, specs)
                    progress = dict(completed=len(results), total=len(jobs),
                        failed=sum(not r['complete'] for r in results.values()), updated_at=time.time())
                    atomic_json(output / 'progress.json', progress)
                    print(json.dumps(progress), flush=True)
        points = aggregate(output, members, results, specs)
        from plot_human_branch_tree import render
        render(points, specs, output, reference=statistics.mean(bounds))
        atomic_json(output / 'verification.json', dict(
            unique_pairs=len(jobs), complete_pairs=sum(r['complete'] for r in results.values()),
            failed_pairs=sum(not r['complete'] for r in results.values()),
            complete_points=sum(r['status']=='ok' for r in points), points=len(points),
            population_memberships=len(members), source_populations_match_at_forks=True,
            successful_unique_simulations=sum(len(r['tests']) for r in results.values()),
            source_runs_modified=False, model_calls=0))
        print('Outputs: ' + str(output), flush=True)


if __name__ == '__main__':
    main()
