#!/usr/bin/env python3
"""Replay held-out costs of actual generation survivors, without model calls.

Generation points are minima of individual MEAN(cost / instance DLP), not
minima per test, cumulative incumbents, or ratios of aggregate costs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'

from experiment_store import RunLock, atomic_json, sha256, read_json

HUMAN = HERE / 'sessions/deepseek-v4-pro_20260824_095349_guided_g016-g019_human-simplify'
DEFAULT_RUNS = {
    'Human expert': HUMAN,
    'Astra basic': HERE / 'runs/deepseek-astra-formal-001-r005',
    'Astra OM deep': HERE / 'runs/deepseek-astra-formal-001-r005-cost-002',
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def pair_codes(individual):
    result = individual.get('result') or {}
    return {stage: individual.get(stage + '_code') or result.get(stage + '_code')
            for stage in ('presolve', 'dispatch')}


def validate_population(population, stat, generation):
    ids = [i['id'] for i in population]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f'g{generation}: empty/duplicate population')
    # Historical multi-objective survivor pools could retain failed members.
    # generation_stats measures finite-cost extrema, but all recorded members
    # (including those failed on training) still belong in the test population.
    costs = [i['result']['cost_real'] for i in population if math.isfinite(i['result']['cost_real'])]
    if not costs:
        raise ValueError(f'g{generation}: no finite training cost for extrema validation')
    if len(population) != stat['population_size']:
        raise ValueError(f'g{generation}: population size mismatch')
    for observed, key in [(min(costs), 'cost_min'), (max(costs), 'cost_max')]:
        if not math.isclose(observed, stat[key], rel_tol=1e-10, abs_tol=1e-7):
            raise ValueError(f'g{generation}: {key} mismatch')


def load_populations(run, max_generation):
    """Only committed generation snapshots, or complete checker membership.

    Old checker logs exclude exactly the trusted baseline. Infer it only when
    exactly one member is missing and a unique matching baseline exists.
    Cross-check membership count and training extremes; never replay current
    selection rules against historical individuals or include all offspring.
    """
    snapshots = {}
    checkpoints = sorted((run / 'checkpoints').glob('*.json'))
    if checkpoints:
        for path in checkpoints:
            data = read_json(path)
            g = data['iteration']
            if g > max_generation or g in snapshots or data.get('checkpoint_phase') != 'generation_complete':
                continue
            stats = {s['iteration']: s for s in data['generation_stats']}
            validate_population(data['population'], stats[g], g)
            snapshots[g] = dict(population=data['population'], evidence=str(path), sha256=sha256(path),
                                method='generation_complete_checkpoint')
    else:
        summary = read_json(run / 'summary.json')
        for stat in summary['generation_stats']:
            g = stat['iteration']
            if g > max_generation:
                continue
            path = run / 'consistency' / f'gen_{g:03d}.json'
            if not path.exists():
                continue
            record = read_json(path)
            if record['iteration'] != g:
                raise ValueError(f'checker generation mismatch: {path}')
            ids = [r['individual_id'] for r in record['records']]
            population = [read_json(run / f'individuals/{i:05d}/result.json') for i in ids]
            if len(ids) == stat['population_size'] - 1:
                baselines = [read_json(p) for p in (run / 'individuals').glob('*/result.json')]
                baselines = [i for i in baselines if i['origin'] == 'baseline' and i['generation'] <= g
                             and i['id'] not in ids]
                candidates = []
                for baseline in baselines:
                    try:
                        validate_population(population + [baseline], stat, g)
                        candidates.append(baseline)
                    except ValueError:
                        pass
                if len(candidates) != 1:
                    raise ValueError(f'g{g}: ambiguous missing baseline')
                population += candidates
            validate_population(population, stat, g)
            snapshots[g] = dict(population=population, evidence=str(path), sha256=sha256(path),
                                method='checker_membership_plus_trusted_baseline_if_missing')
    if not snapshots:
        raise ValueError(f'No completed populations found: {run}')
    return snapshots


def source_fingerprint():
    paths = [Path(__file__), ROOT / 'solver_backend.py']
    for relative in ['static/src/evolve_v7', 'static/src/base_algorithm/jasin_sinha',
                     'static/src/scenarios', 'static/src/utils/process_timeout.py']:
        path = ROOT / relative
        paths.extend(path.rglob('*.py') if path.is_dir() else [path])
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(set(paths))}


def prepare(run_specs, output, max_generation, panel, seeds, timeout):
    panel_files = {str(p.relative_to(panel[0].parent)): sha256(p)
                   for directory in panel for p in sorted(directory.rglob('*')) if p.is_file()}
    protocol = dict(schema_version=1, panel=[str(p) for p in panel], panel_files=panel_files,
        seeds=seeds, timeout_seconds=timeout, source_sha256=source_fingerprint(),
        metric='mean of all instance-seed cost / instance DLP; minimum over current survivors',
        run_counterfactuals=False, usage_gate=False, presolve_random_seed=0,
        blas_threads=1, dlp_threads=1)
    fingerprint = digest(protocol)
    jobs, members, provenance = {}, [], []
    for label, run in run_specs.items():
        snapshots = load_populations(run, max_generation)
        for g, snapshot in sorted(snapshots.items()):
            provenance.append(dict(method=label, generation=g, evidence=snapshot['evidence'],
                                   evidence_sha256=snapshot['sha256'], loader=snapshot['method'],
                                   candidate_ids=[i['id'] for i in snapshot['population']]))
            for individual in snapshot['population']:
                codes = pair_codes(individual)
                if not all(isinstance(v, str) and v.strip() for v in codes.values()):
                    raise ValueError(f'{label} g{g} #{individual["id"]}: missing code')
                code_key = digest(codes)
                key = digest(dict(protocol=fingerprint, code=code_key))
                jobs[key] = dict(key=key, code_key=code_key, codes=codes, protocol=protocol,
                                 output=str(output))
                members.append(dict(method=label, generation=g, candidate_id=individual['id'],
                    code_key=code_key, job_key=key, train_cost=individual['result']['cost_real']))
    atomic_json(output / 'protocol.json', dict(**protocol, fingerprint=fingerprint,
        max_generation=max_generation, runs={k:str(v) for k,v in run_specs.items()}))
    atomic_json(output / 'population_membership.json', provenance)
    for job in jobs.values():
        directory = output / 'code' / job['code_key']
        directory.mkdir(parents=True, exist_ok=True)
        for stage, code in job['codes'].items():
            (directory / f'{stage}.py').write_text(code)
    return protocol, jobs, members


def evaluate_job(job, dlp_costs):
    """Pool workers use the native evaluator's isolated timeout subprocess."""
    import numpy as np
    from static.src.evolve_v7.evaluator import evaluate_pair, PresolveCache, instance_id
    from static.src.scenarios.jasin_sinha import Instance
    random.seed(0)
    np.random.seed(0)
    output = Path(job['output'])
    protocol = job['protocol']
    instances = [Instance.load(p) for p in protocol['panel']]
    trace = output / 'traces' / (job['key'] + '.jsonl')
    trace.parent.mkdir(exist_ok=True)
    trace.unlink(missing_ok=True)
    started = time.monotonic()
    result = evaluate_pair(job['codes']['presolve'], job['codes']['dispatch'], instances,
        protocol['seeds'], name=job['code_key'][:12],
        cache=PresolveCache(output / 'presolve_cache' / digest(protocol)),
        run_counterfactuals=False, usage_gate=False, dlp_costs=dict(enumerate(dlp_costs)),
        timeout_seconds=protocol['timeout_seconds'], trace_path=trace)
    events = [json.loads(line) for line in trace.read_text().splitlines() if line.strip()] if trace.exists() else []
    rows = [r for r in events if r['type'] == 'simulation' and r['variant'] == 'real']
    ids = {instance_id(instance): (Path(path).name, bound)
           for instance, path, bound in zip(instances, protocol['panel'], dlp_costs)}
    tests = [dict(instance=ids[r['instance']][0], seed=r['seed'], cost=r['cost'],
                  dlp=ids[r['instance']][1], regret=r['cost']/ids[r['instance']][1],
                  simulation_seconds=r['elapsed_sec']) for r in rows]
    expected = {(Path(path).name, seed) for path in protocol['panel'] for seed in protocol['seeds']}
    complete = (len(tests) == len(expected) and {(r['instance'], r['seed']) for r in tests} == expected
                and all(math.isfinite(r['regret']) and r['regret'] > 0 for r in tests)
                and not result.error and math.isfinite(result.cost_real))
    record = dict(job_key=job['key'], code_key=job['code_key'], complete=complete,
        mean_regret=statistics.mean(r['regret'] for r in tests) if complete else None,
        mean_cost=statistics.mean(r['cost'] for r in tests) if complete else None,
        error=result.error, tests=tests, elapsed_seconds=time.monotonic()-started)
    if complete and not math.isclose(record['mean_regret'], result.regret, rel_tol=1e-12):
        raise ValueError('Seed-level mean regret differs from native evaluator')
    atomic_json(output / 'cache' / (job['key'] + '.json'), record)
    return record


def write_csv(path, rows, fields):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def export_results(output, members, results, labels, max_generation):
    candidate_rows, test_rows, points = [], [], []
    groups = {}
    for member in members:
        result = results.get(member['job_key'])
        row = dict(**member, status='pending' if result is None else 'ok' if result['complete'] else 'failed',
                   mean_regret=result['mean_regret'] if result else None,
                   mean_cost=result['mean_cost'] if result else None,
                   error=result.get('error') if result else None)
        candidate_rows.append(row)
        groups.setdefault((member['method'], member['generation']), []).append(row)
        if result:
            test_rows.extend(dict(**member, **test) for test in result['tests'])
    for label in labels:
        for g in range(max_generation+1):
            group = groups.get((label,g), [])
            good = [r for r in group if r['status']=='ok']
            best = min(good, key=lambda r:(r['mean_regret'],r['candidate_id'])) if good else None
            pending = sum(r['status']=='pending' for r in group)
            # Failed evaluations are explicitly counted; no partial-test means.
            status = 'missing_generation' if not group else 'pending' if pending else 'ok' if good else 'all_failed'
            points.append(dict(method=label,generation=g,status=status,population_size=len(group),
                successful_candidates=len(good), failed_candidates=sum(r['status']=='failed' for r in group),
                pending_candidates=pending, best_candidate_id=best['candidate_id'] if best else None,
                best_mean_regret=best['mean_regret'] if best else None,
                best_mean_cost=best['mean_cost'] if best else None,
                best_code_key=best['code_key'] if best else None))
    write_csv(output/'candidates.csv',candidate_rows,list(candidate_rows[0]))
    write_csv(output/'tests.csv',test_rows,['method','generation','candidate_id','code_key','job_key',
        'instance','seed','cost','dlp','regret','simulation_seconds'])
    write_csv(output/'generation_best.csv',points,list(points[0]))
    return points


def plot(output, points, labels):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, FuncFormatter, NullFormatter
    fig, ax = plt.subplots(figsize=(10,5.8))
    values = []
    for label in labels:
        rows = [r for r in points if r['method']==label]
        y = [r['best_mean_regret'] if r['status']=='ok' else math.nan for r in rows]
        values.extend(v for v in y if math.isfinite(v))
        ax.plot([r['generation'] for r in rows], y, marker='o',markersize=4,label=label,linewidth=1.8)
    ax.set_yscale('log')
    if values:
        lo,hi=math.log(min(values)),math.log(max(values))
        padding=max((hi-lo)*0.1,0.0002)
        ax.set_ylim(math.exp(lo-padding),math.exp(hi+padding))
        import numpy as np
        ax.set_yticks(np.geomspace(*ax.get_ylim(),7))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:.5f}'))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel('Generation (0 = initialized population)')
    ax.set_ylabel('Best population mean cost / DLP (log scale)')
    ax.set_title('Held-out performance of current-generation survivors')
    ax.grid(True,which='major',alpha=.25)
    ax.legend()
    fig.text(.5,.015,'5 held-out instances × 2 shared seeds; each point selects one individual using all 10 tests.\n'
             'Log axis zooms to observed range. Points are generation minima, not cumulative minima.',
             ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.065,1,1))
    fig.savefig(output/'regret.png',dpi=200)
    fig.savefig(output/'regret.svg')
    plt.close(fig)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-generation',type=int,default=10)
    parser.add_argument('--test-dir',type=Path,default=ROOT/'static/data/instances/basic_test20')
    parser.add_argument('--instance-count',type=int,default=5)
    parser.add_argument('--seeds',type=int,nargs='+',default=[111,222])
    parser.add_argument('--workers',type=int,default=12)
    parser.add_argument('--timeout-seconds',type=float,default=600)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--run',action='append',help='Override all default runs: LABEL=RUN_DIR (repeatable)')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--retry-failed',action='store_true')
    args=parser.parse_args(argv)
    if min(args.instance_count,args.workers,args.timeout_seconds)<=0 or args.max_generation<0 or len(set(args.seeds))!=len(args.seeds):
        parser.error('positive counts/timeouts and distinct seeds required')
    runs=DEFAULT_RUNS if not args.run else dict(item.split('=',1) for item in args.run)
    runs={label:Path(path).resolve() for label,path in runs.items()}
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    with RunLock(output):
        panel=sorted(p for p in args.test_dir.resolve().iterdir() if p.is_dir() and (p/'arrays.npz').exists())[:args.instance_count]
        if len(panel)!=args.instance_count:
            raise ValueError('Not enough test instances')
        protocol,jobs,members=prepare(runs,output,args.max_generation,panel,args.seeds,args.timeout_seconds)
        print(json.dumps(dict(population_memberships=len(members),unique_pairs=len(jobs),
            unique_simulations=len(jobs)*len(panel)*len(args.seeds),panel=[p.name for p in panel],
            seeds=args.seeds,workers=args.workers),ensure_ascii=False),flush=True)
        if args.prepare_only:
            return 0
        from static.src.scenarios.jasin_sinha import Instance
        from static.src.base_algorithm.jasin_sinha.dlp import solve_dlp
        dlp_path=output/'dlp.json'
        panel_key=digest(protocol['panel_files'])
        previous=read_json(dlp_path) if dlp_path.exists() else {}
        if previous.get('panel_key')==panel_key and previous.get('source_sha256')==protocol['source_sha256']:
            bounds=previous['costs']
        else:
            bounds=[float(solve_dlp(Instance.load(p),threads=1,output_flag=0).optimal_cost) for p in panel]
            if not all(math.isfinite(v) and v>0 for v in bounds):
                raise ValueError('Invalid DLP denominator; refusing partial-panel regret')
            atomic_json(dlp_path,dict(panel_key=panel_key,source_sha256=protocol['source_sha256'],
                                      instances=[p.name for p in panel],costs=bounds))
        (output/'cache').mkdir(exist_ok=True)
        results={}
        for key in jobs:
            path=output/'cache'/f'{key}.json'
            if path.exists():
                record=read_json(path)
                if record['complete'] or not args.retry_failed:
                    results[key]=record
        pending=[j for key,j in jobs.items() if key not in results]
        print(f'Cached {len(results)}; evaluating {len(pending)} pairs',flush=True)
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
            futures={pool.submit(evaluate_job,job,bounds):job for job in pending}
            for future in as_completed(futures):
                job=futures[future]
                result=future.result()
                results[job['key']]=result
                if len(results)%10==0 or len(results)==len(jobs):
                    points=export_results(output,members,results,runs,args.max_generation)
                    atomic_json(output/'progress.json',dict(completed=len(results),total=len(jobs),
                        failed=sum(not r['complete'] for r in results.values()),updated_at=time.time()))
                    print(f'Completed {len(results)}/{len(jobs)}; failed {sum(not r["complete"] for r in results.values())}',flush=True)
        points=export_results(output,members,results,runs,args.max_generation)
        plot(output,points,runs)
        print('Outputs: '+str(output),flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
