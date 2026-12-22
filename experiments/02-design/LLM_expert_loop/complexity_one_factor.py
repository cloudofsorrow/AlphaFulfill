"""Paired, one-factor scaling study for three frozen fulfillment policies."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
import math
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import random
import shutil
from statistics import fmean
import subprocess
from time import perf_counter, process_time

import compare_test_populations as replay
from compare_codex_batches import SOURCE as CODEX_SOURCE
from complexity_stress_expert import DEEPSEEK, INSTANCE_ROOT, OUTPUT as PREVIOUS_OUTPUT, dlp_bound, records
from experiment_store import RunLock, atomic_json, read_json, sha256
from experiments.v7_679_paper.config import ARRIVAL_SEEDS
from static.src.scenarios.jasin_sinha import Instance, LEGACY_SIZE_MASS, _build_inventory_poisson, make_instance
from static.src.utils.process_timeout import with_process_timeout

import numpy as np


INSTANCES = INSTANCE_ROOT / 'one-factor-5x10-v2'
OUTPUT = PREVIOUS_OUTPUT.with_name('one-factor-5x10-v2')
SUPERSEDED_INSTANCES = INSTANCE_ROOT / 'one-factor-5x10'
SUPERSEDED_OUTPUT = PREVIOUS_OUTPUT.with_name('one-factor-5x10')
AUTO_THREADS_OUTPUT = OUTPUT.with_name(OUTPUT.name + '-auto-threads')
INSTANCE_SEEDS = (8901, 8902, 8903, 8904, 8905)
BASKET_COUNTS = (5, 5, 4, 4, 3, 3, 2)
SKU_SLOTS = sum(size * n for size, n in enumerate(BASKET_COUNTS, 1))
WAREHOUSE_CAP = 20
AXES = {
    'cities': ('Cities', 'city count', 10),
    'sku': ('Active SKUs', 'active SKU count', 20),
    'order_types': ('Order combinations', 'unique order types', 26),
    'max_basket': ('Maximum basket size', 'items per order', 7),
    'warehouses': ('Warehouse count at 40 cities', 'physical warehouses', 4),
}
POLICIES = {
    'astra': ('Astra + DeepSeek expert', '#773892', 'o'),
    'deepseek': ('DeepSeek + Astra expert', '#166ba6', 's'),
    'codex': ('Codex self-evolution', '#ba5040', '^'),
}


def design():
    defaults = dict(cities=10, sku=20, order_types=26, max_basket=7, warehouses=4)
    caps = dict(cities=99, sku=SKU_SLOTS, order_types=sum(math.comb(20, k) for k in range(1, 8)),
                max_basket=90, warehouses=WAREHOUSE_CAP)
    reasons = dict(cities='99 unique cities in the bundled city pool',
                   sku='90 SKU slots across the 26 fixed-cardinality order types',
                   warehouses='20 physical warehouses requested as the experiment cap; one additional fallback')
    settings, points = {}, []
    for axis in AXES:
        for multiplier in (1, 3, 10):
            requested = defaults[axis] * multiplier
            actual = min(requested, caps[axis])
            params = defaults | {axis: actual}
            if axis == 'warehouses':
                params['cities'] = 40
            case = 'basic' if multiplier == 1 and axis != 'warehouses' else f'{axis}_{actual}'
            if axis == 'max_basket':
                params['sku'] = 90
                if multiplier == 1:
                    case = 'sku_90'
            settings[case] = params
            points.append(dict(axis=axis, case=case, multiplier=multiplier, requested=requested, actual=actual,
                               actual_multiplier=actual / defaults[axis],
                               cap_reason=reasons.get(axis, '') if actual != requested else '', **params))
    return settings, points


def make_catalog(counts, n_items, seed):
    rng = np.random.default_rng(seed)
    unused = list(rng.permutation(n_items))
    types, seen = [], set()
    for size, count in enumerate(counts, 1):
        for _ in range(count):
            forced = unused[:size]
            del unused[:size]
            choices = sorted(set(range(n_items)) - set(forced))
            while True:
                extra = rng.choice(choices, size=size - len(forced), replace=False)
                order = tuple(sorted(map(int, [*forced, *extra])))
                if order not in seen:
                    break
            types.append(order)
            seen.add(order)
    if unused:
        raise ValueError(f'{len(unused)} requested SKUs were never assigned to an order type')
    return types


def catalog(params, seed):
    scale = params['order_types'] // sum(BASKET_COUNTS)
    counts = [min(n * scale, math.comb(params['sku'], size)) for size, n in enumerate(BASKET_COUNTS, 1)]
    shortfall = params['order_types'] - sum(counts)
    for index in range(shortfall):
        eligible = [i for i, count in enumerate(counts) if count < math.comb(params['sku'], i + 1)]
        counts[eligible[index % len(eligible)]] += 1
    types = make_catalog(counts, params['sku'], seed)
    weights = np.array([LEGACY_SIZE_MASS[len(order)] / counts[len(order) - 1] for order in types])
    if params['max_basket'] > len(BASKET_COUNTS):
        rng = np.random.default_rng(seed + 20000)
        pool = set(range(params['sku']))
        for index in (-2, -1):
            original = types[index]
            while True:
                extra = rng.choice(sorted(pool - set(original)), params['max_basket'] - len(original), replace=False)
                enlarged = tuple(sorted(map(int, [*original, *extra])))
                if enlarged not in types:
                    types[index] = enlarged
                    break
    return types, weights / weights.sum()


def generate(settings):
    import pandas as pd

    rows, paths = [], {}
    geometry = {}
    prior_manifest = SUPERSEDED_INSTANCES / 'manifest.json'
    prior = {row['instance']: row for row in read_json(prior_manifest)['instances']} if prior_manifest.is_file() else {}
    for case, params in settings.items():
        for seed in INSTANCE_SEEDS:
            name = f'{case}_{seed}'
            folder = INSTANCES / case / name
            types, weights = catalog(params, seed)
            previous = prior.get(name)
            files = ('arrays.npz', 'meta.json')
            if previous and all(previous[k] == v for k, v in params.items()) and not folder.exists():
                source = Path(previous['path'])
                if replay.digest({f: sha256(source / f) for f in files}) != previous['sha256']:
                    raise ValueError(f'Original instance files differ from the manifest: {source}')
                shutil.copytree(source, folder)
            if not (folder / 'arrays.npz').is_file() or not (folder / 'meta.json').is_file():
                common = dict(n_regions=params['cities'], n_facilities=params['warehouses'] + 1,
                              n_items=params['sku'], city_selection='random', seed=seed)
                key = (common['n_regions'], common['n_facilities'], common['n_items'], seed)
                if key not in geometry:
                    if case.startswith('cities_'):
                        basic = geometry.get((10, 5, 20, seed))
                        if basic is None:
                            basic = Instance.load(INSTANCES / 'basic' / f'basic_{seed}')
                        common['facilities'] = pd.DataFrame(basic.meta['facilities'])
                    geometry[key] = make_instance(**common, name=name)
                base = geometry[key]
                lam = 0.9 * np.outer(weights, base.region_pop / base.region_pop.sum())
                stock = _build_inventory_poisson(np.random.default_rng(seed + 10000), base.n_items, base.n_facilities,
                                                 base.n_regions, types, lam, base.d, base.T, 0.5, 0.9)
                instance = replace(base, n_order_types=len(types), order_types=types, lam=lam,
                                   lam0=1.0 - float(lam.sum()), S=stock,
                                   meta=dict(base.meta, name=name, max_order_size=params['max_basket'],
                                             scenario=case, order_size_strategy='fixed-size-strata'))
                instance.save(folder.parent, name)
            instance = Instance.load(folder)
            active = len({item for order in instance.order_types for item in order})
            observed = dict(cities=instance.n_regions, sku=active, order_types=len(instance.order_types),
                            max_basket=max(map(len, instance.order_types)), warehouses=instance.n_facilities - 1)
            if (observed != params or instance.n_items != active or instance.order_types != types
                    or len(set(instance.order_types)) != len(types) or instance.T != 10000
                    or not np.allclose(instance.lam.sum(axis=1), .9 * weights, rtol=1e-12, atol=0)):
                raise ValueError(f'Unexpected dimensions or demand in {folder}: {observed}, wanted {params}')
            paths[name] = (case, folder)
            rows.append(dict(case=case, instance=name, path=str(folder), generator_seed=seed, **observed,
                             n_facilities_with_fallback=instance.n_facilities,
                             expected_basket_size=float(weights @ np.array(list(map(len, types)))),
                             horizon=instance.T, sha256=replay.digest({f: sha256(folder / f)
                                                                      for f in ('arrays.npz', 'meta.json')})))
    return paths, rows


def frozen_policies():
    astra_source = PREVIOUS_OUTPUT.parents[2] / 'runs/astra-deepseek-001/individuals/00746'
    astra = {stage: (astra_source / f'{stage}.py').read_text() for stage in ('presolve', 'dispatch')}
    deep = next(row for row in read_json(PREVIOUS_OUTPUT / 'selected_candidates.json')
                if row['method'] == 'deepseek_astra' and row['generation'] == 18 and row['candidate_id'] == 453)
    deep_path = DEEPSEEK / 'code' / deep['code_key']
    deep_codes = {stage: (deep_path / f'{stage}.py').read_text() for stage in ('presolve', 'dispatch')}
    if replay.digest(deep_codes) != deep['code_key']:
        raise ValueError('DeepSeek policy snapshot differs from its evaluated version')
    codex_source = CODEX_SOURCE / 'final/policy.py'
    codex_record = next((CODEX_SOURCE / 'exploration/evaluations').glob('*g07-terminal_fast/result.json'))
    if sha256(codex_source) != read_json(codex_record)['policy_sha256']:
        raise ValueError('The Codex final policy has changed')
    policies = dict(astra=astra, deepseek=deep_codes,
                    codex=dict(presolve=None, dispatch=codex_source.read_text()))
    sources = dict(astra=str(astra_source), deepseek=str(deep_path), codex=str(codex_source))
    return policies, {name: dict(source=sources[name], code_sha256=replay.digest(codes))
                      for name, codes in policies.items()}


def warehouse_codex_route(policy, output):
    source = Path(__file__).with_name('codex_warehouse_route.c')
    library = output / 'cache' / f'codex-route-{sha256(source)[:16]}.so'
    if not library.is_file():
        subprocess.run(['gcc', '-O3', '-std=c99', '-shared', '-fPIC', str(source), '-lm', '-o', str(library)], check=True)
    setup = 'subsets=np.array([[bool(m & (1<<k)) for k in range(K)] for m in range(1,1<<K)])\nbox=subsets @ inst.b'
    original = ('    values=np.where(subsets[:,:,None],costs[None,:,:],1e12)\n'
                '    choice=values.argmin(axis=1)\n'
                '    score=values.min(axis=1).sum(axis=1)+box[:,j]\n'
                '    best=choice[score.argmin()]')
    if setup not in policy or original not in policy:
        raise ValueError('The Codex subset enumerator changed; revalidate the equivalent warehouse router')
    adapter = f'''import ctypes
_mask_library = ctypes.CDLL({str(library)!r})
_choose_mask = _mask_library.codex_route
_choose_mask.argtypes = (np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'),
                         np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'),
                         ctypes.c_uint, ctypes.c_uint)
_choose_mask.restype = ctypes.c_uint32
_fees_by_region = np.ascontiguousarray(inst.b.T)
'''
    routing = '''    mask = _choose_mask(np.ascontiguousarray(costs), _fees_by_region[j], K, len(items))
    if not mask:
        raise ValueError('No feasible Codex warehouse subset')
    opened = [k for k in range(K) if mask & (1 << k)]
    best = np.asarray(opened)[costs[opened].argmin(axis=0)]'''
    return policy.replace(setup, adapter, 1).replace(original, routing, 1)


def single_thread_highs(policy):
    original = 'from scipy.optimize import linprog'
    adapter = '''from scipy.optimize import linprog as _native_linprog, OptimizeWarning as _OptimizeWarning
import warnings as _warnings

def linprog(*args, **kwargs):
    options = dict(kwargs.pop('options', {}) or {}, threads=1)
    with _warnings.catch_warnings():
        _warnings.filterwarnings('ignore', message='Unrecognized options detected.*', category=_OptimizeWarning)
        return _native_linprog(*args, **kwargs, options=options)
'''
    if original not in policy:
        raise ValueError('Expected the frozen Codex policy to import scipy.optimize.linprog')
    return policy.replace(original, adapter, 1)


def reuse_previous_cache(output, dimensions, sources):
    for directory in (AUTO_THREADS_OUTPUT, SUPERSEDED_OUTPUT):
        previous = directory / 'protocol.json'
        if not previous.is_file():
            continue
        old = read_json(previous)
        if old['policies'] != sources or old['arrival_seeds'] != list(ARRIVAL_SEEDS):
            continue
        previous_hashes = {row['instance']: row['sha256'] for row in old['dimensions']}
        for row in dimensions:
            name = row['instance']
            if previous_hashes.get(name) != row['sha256']:
                continue
            for file in (directory / 'cache').glob(f'*{name}*'):
                if file.suffix not in ('.pkl', '.json') or (file.suffix == '.json' and '-codex-' in file.name):
                    continue
                target = output / 'cache' / file.name
                if not target.exists():
                    shutil.copyfile(file, target)


@with_process_timeout(timeout_param='timeout_seconds')
def prepare_policy(path, code, artifact_path, *, timeout_seconds):
    from static.src.evolve_v7.artifacts import DEFAULT_MAX_ARTIFACT_BYTES
    from static.src.evolve_v7.interface import run_presolve

    if artifact_path.is_file():
        return
    random.seed(0)
    np.random.seed(0)
    instance = Instance.load(path)
    if code is None:
        data = (None, 0.0, 0.0)
    else:
        now = process_time()
        result = run_presolve(code, instance, max_artifact_bytes=DEFAULT_MAX_ARTIFACT_BYTES)
        cpu = process_time() - now
        if not result.ok:
            raise RuntimeError(result.error)
        data = (result.artifact, result.elapsed_sec, cpu)
    temporary = artifact_path.with_suffix(f'.{os.getpid()}.tmp')
    try:
        temporary.write_bytes(pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL))
        temporary.replace(artifact_path)
    finally:
        temporary.unlink(missing_ok=True)


@with_process_timeout(timeout_param='timeout_seconds')
def run_seed(path, dispatch, artifact_path, seed, output, *, timeout_seconds):
    from static.src.base_algorithm.jasin_sinha.simulator import simulate
    from static.src.evolve_v7.interface import make_dispatcher

    artifact, presolve_wall, presolve_cpu = pickle.loads(artifact_path.read_bytes())
    instance = Instance.load(path)
    random.seed(0)
    np.random.seed(0)
    start, cpu = perf_counter(), process_time()
    dispatcher = make_dispatcher(dispatch, instance, artifact)
    dispatch_sec = 0.0

    def timed_dispatch(q, j, S, rng, t):
        nonlocal dispatch_sec
        started = perf_counter()
        allocation = dispatcher(q, j, S, rng, t)
        dispatch_sec += perf_counter() - started
        return allocation

    simulation = simulate(instance, timed_dispatch, seed=seed, policy_name=output.stem, pass_period=True)
    wall, cpu = perf_counter() - start, process_time() - cpu
    if not math.isfinite(simulation.total_cost):
        raise ValueError('Nonfinite fulfillment cost')
    row = dict(status='ok', cost=simulation.total_cost, arrivals=simulation.n_arrivals,
               dispatch_total_sec=dispatch_sec, dispatch_ms_per_order=1000 * dispatch_sec / max(simulation.n_arrivals, 1),
               presolve_wall_s=presolve_wall, online_wall_s=wall, total_wall_s=presolve_wall + wall,
               presolve_cpu_s=presolve_cpu, online_cpu_s=cpu, total_cpu_s=presolve_cpu + cpu)
    atomic_json(output, row)
    return row


def run_panel(output, paths, policies, warehouse_dispatch, workers, timeout):
    cache = output / 'cache'
    results, bounds, errors = {}, {}, {}
    pending, ready = deque(), deque()
    # Queue either one bound or one shared presolve per instance and method.
    priority = ('warehouses', 'cities', 'order_types', 'max_basket', 'sku', 'basic')
    def task_priority(name):
        case = paths[name][0]
        seed = int(name.rsplit('_', 1)[1])
        if case == 'basic':
            return seed, priority.index(case), 0
        axis, actual = case.rsplit('_', 1)
        return seed, priority.index(axis), -int(actual)

    names = sorted(paths, key=task_priority)
    for name in names:
        bound_file = cache / f'dlp-{name}.json'
        if bound_file.is_file():
            bounds[name] = read_json(bound_file)
        else:
            pending.append(('dlp', name, None, None))
        for policy in policies:
            missing = []
            for seed in ARRIVAL_SEEDS:
                pair = (name, policy, seed)
                final = cache / f'{name}-{policy}-{seed}.json'
                if final.is_file():
                    results[pair] = read_json(final)
                else:
                    missing.append(seed)
            if missing:
                pending.append(('presolve', name, policy, missing))

    def progress():
        atomic_json(output / 'progress.json', dict(completed=len(results), errors=len(errors),
                     bounds=len(bounds), total=len(paths) * len(policies) * len(ARRIVAL_SEEDS)))

    progress()
    last = len(results)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        active = {}
        while pending or ready or active:
            while len(active) < workers and (ready or pending):
                stage, name, method, seeds = ready.popleft() if ready else pending.popleft()
                path = paths[name][1]
                artifact = cache / f'{name}-{method}.pkl'
                if stage == 'dlp':
                    future = pool.submit(dlp_bound, path, cache / f'dlp-{name}.json')
                elif stage == 'presolve':
                    future = pool.submit(prepare_policy, path, policies[method]['presolve'], artifact,
                                         timeout_seconds=timeout)
                else:
                    dispatch = warehouse_dispatch if method == 'codex' and name.startswith('warehouses_') else policies[method]['dispatch']
                    future = pool.submit(run_seed, path, dispatch, artifact, seeds,
                                         cache / f'{name}-{method}-{seeds}.json', timeout_seconds=timeout)
                active[future] = stage, name, method, seeds
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                stage, name, method, seeds = active.pop(future)
                try:
                    result = future.result()
                except Exception as exc:
                    message = f'{stage}: {exc}'
                    errors[name, method, tuple(seeds) if isinstance(seeds, list) else seeds] = message
                    print(name, method, message, flush=True)
                    continue
                if stage == 'presolve':
                    ready.extend(('simulate', name, method, seed) for seed in seeds)
                elif stage == 'dlp':
                    bounds[name] = result
                else:
                    results[name, method, seeds] = result
            if len(results) - last >= 50:
                progress()
                last = len(results)
                print(f'{last} runs and {len(bounds)} DLPs complete, {len(errors)} errors', flush=True)
    progress()
    return results, bounds, errors


def summarize(output, paths, points, results, bounds):
    samples, groups = [], defaultdict(list)
    for (name, method, seed), row in sorted(results.items()):
        case = paths[name][0]
        dlp = bounds.get(name, {}).get('cost')
        implementation = 'frozen'
        if method == 'codex':
            implementation = 'item-subset DP, single-thread HiGHS' if case.startswith('warehouses_') else 'single-thread HiGHS'
        sample = dict(case=case, method=method, instance=name, seed=seed, dlp=dlp,
                      implementation=implementation, cost_over_dlp=row['cost'] / dlp if dlp else None)
        sample.update(dispatch_total_sec=None, dispatch_ms_per_order=None)
        sample.update(row)
        samples.append(sample)
        groups[case, method].append(sample)
    scores = []
    time_fields = ('presolve_wall_s', 'online_wall_s', 'total_wall_s', 'presolve_cpu_s', 'online_cpu_s', 'total_cpu_s')
    for point in points:
        for method in POLICIES:
            rows = groups[point['case'], method]
            expected = len(INSTANCE_SEEDS) * len(ARRIVAL_SEEDS)
            complete = len(rows) == expected and all(r['dlp'] for r in rows)
            timings = [r['dispatch_ms_per_order'] for r in rows if r['dispatch_ms_per_order'] is not None]
            ratio = fmean(r['cost_over_dlp'] for r in rows) if complete else None
            scores.append(dict(**point, method=method, complete_cases=len(rows),
                               implementation=rows[0]['implementation'] if rows else None,
                               mean_cost=fmean(r['cost'] for r in rows) if complete else None,
                               mean_cost_over_dlp=ratio, regret_pct=(ratio - 1) * 100 if complete else None,
                               timed_cases=len(timings),
                               mean_dispatch_ms_per_order=fmean(timings) if len(timings) == expected else None,
                               **{f'mean_{k}': fmean(r[k] for r in rows) if complete else None for k in time_fields}))
    if samples:
        replay.write_csv(output / 'tests.csv', samples, list(samples[0]))
    replay.write_csv(output / 'scenario_summary.csv', scores, list(scores[0]))
    return scores


def plot(output, scores):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none', 'axes.spines.top': False,
                         'axes.spines.right': False, 'font.size': 10, 'axes.labelcolor': '#242d3a',
                         'xtick.color': '#424c5a', 'ytick.color': '#424c5a'})
    fig, axes = plt.subplots(2, len(AXES), figsize=(18, 7), sharex='col')
    fig.subplots_adjust(left=.07, right=.985, top=.79, bottom=.18, wspace=.32, hspace=.26)
    styles = ('-', '--', '-.')
    metrics = ('mean_cost', 'mean_dispatch_ms_per_order')
    pending = []
    timing_counts = {}
    case_count = len(INSTANCE_SEEDS) * len(ARRIVAL_SEEDS)
    for column, (axis, (title, _, _)) in enumerate(AXES.items()):
        top, bottom = axes[:, column]
        if column:
            bottom.sharey(axes[1, 0])
            bottom.tick_params(labelleft=False)
        rows_by_method = {method: sorted((r for r in scores if r['axis'] == axis and r['method'] == method),
                                         key=lambda r: int(r['multiplier'])) for method in POLICIES}
        reference = next(iter(rows_by_method.values()))
        labels = [f'{r["multiplier"]}×\n{r["actual"]}' for r in reference]
        for (method, (label, color, marker)), style in zip(POLICIES.items(), styles):
            rows = rows_by_method[method]
            if [(r['multiplier'], r['actual']) for r in rows] != [(r['multiplier'], r['actual']) for r in reference]:
                raise ValueError(f'Incomplete scale settings for {axis} {method}')
            for metric, ax in zip(metrics, (top, bottom)):
                ax.plot(range(len(rows)), [float(r[metric]) if r.get(metric) not in (None, '') else math.nan for r in rows],
                        color=color, marker=marker, linestyle=style, linewidth=1.9, markersize=6.2,
                        markerfacecolor='white', markeredgewidth=1.4, label=label, gid=f'{axis}-{method}-{metric}')
            pending.extend(f'{label} · {title} ({r["actual"]}) · {r["complete_cases"]}/{case_count}'
                           for r in rows if int(r['complete_cases']) < case_count)
            timing_counts.update({(r['case'], method): int(r.get('timed_cases') or 0) for r in rows})
        for ax in (top, bottom):
            ax.grid(axis='y', color='#d9dfe7', linewidth=.7)
            ax.set_axisbelow(True)
            ax.margins(x=.12, y=.12)
            ax.spines['left'].set_color('#aab5c3')
            ax.spines['bottom'].set_color('#aab5c3')
        top.set_title(title, fontsize=12, loc='left', weight='bold', pad=11)
        top.yaxis.set_major_locator(MaxNLocator(nbins=4))
        top.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        bottom.set_xticks(range(len(labels)), labels)
    axes[0, 0].set_ylabel('Mean cost')
    axes[1, 0].set_yscale('log')
    if not any(row.get('mean_dispatch_ms_per_order') not in (None, '') for row in scores):
        axes[1, 0].set_ylim(0.1, 1000)
    axes[1, 0].set_ylabel('Mean online dispatch (ms/order, log scale)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, bbox_to_anchor=(.07, .89), loc='lower left', ncol=3, frameon=False,
               borderaxespad=0, handlelength=2.8, columnspacing=2)
    fig.suptitle('Cost and runtime under one-factor scaling', x=.07, y=.965, ha='left', weight='bold', fontsize=20)
    fig.text(.07, .095, 'Ticks show requested scale and actual count. Runtime counts online dispatch calls only.',
             color='#475364', fontsize=9.5)
    fig.text(.07, .06, 'Maximum basket uses 90 SKUs. Warehouse count uses 40 cities and Codex item-subset routing.',
             color='#475364', fontsize=9.5)
    notes = []
    if pending:
        notes.append('Cost pending  ·  ' + '  |  '.join(pending))
    if sum(timing_counts.values()) < len(timing_counts) * case_count:
        notes.append(f'Dispatch timing  ·  {sum(timing_counts.values()):,}/{len(timing_counts) * case_count:,} replays measured')
    if notes:
        fig.text(.07, .025, '     |     '.join(notes), color='#7a4242', fontsize=9.5, weight='medium')
    target = output / 'cost_and_runtime.svg'
    temporary = output / f'.cost-and-runtime-{os.getpid()}.svg'
    try:
        fig.savefig(temporary, format='svg', facecolor='white')
        temporary.replace(target)
    finally:
        plt.close(fig)
        temporary.unlink(missing_ok=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=64)
    parser.add_argument('--timeout', type=int, default=2400)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--plot-only', action='store_true', help='Render the combined chart from the existing summary CSV')
    args = parser.parse_args()
    if min(args.workers, args.timeout) < 1:
        parser.error('workers and timeout must be positive')
    output = args.output.resolve()
    if args.plot_only:
        print(plot(output, records(output / 'scenario_summary.csv')), flush=True)
        return
    (output / 'cache').mkdir(parents=True, exist_ok=True)
    INSTANCES.mkdir(parents=True, exist_ok=True)
    with RunLock(output):
        settings, points = design()
        paths, dimensions = generate(settings)
        policies, sources = frozen_policies()
        policies['codex']['dispatch'] = single_thread_highs(policies['codex']['dispatch'])
        warehouse_dispatch = warehouse_codex_route(policies['codex']['dispatch'], output)
        protocol = dict(points=points, dimensions=dimensions, policies=sources, arrival_seeds=ARRIVAL_SEEDS,
                        source_sha256=replay.source_fingerprint(),
                        codex_highs_threads=1, codex_dispatch_sha256=replay.digest(policies['codex']['dispatch']),
                        warehouse_codex_dispatch_sha256=replay.digest(warehouse_dispatch),
                        performance='Mean raw cost and wall/CPU presolve + online times; unweighted mean Cost/DLP.')
        signature = replay.digest(protocol)
        manifest = output / 'protocol.json'
        if manifest.is_file() and read_json(manifest)['signature'] != signature:
            raise ValueError('The protocol differs from the stored results')
        atomic_json(manifest, dict(**protocol, signature=signature))
        atomic_json(INSTANCES / 'manifest.json', dict(settings=settings, scenarios=points, instances=dimensions))
        replay.write_csv(output / 'instance_dimensions.csv', dimensions, list(dimensions[0]))
        reuse_previous_cache(output, dimensions, sources)
        print(f'{len(paths)} instances, {len(paths) * len(ARRIVAL_SEEDS) * len(policies)} simulations, '
              f'{args.workers} parallel workers', flush=True)
        results, bounds, errors = run_panel(output, paths, policies, warehouse_dispatch, args.workers, args.timeout)
        atomic_json(output / 'dlp_bounds.json', bounds)
        scores = summarize(output, paths, points, results, bounds)
        atomic_json(output / 'errors.json', [dict(task=str(key), error=message) for key, message in errors.items()])
        plot(output, scores)
        if errors:
            raise SystemExit(f'{len(errors)} tasks failed; data and logs are in {output}')
        print(output, flush=True)


if __name__ == '__main__':
    main()
