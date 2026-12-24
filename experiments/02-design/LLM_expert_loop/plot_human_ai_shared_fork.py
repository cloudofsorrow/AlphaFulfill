#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE / 'analysis/human_branch_tree_with_evolution'
COLORS = {'human': '#242b36', 'astra': '#146db0', 'hint': '#de7b12', 'evolution': '#14865d'}
STYLES = {0: '-', 5: '-', 11: (0, (6, 2)), 15: (0, (1.4, 1.8))}
NAMES = {'human': 'Human expert', 'astra': 'Astra-high', 'hint': 'Astra + human insight',
         'evolution': 'Evolution (no expert)'}
MARKERS = {'human': 'o', 'astra': 's', 'hint': '^', 'evolution': 'D'}


def cost_curve(rows, method):
    group = sorted((r for r in rows if r['method'] == method), key=lambda r: int(r['generation']))
    return [int(r['generation']) for r in group], [float(r['best_mean_cost']) for r in group]


def compatible_curve(path, protocol, method, generations):
    overlay_protocol = json.loads((path.parent / 'protocol.json').read_text())
    if overlay_protocol['fingerprint'] != protocol['fingerprint']:
        raise ValueError(f'{method} and historical curves must use the same test protocol')
    with path.open() as source:
        overlay = [row for row in csv.DictReader(source) if row['status'] == 'ok']
    xs, ys = cost_curve(overlay, method)
    if xs != list(generations):
        raise ValueError(f'{method} must contain a complete curve for g{generations[0]:03d}–g{generations[-1]:03d}')
    return dict(zip(xs, ys, strict=True))


def runtime_curve(spec):
    from compare_test_populations import load_populations

    populations = load_populations(Path(spec['run']), 19)
    points = []
    for generation in range(15, 20):
        if generation not in populations:
            continue
        population = populations[generation]['population']
        best_cost = min(ind['result']['cost_real'] for ind in population
                        if math.isfinite(ind['result']['cost_real']))
        eligible = []
        for ind in population:
            result = ind.get('result') or {}
            cost = result.get('cost_real')
            presolve = result.get('presolve_time_sec')
            dispatch = result.get('dispatch_time_sec')
            if not math.isfinite(cost) or cost > best_cost * 1.005:
                continue
            if result.get('error') or result.get('usage_passed') is False:
                continue
            if presolve is None or dispatch is None:
                continue
            if not math.isfinite(presolve) or not math.isfinite(dispatch) or presolve < 0 or dispatch < 0:
                continue
            eligible.append((presolve + dispatch, ind['id'], presolve, dispatch, cost))
        if not eligible:
            raise ValueError(f"No valid runtime candidate: {spec['method']} g{generation}")
        total, candidate, presolve, dispatch, cost = min(eligible, key=lambda row: (row[0], row[1]))
        points.append(dict(generation=generation, candidate_id=candidate, total_seconds=total,
                           presolve_seconds=presolve, dispatch_seconds=dispatch, train_cost=cost,
                           eligible_candidates=len(eligible), population_size=len(population)))
    return points


def draw_cost_axis(ax, rows, specs, fork, max_generation=19):
    values = []
    local_specs = [specs[0]] + [s for s in specs[1:] if s['fork_generation'] == fork]
    for spec in local_specs:
        x, costs = cost_curve(rows, spec['method'])
        pairs = [(g, value) for g, value in zip(x, costs) if g >= fork]
        values.extend(value for _, value in pairs)
        kind = spec['kind']
        ax.plot([g for g, _ in pairs], [value for _, value in pairs], color=COLORS[kind],
                linestyle=STYLES[fork], linewidth=1.8, marker=MARKERS[kind], markersize=3.8,
                markerfacecolor='white' if kind == 'astra' else COLORS[kind])
    margin = max((max(values) - min(values)) * .14, 1.)
    ax.set_ylim(min(values) - margin, max(values) + margin)
    ax.set_xlim(fork - .3, max_generation + .3)
    ax.set_xticks(list(range(fork, max_generation + 1, 2 if max_generation - fork > 8 else 1)))
    ax.set_title(f'Cost after generation {fork:03d}', loc='left', fontsize=11, pad=9)
    ax.set_xlabel('Generation')
    ax.set_ylabel('Minimum mean test cost')
    ax.grid(True, color='#e1e5ea', alpha=.7, linewidth=.6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--analysis', type=Path, default=ANALYSIS)
    parser.add_argument('--astra-mainline', type=Path, help='Add a compatible Astra trajectory CSV to the main axis')
    parser.add_argument('--codex-mainline', type=Path, help='Add a compatible Codex trajectory CSV to the main axis')
    args = parser.parse_args()
    analysis = args.analysis.resolve()
    output = args.output.resolve()
    if output.suffix.lower() != '.svg':
        parser.error('The paper figure is SVG-only; use an .svg output path.')
    os.environ.setdefault('MPLCONFIGDIR', str(analysis / '.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter
    import numpy as np

    with (analysis / 'generation_best_cost.csv').open() as source:
        rows = list(csv.DictReader(source))
    astra = codex = None
    if args.astra_mainline or args.codex_mainline:
        protocol = json.loads((analysis / 'protocol.json').read_text())
        if args.astra_mainline:
            astra = compatible_curve(args.astra_mainline, protocol, 'guided', range(19))
        if args.codex_mainline:
            codex = compatible_curve(args.codex_mainline, protocol, 'codex_autonomous', range(1, 8))
    specs = json.loads((analysis / 'branches.json').read_text())
    reference = statistics.mean(json.loads((analysis / 'dlp.json').read_text())['costs'])
    runtime_path = analysis / 'runtime_curves.json'
    if runtime_path.is_file():
        runtime = json.loads(runtime_path.read_text())
    else:
        runtime = {spec['method']: runtime_curve(spec) for spec in specs
                   if spec['kind'] == 'human' or spec['fork_generation'] == 15}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.5,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.unicode_minus': False, 'svg.fonttype': 'none'})
    fig = plt.figure(figsize=(13.4, 8.6), facecolor='white')
    grid = fig.add_gridspec(2, 3, height_ratios=(2.25, 1.2), left=.065, right=.985,
                            bottom=.09, top=.86, hspace=.42, wspace=.31)
    ax = fig.add_subplot(grid[0, :])
    transform = lambda value: value - reference
    values = [float(r['best_mean_cost']) for r in rows if r['status'] == 'ok']
    if astra:
        values.extend(astra.values())
    if codex:
        values.extend(codex.values())
    for spec in specs:
        x, costs = cost_curve(rows, spec['method'])
        kind, fork = spec['kind'], spec['fork_generation']
        label = NAMES[kind] if kind == 'human' else f'{NAMES[kind]} @ g{fork:03d}'
        ax.plot(x, [transform(value) for value in costs], color=COLORS[kind], linestyle=STYLES[fork],
                linewidth=2.5 if kind == 'human' else 1.75, marker=MARKERS[kind],
                markersize=4.0 if kind == 'human' else 4.2,
                markerfacecolor='white' if kind == 'astra' else COLORS[kind], label=label,
                alpha=.94, zorder=4 if kind == 'human' else 3)
    if astra:
        ax.plot(list(astra), [transform(v) for v in astra.values()], color='#7b3599',
                linewidth=2.4, marker='o', markersize=4.2, zorder=5,
                label='Astra generator + DeepSeek expert')
    if codex:
        ax.plot(list(codex), [transform(v) for v in codex.values()], color='#b73849',
                linewidth=2.4, marker='v', markersize=4.8, zorder=5,
                label='Codex self-evolution', gid='codex-self-evolution')
    ax.set_yscale('log')
    displayed = [transform(value) for value in values]
    lo, hi = math.log(min(displayed)), math.log(max(displayed))
    padding = max((hi - lo) * .12, .02)
    ax.set_ylim(math.exp(lo - padding), math.exp(hi + padding))
    ax.set_yticks(np.geomspace(*ax.get_ylim(), 7))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value + reference:,.1f}'))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(-.3, 19.35)
    ax.set_xticks(range(20))
    ax.set_xlabel('Generation')
    ax.set_ylabel('Minimum mean test cost\n(log-scaled DLP gap; raw-cost ticks)')
    ax.grid(True, axis='y', color='#d9dde3', alpha=.65, linewidth=.7)
    ax.grid(True, axis='x', color='#e9edf2', alpha=.45, linewidth=.5)
    human_x, human_costs = cost_curve(rows, 'human')
    human = dict(zip(human_x, human_costs))
    for generation in (5, 11, 15):
        ax.axvline(generation, color='#8e99a5', linestyle='--', linewidth=1, zorder=0)
        ax.scatter([generation], [transform(human[generation])], s=85, facecolor='white',
                   edgecolor=COLORS['human'], linewidth=1.5, zorder=6)
        if astra:
            ax.scatter([generation], [transform(astra[generation])], s=60, facecolor='white',
                       edgecolor='#7b3599', linewidth=1.5, zorder=6)
    ax.legend(loc='upper right', ncol=2, frameon=True, facecolor='white',
              edgecolor='#e1e5ea', fontsize=8.2, columnspacing=1.3, handlelength=2.8)
    draw_cost_axis(fig.add_subplot(grid[1, 0]), rows, specs, 5)
    draw_cost_axis(fig.add_subplot(grid[1, 1]), rows, specs, 11)
    runtime_ax = fig.add_subplot(grid[1, 2])
    for spec in specs:
        if spec['kind'] != 'human' and spec['fork_generation'] != 15:
            continue
        points = runtime[spec['method']]
        kind = spec['kind']
        runtime_ax.plot([p['generation'] for p in points], [p['total_seconds'] for p in points],
                        color=COLORS[kind], linestyle=STYLES[spec['fork_generation']],
                        linewidth=2.2 if kind == 'human' else 1.8, marker=MARKERS[kind],
                        markersize=4.0, markerfacecolor='white' if kind == 'astra' else COLORS[kind])
    runtime_ax.set_xlim(14.7, 19.3)
    runtime_ax.set_xticks(range(15, 20))
    runtime_ax.set_ylim(0, .73)
    runtime_ax.set_title('Generation 15: runtime-focused selection\nCost within 0.5% of generation best',
                         loc='left', fontsize=10.5, pad=9)
    runtime_ax.set_xlabel('Generation')
    runtime_ax.set_ylabel('Minimum recorded P + D time (s)')
    runtime_ax.grid(True, color='#e1e5ea', alpha=.7, linewidth=.6)
    title = ('DeepSeek and Astra Evolution with Expert Guidance'
             if astra else 'Human and AI Experts from Shared Populations')
    if codex:
        title = 'Expert-Guided Evolution and Codex Self-Evolution'
    fig.suptitle(title, x=.065, y=.965,
                 ha='left', fontsize=16, fontweight='bold')
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format='svg', bbox_inches='tight', pad_inches=.08, facecolor='white')
    plt.close(fig)
    print(json.dumps({'output': str(output), 'runtime': runtime}, ensure_ascii=False))


if __name__ == '__main__':
    main()
