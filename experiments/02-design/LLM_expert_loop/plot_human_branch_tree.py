#!/usr/bin/env python3
"""True-coordinate cost branch tree plus per-fork detail panels."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics

COLORS = {'human': '#242b36', 'astra': '#146db0', 'hint': '#de7b12', 'evolution': '#14865d'}
STYLES = {0: '-', 5: '-', 11: (0, (6, 2)), 15: (0, (1.4, 1.8))}
NAMES = {'human': 'Human expert', 'astra': 'Astra-high', 'hint': 'Astra + human insight',
         'evolution': 'Evolution（无专家引导）'}
MARKERS = {'human': 'o', 'astra': 's', 'hint': '^', 'evolution': 'D'}


def curve(rows, method):
    group = sorted((r for r in rows if r['method'] == method), key=lambda r: int(r['generation']))
    return [int(r['generation']) for r in group], [
        float(r['best_mean_cost']) if r['status'] == 'ok' else math.nan for r in group]


def validate_anchors(rows, specs):
    human = {g: y for g, y in zip(*curve(rows, 'human'))}
    for spec in specs[1:]:
        x, y = curve(rows, spec['method'])
        if not x or x[0] != spec['fork_generation']:
            raise ValueError('branch must start at its actual fork generation')
        if not math.isclose(y[0], human[x[0]], rel_tol=1e-12, abs_tol=1e-7):
            raise ValueError('branch cost at the fork must equal the Human trunk')


def render(rows, specs, output, *, reference):
    output = Path(output)
    os.environ.setdefault('MPLCONFIGDIR', str(output / '.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, NullFormatter
    import numpy as np
    font = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 10,
        'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none'})
    output = Path(output)
    validate_anchors(rows, specs)
    values = [float(r['best_mean_cost']) for r in rows if r['status'] == 'ok']
    if not values:
        raise ValueError('no complete points')
    if min(values) <= reference:
        raise ValueError('log-gap requires every cost to exceed the common DLP reference; refusing clipping')
    max_g = max(int(r['generation']) for r in rows)
    human_x, human_y = curve(rows, 'human')
    human = dict(zip(human_x, human_y))
    kinds = list(dict.fromkeys(spec['kind'] for spec in specs))
    has_controls = 'evolution' in kinds

    for log_gap in (True, False):
        transform = (lambda value: value-reference) if log_gap else (lambda value: value)
        fig = plt.figure(figsize=(15.5, 10.5), facecolor='white')
        grid = fig.add_gridspec(2, 3, height_ratios=(2.5, 1.15),
            left=.09, right=.79, bottom=.14, top=.88, hspace=.46, wspace=.35)
        ax = fig.add_subplot(grid[0, :])
        endpoints = []
        for spec in specs:
            x, costs = curve(rows, spec['method'])
            y = [transform(v) for v in costs]
            kind, fork = spec['kind'], spec['fork_generation']
            ax.plot(x, y, color=COLORS[kind], linestyle=STYLES[fork],
                linewidth=2.8 if kind == 'human' else 1.9, alpha=.92,
                marker=MARKERS[kind],
                markersize=4 if kind == 'human' else 4.5,
                markerfacecolor='white' if kind == 'astra' else COLORS[kind],
                zorder=4 if kind == 'human' else 3)
            valid = [(g,v) for g,v in zip(x,costs) if math.isfinite(v)]
            if valid:
                g, v = valid[-1]
                endpoints.append((spec, g, v))
        displayed = [transform(v) for v in values]
        if log_gap:
            ax.set_yscale('log')
            lo, hi = math.log(min(displayed)), math.log(max(displayed))
            padding = max((hi-lo)*.12, .02)
            ax.set_ylim(math.exp(lo-padding), math.exp(hi+padding))
            ax.set_yticks(np.geomspace(*ax.get_ylim(), 7))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y+reference:,.1f}'))
            ax.yaxis.set_minor_formatter(NullFormatter())
        else:
            lo, hi = min(displayed), max(displayed)
            padding = max((hi-lo)*.12, 1)
            ax.set_ylim(lo-padding, hi+padding)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:,.1f}'))
        ax.set_xlim(-.3, max_g+.45)
        ax.set_xticks(range(max_g+1))
        ax.set_xlabel('迭代代数（g000 为初始化种群）')
        ax.set_ylabel('当代种群最低平均测试 cost\n' + ('对数展开，刻度为真实 cost' if log_gap else '线性刻度'))
        ax.grid(True, axis='y', color='#d9dde3', alpha=.65, linewidth=.7)
        ax.grid(True, axis='x', color='#e9edf2', alpha=.5, linewidth=.5)
        for g in (5,11,15):
            ax.axvline(g, color='#8e99a5', linestyle='--', linewidth=1, zorder=0)
            ax.scatter([g], [transform(human[g])], s=115, facecolor='white',
                       edgecolor='#242b36', linewidth=1.6, zorder=6)
            ax.text(g, 1.025, f'g{g:03d} 分叉', transform=ax.get_xaxis_transform(),
                    ha='center', va='bottom', fontsize=10, color='#424d59')
        ax.legend(handles=[Line2D([0],[0], color=COLORS[k], linewidth=2.6,
            marker=MARKERS[k], label=NAMES[k])
            for k in kinds], loc='upper right', frameon=True,
            facecolor='white', edgecolor='#e6e9ee', fontsize=9)
        # Move only the labels. Never offset curves to manufacture a tree shape.
        fig.canvas.draw()
        placed = []
        for spec, g, value in sorted(endpoints, key=lambda item: item[2]):
            frac = ax.transAxes.inverted().transform(ax.transData.transform((g, transform(value))))[1]
            frac = max(.075, frac, placed[-1][3]+.075 if placed else 0)
            placed.append([spec,g,value,frac])
        if placed and placed[-1][3] > .92:
            placed[-1][3] = .92
            for i in range(len(placed)-2,-1,-1):
                placed[i][3] = min(placed[i][3], placed[i+1][3]-.075)
        for spec,g,value,frac in placed:
            short_names = {'human': 'Human', 'astra': 'Astra', 'hint': 'Astra + insight', 'evolution': 'Evolution'}
            name = short_names[spec['kind']]
            if spec['kind'] != 'human':
                name += f' / g{spec["fork_generation"]:03d}'
            ending = f' · g{g:03d}早停' if spec.get('run_state')=='early_stop' and g==spec.get('last_generation') else ''
            ax.annotate(f'{name}{ending}\n{value:,.2f}', xy=(g,transform(value)), xycoords='data',
                xytext=(1.025,frac), textcoords=ax.transAxes,
                ha='left',va='center',fontsize=9,color=COLORS[spec['kind']], annotation_clip=False,
                arrowprops=dict(arrowstyle='-',color='#9aa3ad',lw=.7,linestyle=':',
                                connectionstyle='angle3,angleA=0,angleB=90'))
        for column, fork in enumerate((5,11,15)):
            detail = fig.add_subplot(grid[1,column])
            local_specs = [specs[0]] + [s for s in specs[1:] if s['fork_generation']==fork]
            local_values = []
            for spec in local_specs:
                x, y = curve(rows, spec['method'])
                pairs = [(g,v) for g,v in zip(x,y) if g>=fork]
                local_values.extend(v for _,v in pairs if math.isfinite(v))
                detail.plot([g for g,_ in pairs], [v for _,v in pairs], color=COLORS[spec['kind']],
                    linewidth=2, marker=MARKERS[spec['kind']],
                    markersize=3.5, markerfacecolor='white' if spec['kind']=='astra' else COLORS[spec['kind']])
            margin = max((max(local_values)-min(local_values))*.13, 1.)
            detail.set_ylim(min(local_values)-margin, max(local_values)+margin)
            detail.set_xlim(fork-.3,max_g+.3)
            detail.set_xticks(list(range(fork,max_g+1, 2 if max_g-fork>8 else 1)))
            detail.yaxis.set_major_formatter(FuncFormatter(lambda value,_:f'{value:,.0f}'))
            detail.set_title(f'g{fork:03d} 起点的{"四" if has_controls else "三"}条路线',loc='left',fontsize=11,pad=12)
            detail.set_xlabel('迭代代数')
            detail.grid(True,color='#e1e5ea',alpha=.7,linewidth=.6)
        fig.suptitle('从 Human 路线分叉：专家干预后的测试成本轨迹', x=.09,y=.975,
                     ha='left',fontsize=18,fontweight='bold')
        subtitle = ('Human 主干，三个共同起点分别接出 Astra、Astra + human insight 与 Evolution。'
                    if has_controls else 'Human 主干与六条 Astra 分支。圆圈标记各分支的共同起点。')
        fig.text(.09,.935,subtitle,
                 ha='left',fontsize=11,color='#4d5967')
        scale = (f'主图以 log10(cost − {reference:,.4f}) 展开；参照值为测试面板平均 DLP，刻度仍显示原始 cost。'
                 if log_gap else '主图和局部图均为真实 cost 线性坐标。')
        fig.text(.09,.075,'测试面板：basic_081–085 × seeds 111、222。每点 = 当代种群中最小的 10 次平均 cost；非累计最优。\n'
            +scale+' 局部图使用各自的线性纵轴。\n'
            '实线 / 长虚线 / 点线分别表示 g005 / g011 / g015 起点；早停分支止于实际完成代，不补画 g019。',
            fontsize=9,color='#4d5967',ha='left',va='center',linespacing=1.7)
        stem = 'cost_branch_tree' if log_gap else 'cost_branch_tree_linear'
        for extension in ('png','svg','pdf'):
            fig.savefig(output / f'{stem}.{extension}', dpi=220, facecolor='white')
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    with (args.output/'generation_best_cost.csv').open() as source:
        rows=list(csv.DictReader(source))
    specs=json.loads((args.output/'branches.json').read_text())
    reference=statistics.mean(json.loads((args.output/'dlp.json').read_text())['costs'])
    render(rows,specs,args.output,reference=reference)


if __name__=='__main__':
    main()
