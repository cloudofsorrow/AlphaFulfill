#!/usr/bin/env python3
"""Replot survivor regret, magnifying gaps near DLP and marking expert reviews."""
import argparse
import csv
import math
from pathlib import Path


DEFAULT_REVIEWS = (5, 11, 15, 18)


def render(rows, output_stem, *, min_generation=0, max_generation=None,
           y_scale='log-gap', log_reference=1.0, review_generations=DEFAULT_REVIEWS):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import FuncFormatter,MaxNLocator,NullFormatter
    rows=[r for r in rows if int(r['generation'])>=min_generation
          and (max_generation is None or int(r['generation'])<=max_generation)]
    if not rows:
        raise ValueError('No rows in the requested generation range')
    raw_values=[float(r['best_mean_regret']) for r in rows if r['status']=='ok']
    if not raw_values or not all(math.isfinite(v) and v>0 for v in raw_values):
        raise ValueError('No valid completed positive generation values to plot')
    if y_scale=='log-gap' and min(raw_values)<=log_reference:
        raise ValueError('log-gap requires regret > log-reference; use --y-scale log '
                         'or set a lower --log-reference. No clipping is performed.')
    fig,ax=plt.subplots(figsize=(10,5.8))
    values=[]
    for label,style,marker in zip(dict.fromkeys(r['method'] for r in rows),['-','--','-.'],['o','s','^']):
        group=sorted((r for r in rows if r['method']==label),key=lambda r:int(r['generation']))
        y=[float(r['best_mean_regret']) if r['status']=='ok' else math.nan for r in group]
        if y_scale=='log-gap':
            y=[v-log_reference for v in y]
        values.extend(v for v in y if math.isfinite(v) and v>0)
        ax.plot([int(r['generation']) for r in group],y,label=label,linestyle=style,
                marker=marker,markersize=5,linewidth=1.8)
    if not values:
        raise ValueError('No completed positive generation values to plot')
    ax.set_yscale('log')
    lo,hi=math.log(min(values)),math.log(max(values))
    padding=max((hi-lo)*.08,1e-6)
    ax.set_ylim(math.exp(lo-padding),math.exp(hi+padding))
    ax.set_yticks(np.geomspace(*ax.get_ylim(),7))
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v,_:f'{v+log_reference if y_scale=="log-gap" else v:.6f}'))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel('Generation')
    ax.set_ylabel('Best population mean cost / DLP\n'
                  + (f'log scale of regret − {log_reference:g}' if y_scale=='log-gap' else 'log scale'))
    ax.set_title('Held-out test regret: late-generation detail' if min_generation
                 else 'Held-out test regret of current survivors')
    g_min=min(int(r['generation']) for r in rows)
    g_max=max(int(r['generation']) for r in rows)
    if g_max-g_min<=30:
        ax.set_xticks(range(g_min,g_max+1))
    visible_reviews=[g for g in sorted(set(review_generations)) if g_min<=g<=g_max]
    for index,g in enumerate(visible_reviews):
        ax.axvline(g,color='#666666',linestyle='--',linewidth=1.2,alpha=.85,
                   label='Expert review (generation end)' if index==0 else '_nolegend_')
        ax.text(g+.04,.98,f'g{g:03d}',transform=ax.get_xaxis_transform(),
                rotation=90,ha='left',va='top',fontsize=8,color='#555555')
    ax.grid(True,alpha=.25)
    ax.legend()
    scale_note=(f'Position = log10(regret − {log_reference:g}); tick labels show original regret.'
                if y_scale=='log-gap' else 'Position = log10(regret); tick labels show original regret.')
    fig.text(.5,.025,scale_note+'\nDashed vertical lines mark reviews after the indicated generation; '
             'feedback affects the next generation.',ha='center',fontsize=8.5)
    fig.tight_layout(rect=(0,.075,1,1))
    output_stem=Path(output_stem)
    output_stem.parent.mkdir(parents=True,exist_ok=True)
    for suffix in ['.png','.svg']:
        fig.savefig(str(output_stem)+suffix,dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output-stem',type=Path,required=True)
    parser.add_argument('--min-generation',type=int,default=0)
    parser.add_argument('--max-generation',type=int)
    parser.add_argument('--y-scale',choices=['log-gap','log'],default='log-gap',
                        help='Default magnifies gaps near DLP; log retains the ordinary log(regret) axis')
    parser.add_argument('--log-reference',type=float,default=1.0)
    parser.add_argument('--review-generations',type=int,nargs='*',default=list(DEFAULT_REVIEWS))
    args=parser.parse_args()
    with args.input.open() as source:
        rows=list(csv.DictReader(source))
    render(rows,args.output_stem,min_generation=args.min_generation,max_generation=args.max_generation,
           y_scale=args.y_scale,log_reference=args.log_reference,review_generations=args.review_generations)


if __name__=='__main__':
    main()
