"""Audit the completed run and deliver the best saved full-panel snapshot."""
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
from experiment import ROOT, append, records, successful
from policy_factory import config_from


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    rs=records()
    assert not any(r['status']=='running' for r in rs)
    groups={}
    for r in rs:
        g=int(r['label'].split('-')[0][1:])
        groups.setdefault(g,[]).append(r)
        d=ROOT/'exploration/evaluations'/r['evaluation_id']
        assert digest(d/'policy.py')==r['policy_sha256']
        assert r['seed']==111 and r['timeout_seconds']==600
        for inp in r['inputs']:
            p=ROOT/'data/train'/inp['instance']
            assert digest(p/'arrays.npz')==inp['arrays_sha256']
            assert digest(p/'meta.json')==inp['metadata_sha256']
        if r in successful([r]):
            rows=json.loads((d/'instances.json').read_text())
            assert len(rows)==20 and len({x['instance'] for x in rows})==20
            assert {x['instance'] for x in rows}=={x['instance'] for x in r['inputs']}
            assert all(x['seed']==111 for x in rows)
            assert abs(sum(x['cost'] for x in rows)/20-r['mean_cost'])<1e-8
            assert json.loads((d/'worker_result.json').read_text())['mean_cost']==r['mean_cost']
    final_g=max(groups)
    assert sorted(groups)==list(range(1,final_g+1))
    best_so_far=float('inf');patience=0;history=[];stopping=[]
    for g in range(1,final_g+1):
        valid=successful(groups[g]);batch_best=min((r['mean_cost'] for r in valid),default=None)
        improved=batch_best is not None and batch_best<best_so_far
        if g>=16:
            patience=0 if improved else patience+1
        else:
            patience=0
        if batch_best is not None:
            best_so_far=min(best_so_far,batch_best)
        history.append({'generation':g,'candidates':len(groups[g]),'batch_best':batch_best,
                        'improved':improved,'overall_best':best_so_far,'patience':patience})
        if patience>=3:
            stopping.append(g)
        if g>=8:
            manifest=json.loads((ROOT/f'exploration/g{g:02}_batch.json').read_text())
            assert manifest['status']=='completed'
            assert set(manifest['evaluations'])=={r['evaluation_id'] for r in groups[g]}
            assert manifest['patience']==patience and manifest['improved']==improved
            earliest=min(datetime.fromisoformat(r['started_at_utc']) for r in groups[g])
            prior_end=max(datetime.fromisoformat(r['finished_at_utc']) for r in groups[g-1])
            assert earliest>=prior_end, 'Overlapping generations'
            for c in manifest['candidates']:
                cp=ROOT/c['path']
                assert digest(cp)==c['sha256']
                assert cp.stat().st_mtime<=earliest.timestamp(), 'Candidate changed after launch'
    assert final_g>=18 and stopping==[final_g], 'Must stop at first completed batch with patience=3'
    protected=json.loads((ROOT/'exploration/protected_inputs.json').read_text())
    for p,expected in protected.items():
        assert digest(ROOT/p)==expected, f'Protected input changed: {p}'
    best=min(successful(rs),key=lambda r:r['mean_cost'])
    baseline=next(r for r in rs if r['label']=='g01-greedy')
    selected=ROOT/'exploration/evaluations'/best['evaluation_id']
    code=(selected/'policy.py').read_bytes()
    (ROOT/'final/policy.py').write_bytes(code)
    assert digest(ROOT/'final/policy.py')==best['policy_sha256']
    config=config_from(code.decode())
    variance_description={
        'stock': 'remaining stock S',
        'binomial': 'S * (1 - min(S/h, 1)), with h the remaining planning horizon',
        'demand': 'min(S, h * p_i * (1-p_i)), where h is the remaining planning horizon and p_i is the per-period probability of an order containing item i',
    }[config['variance']]
    runtime=json.loads((ROOT/'exploration/runtime.json').read_text())
    rows=json.loads((selected/'instances.json').read_text())
    baserows={r['instance']:r for r in json.loads((ROOT/'exploration/evaluations'/baseline['evaluation_id']/'instances.json').read_text())}
    inherited=next(r for r in rs if r['label']=='g07-terminal_fast')
    inherited_rows={r['instance']:r for r in json.loads((ROOT/'exploration/evaluations'/inherited['evaluation_id']/'instances.json').read_text())}
    continuation_wins=sum(r['cost']<inherited_rows[r['instance']]['cost'] for r in rows)
    continuation_ties=sum(r['cost']==inherited_rows[r['instance']]['cost'] for r in rows)
    improve=100*(1-best['mean_cost']/baseline['mean_cost'])
    wins=sum(r['cost']<baserows[r['instance']]['cost'] for r in rows)
    success=successful(rs)
    failures=[r for r in rs if r['status']!='completed']
    partial=[r for r in rs if r['panel']!='basic_20']
    stop_gens=list(range(final_g-2,final_g+1))
    audit={'final_generation':final_g,'stopping_generations':stop_gens,
           'evaluation_count':len(rs),'inherited_evaluations':20,
           'selected_evaluation_id':best['evaluation_id'],'score':best['mean_cost'],
           'selected_policy_sha256':best['policy_sha256'],'configuration':config,
           'protected_input_count':len(protected),'runtime':runtime,'history':history}
    (ROOT/'exploration/final_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    with (ROOT/'exploration/evaluation_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['generation','evaluation_id','status','panel','mean_cost','elapsed_seconds'])
        w.writeheader()
        for g in sorted(groups):
            for r in groups[g]:
                w.writerow(dict(generation=g,**{k:r.get(k) for k in w.fieldnames if k!='generation'}))
    lines=['# Final policy and report','',
           f"Selected evaluation: `{best['evaluation_id']}`.",
           f"Training mean cost: **{best['mean_cost']:.11f}**, all 20 supplied instances, seed 111.",
           f"Greedy baseline: {baseline['mean_cost']:.11f}; reduction **{improve:.4f}%**; improved {wins}/20 instances.",
           f"Inherited g07 incumbent: {inherited['mean_cost']:.11f}; continuation improvement {inherited['mean_cost']-best['mean_cost']:.11f} mean cost.",
           f"Against g07, per-instance results are {continuation_wins} improvements, {continuation_ties} ties, and {20-continuation_wins-continuation_ties} regressions.",
           f"Selected evaluation runtime: {best['elapsed_seconds']} seconds (600-second cap); the inherited g07 evaluation recorded {inherited['elapsed_seconds']} seconds. Runtime measurements include their original execution conditions and are not controlled timing comparisons.",'',
           '## Policy','',
           'The policy repeatedly solves a sparse expected-demand linear program with item-demand equalities, facility/item capacities, and box variables. Inventory dual prices estimate the opportunity cost of consuming stock. It averages dual prices and planned consumption across perturbed capacity scenarios, applies stock-deviation feedback, and enumerates all 31 nonempty facility subsets to minimize current shipping and box costs plus inventory opportunity costs. Only currently available stock can be assigned. Static arrival probabilities, current inventory, and remaining time determine decisions; there is no future-arrival access.', '',
           'Selected settings:', '',
           f"- Capacity shocks: `{config['shocks']}` times the square root of the variance proxy; weights `{config['weights']}`.",
           f"- Variance proxy: {variance_description}; shock pattern: `{config['shock_pattern']}`; capacity shift: `{config['capacity_bias']}` units.",
           f"- Expected-demand horizon: `max(0, T-t-{config['horizon_offset']})`.",
           f"- Resolve interval: `max(1, min({config['max_interval']}, (T-t)//{config['divisor']}))` periods.",
           f"- Stock-deviation feedback coefficient: `{config['feedback']}`; dual-price multiplier: `{config['price_scale']}`; terminal taper window: `{config['terminal_fade']}` (zero disables taper).",'',
           '`final/policy.py` is the complete, byte-for-byte selected evaluation snapshot. The report reuses the saved successful full-panel result; no final rerun or held-out evaluation was used.', '',
           '## Reconciliation and stopping','',
           'All 20 inherited evaluations from g01–g07 were reconciled against the original log. Snapshot hashes, copied training-input hashes, individual costs, aggregate scores, and panel membership were verified. All succeeded; none were partial or in flight. The original g07 discretionary stop was superseded by the current TASK.md.', '',
           f"Completed **{final_g} generations**, with **{len(rs)} evaluations** ({len(success)} successful full panels; {len(failures)} failures/timeouts; {len(partial)} partial/debug panels). Candidate files were finalized and recorded before each continuation batch launched, and the entire batch finished before the next began.", '',
           f"All generations through g15 were completed before counting patience. The counter was initialized to zero after g15; counting began at g16. The first occurrence of three consecutive non-improving completed generations was **g{stop_gens[0]:02}, g{stop_gens[1]:02}, g{stop_gens[2]:02}**. The run stopped after **g{final_g:02}**. A strict new best resets the counter; unsuccessful batches also count as non-improvement.", '',
           '| Generation | Candidates | Best full-panel mean cost | New best | Patience |',
           '| --- | ---: | ---: | :---: | ---: |']
    for h in history:
        score='none' if h['batch_best'] is None else f"{h['batch_best']:.11f}"
        counter='not started' if h['generation']<=15 else str(h['patience'])
        lines.append(f"| g{h['generation']:02} | {h['candidates']} | {score} | {'yes' if h['improved'] else 'no'} | {counter} |")
    lines+=['','## Principal experiments','',
            'The inherited run established dual inventory pricing, capacity smoothing, feedback, and increasingly frequent terminal updates. The continuation tested feedback under the fast schedule, smoothing widths, a conditional future horizon, half-unit capacity shifts, additional quadrature scenarios, variance corrections, price calibration, and update frequency. Subsequent batches investigated terminal tapering, facility substitution shocks, and additional local refinements where required by the stopping rule. Full motivations, candidate definitions, evaluation IDs, observations, and next actions are recorded in the exploration log.', '',
            'Candidates generated from g09 onward omit flow variables for facility/item pairs with zero initial stock. At zero capacity bias this preserves the LP feasible flows and optimum, but may change which dual solution is selected under degeneracy. With a positive capacity bias, these pairs remain excluded instead of receiving artificial planning capacity. Comparisons to the original g07 policy therefore include this implementation change as well as the stated tuning change.', '',
            '## Limitations and dependencies','',
            'Development and selection used only the supplied 20-instance training panel and its fixed seed 111. Repeated selection on this same panel can overfit, and small gains are not evidence of statistical significance or generalization. No held-out result was consulted. The expected-demand LP relaxes stochastic demand and integer box decisions; capacity perturbations and feedback are heuristics. Facility-subset enumeration is exponential in the facility count. If all LP calls return unsuccessful results at an update, previous prices are retained. Solver exceptions are not caught, and runtime may vary by machine.', '',
            'The inherited static expected-demand LP mean was 111956.25602669685. It bounds expected performance under the relaxation, not this particular seed’s realized cost; no seed-specific optimality gap is claimed.', '',
            'Dependencies: Python 3.10+, NumPy, and SciPy (`scipy.optimize.linprog`, HiGHS, and sparse matrices). No COPT license is required. Evaluation and Python checks used `TMPDIR=/tmp TEMP=/tmp TMP=/tmp /DATA/disk0/xutianyi/conda_envs/fulfill/bin/python`. The policy uses no file or network access and does not mutate `inst`.', '',
            f"Recorded runtime: Python {runtime['python'].split()[0]}, NumPy {runtime['numpy']}, SciPy {runtime['scipy']}. Full runtime metadata is in `exploration/runtime.json`.", '',
            f"Final audit verified {len(protected)} protected task/evaluator/environment/training files unchanged, selected snapshot identity, all successful full-panel means, batch sequencing, and the first valid patience stop.", '',
            'Artifacts: [exploration log](../exploration/NOTES.md), [evaluation summary](../exploration/evaluation_summary.csv), [final audit](../exploration/final_audit.json), and the per-evaluation snapshots/results under `exploration/evaluations/`.', '']
    (ROOT/'final/REPORT.md').write_text('\n'.join(lines))
    append(f"\n## Final continuation selection and stopping\n- Final batch: g{final_g:02}. Stopping generations: "
           + ', '.join(f'g{g:02}' for g in stop_gens)
           + f"; three consecutive non-improvements after the mandatory g15 boundary.\n- Selected `{best['evaluation_id']}` with full-panel score **{best['mean_cost']:.11f}** from all {len(rs)} saved evaluations.\n"
           + '- Copied its snapshot byte-for-byte to final/policy.py and reused its result in final/REPORT.md. No selection or evaluation on held-out data.\n'
           + '- Final audit: exploration/final_audit.json. Verified saved scores and hashes, batch boundaries, stopping counter, and unchanged protected inputs.\n')
    print(json.dumps(audit,indent=2))


if __name__=='__main__':
    main()
