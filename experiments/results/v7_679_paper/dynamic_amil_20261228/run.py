"""Replay the archived dynamic panel for all four Amil settings."""
import sys, csv, json, time, itertools, multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean
from src.scenarios.benchmark import iter_benchmark_instances, trajectory_fingerprint
from src.evolve_2sevolve.adaptation_runner import AdaptationConfig,run_adaptation
from src.evolve_2sevolve.algorithm_adapters import resolve_algorithm
import fast

work=Path(__file__).resolve().parent
out=work/'shards'
plan=json.loads((work/'plan.json').read_text())
refs={(r['scenario'],int(r['order_seed'])):r for r in csv.DictReader(open(work/'reference.csv'))}
params={k:plan[k] for k in ('segment_len','estimate_window','estimator','prior_strength','solver_threads','arrival_stream','presolve_timeout')}
assert len(refs)==1000

def replay(job):
    base,tier,change,algo,mode=job
    dest=out/f'{base}-{tier}-{change}-{algo}-{mode}.json'
    if dest.exists():return json.loads(dest.read_text())
    name,dyn=next(iter_benchmark_instances(work/'static_bases',base_names=[base],tiers=[tier],change_seeds=[change]))
    fingerprint=trajectory_fingerprint(dyn)
    cfg=AdaptationConfig(mode=mode,**params)
    rows=[]
    for seed in plan['order_seeds']:
        ref=refs[name,seed]
        assert fingerprint==ref['trajectory_sha256']
        v=run_adaptation(dyn,resolve_algorithm('base:'+algo),cfg,seed=seed)
        assert v.error is None and (v.n_arrivals,v.n_units)==(int(ref['orders']),int(ref['units']))
        errors=[u for u in v.updates if not u['ok']]
        if errors:raise RuntimeError(errors)
        assert len(v.updates)==(1 if mode=='frozen' else 20)
        cost=float(ref['reference_cost'])
        times=[u['offline_sec'] for u in v.updates]
        rows.append(dict(base=base,tier=tier,scenario=name,change_seed=change,order_seed=seed,
            algorithm=algo,mode=mode,total_cost=v.total_cost,reference_cost=cost,
            normalized_cost=v.total_cost/cost,virtual_unit_rate=v.n_fictitious_units/v.n_units,
            orders=v.n_arrivals,units=v.n_units,virtual_units=v.n_fictitious_units,
            split_orders=v.n_split_orders,boxes=v.n_boxes,offline_sec=sum(times),
            max_offline_sec=max(times),updates=len(times),failed_updates=len(errors),trajectory_sha256=fingerprint))
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(rows))
    tmp.replace(dest)
    return rows

def save(filename,rows):
    with open(work/filename,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def main(workers):
    out.mkdir(exist_ok=True)
    jobs=list(itertools.product(*(plan[k] for k in ['bases','tiers','change_seeds','algorithms','modes'])))
    jobs.sort(key=lambda j:(j[0]!='basic_084',j[4]=='frozen',j[3]=='amil_nu_0'))
    start=time.monotonic()
    records=[]
    errors=0
    with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('fork'),initializer=fast.install) as pool:
        tasks={pool.submit(replay,j):j for j in jobs}
        for n,f in enumerate(as_completed(tasks),1):
            try:records.extend(f.result())
            except Exception as e:
                print(tasks[f],repr(e),flush=True)
                errors+=1
                if errors>10:raise
            if n%20==0: print('elapsed',round(time.monotonic()-start),'completed',len(records),'errors',errors,flush=True)
    assert len(records)==8000 and not errors
    records.sort(key=lambda r:(r['scenario'],r['algorithm'],r['mode'],r['order_seed']))
    save('scenario_results.csv',records)
    summary=[]
    overall={}
    for a in plan['algorithms']:
        for m,t in itertools.product(plan['modes'],plan['tiers']):
            rows=[r for r in records if (r['algorithm'],r['mode'],r['tier'])==(a,m,t)]
            assert len(rows)==250
            summary.append(dict(algorithm=a,mode=m,tier=t,n=len(rows),
                cost_index=100*mean(r['normalized_cost'] for r in rows),
                virtual_pct=100*mean(r['virtual_unit_rate'] for r in rows)))
        overall[a]=mean(r['cost_index'] for r in summary if r['algorithm']==a)
    winner=min(overall,key=overall.get)
    for r in summary:r.update(overall=overall[r['algorithm']],selected=r['algorithm']==winner)
    save('summary.csv',summary)
    print(overall,winner)

if __name__=='__main__':main(int(sys.argv[1]))
