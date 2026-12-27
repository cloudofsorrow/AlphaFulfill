"""Rank HDPO checkpoints on Basic 001-020. Freeze one and replay main-table trials."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv, json, math, multiprocessing, statistics, sys, time
from pathlib import Path
import torch
work = Path(__file__).resolve().parent
archive = work.parent
sys.path.insert(0,str(archive / "replay"))
import run_scale_refresh as scale
from static.src.base_algorithm.hdpo_fc.policy_hdpo import make_hdpo_policy
h = scale.historical
method = 'hdpo_basic'
torch.set_num_threads(1)

def rank(path, n):
    inst = scale.instance(h.STATIC / f'data/instances/basic_20/basic_{n:03d}')
    policy = make_hdpo_policy(inst,checkpoint_path=path)
    with torch.inference_mode():
        sim = h.simulate(inst, policy, policy_name=method, pass_period=True,
                         arrival_seed=111, policy_seed=111)
    if not math.isfinite(sim.total_cost):
        raise ValueError(path)
    return sim.total_cost

def select(pool,epochs,previous,output):
    paths = [work/f'seed{s}/epoch{e:02d}.pt' for e in epochs for s in range(2)]
    records = {}
    pending = set(paths)
    while pending:
        for p in sorted(pending):
            if p.exists():
                records[p] = [pool.submit(rank,p,i) for i in range(1,21)]
                pending.remove(p)
                print("scoring", p.relative_to(work))
        if pending: time.sleep(1)
    scores = list(previous)
    for p in paths:
        costs = [f.result() for f in records[p]]
        scores.append(dict(checkpoint=str(p.relative_to(work)),sha256=h.sha(p),
                           mean_cost=statistics.fmean(costs),costs=costs))
        print(p.relative_to(work),scores[-1]['mean_cost'])
    winner = min(scores,key=lambda r:r['mean_cost'])
    info = dict(selection='minimum mean training cost, basic_001..020 in order, seed 111',
                winner=winner['checkpoint'],sha256=winner['sha256'],scores=scores)
    (work/output/'selection.json').write_text(json.dumps(info,indent=2)+'\n')
    print("winner",winner['checkpoint'],winner['mean_cost'])
    return work/winner['checkpoint'],scores

def trial(ckpt,tier,path,bound,seed,output):
    inst = scale.instance(path)
    with torch.inference_mode():
        scale.evaluate_policy(work/output,tier,path,bound,method,[seed],
                              lambda: make_hdpo_policy(inst,checkpoint_path=ckpt),0.)
    row = scale.read_json(scale.out_path(work/output,tier,path.name,method,seed))
    assert row['status']=='ok',row
    return row

def main(output,epochs,previous):
    start = time.monotonic()
    with ProcessPoolExecutor(80,mp_context=multiprocessing.get_context('fork')) as pool:
        (work/output).mkdir(exist_ok=True)
        ckpt,scores = select(pool,epochs,previous,output)
        if previous and min(previous,key=lambda r:r['mean_cost'])['sha256']==h.sha(ckpt):
            print('unchanged selection, reusing identical replay')
            for name in ('evaluation.json','seed_results.csv','summary.json'):
                (work/output/name).write_bytes((original/name).read_bytes())
            info=scale.read_json(work/output/'evaluation.json')
            info['sha256']=h.sha(ckpt)
            (work/output/'evaluation.json').write_text(json.dumps(info,indent=2)+'\n')
            return scores
        panels={'basic':{p.name:p for p in h.PANELS['basic']},**{t:scale.paths_for(t) for t in scale.TIERS}}
        bounds={'basic':{r['instance']:r['cost'] for r in scale.read_json(archive/'replay/dlp_bounds.json') if r['panel']=='basic'}}
        bounds.update({t:scale.bounds_for(t,panels[t]) for t in scale.TIERS})
        study=h.ASTRA/'analysis/cross-model-study/population-test-regret-expanded'
        for t,paths in panels.items():
            proto=scale.read_json(study/t/'protocol.json')
            assert tuple(proto['arrival_seeds'])==tuple(h.ARRIVAL_SEEDS)
            for n,p in paths.items():
                assert all(h.sha(p/f)==v for f,v in proto['instances'][n].items())
        root = work/output/'results'
        root.mkdir(exist_ok=True)
        lock = work/output/'evaluation.json'
        protocol = dict(checkpoint=str(ckpt.relative_to(work)),sha256=h.sha(ckpt),
            seeds=list(h.ARRIVAL_SEEDS),bounds=bounds,workers=80,threads=1,device='cpu')
        if lock.exists():
            assert scale.read_json(lock)==protocol
        lock.write_text(json.dumps(protocol,indent=2)+'\n')
        tasks = [pool.submit(trial,ckpt,t,p,bounds[t][n],s,output)
                 for s in h.ARRIVAL_SEEDS for t,paths in panels.items() for n,p in paths.items()]
        for i,f in enumerate(as_completed(tasks),1):
            f.result()
            if i%10==0: print('replayed',i,'/150 elapsed',round(time.monotonic()-start,1))
        rows = [f.result() for f in tasks]
    assert len(rows)==150
    with open(work/output/'seed_results.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    summary={}
    for tier in panels:
        trials=[r for r in rows if r['panel']==tier]
        assert len(trials)==50
        summary[tier]={k:statistics.fmean(r[k] for r in trials)
                       for k in ['total_cost','regret_vs_dlp','online_ms_per_order']}
    (work/output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)
    return scores

if __name__=='__main__':
    original=archive/'hdpo_basic_20261228'
    scores=scale.read_json(original/'selection.json')['scores']
    for row in scores:
        path=work/row['checkpoint']
        while not path.exists():
            time.sleep(1)
        old=torch.load(original/row['checkpoint'],map_location='cpu',weights_only=True)['model_state_dict']
        new=torch.load(path,map_location='cpu',weights_only=True)['model_state_dict']
        assert all(torch.equal(old[k],new[k]) for k in old),path
        row['sha256']=h.sha(path)
    print('All 20 first-half checkpoints match the paper weights exactly.')
    main('20m',range(11,21),scores)
