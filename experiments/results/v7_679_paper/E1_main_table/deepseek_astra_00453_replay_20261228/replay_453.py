from concurrent.futures import ProcessPoolExecutor,as_completed
import csv,json,sys,statistics,math
from pathlib import Path
work=Path(__file__).resolve().parent
archive=work.parent
repo=archive.parents[3]
sys.path.insert(0,str(archive/'replay'))
import run_scale_refresh as scale
h=scale.historical
loop=repo/'experiments/02-design/LLM_expert_loop'
source=loop/'runs/human-astra-high-001-g005/individuals/00453'
study=loop/'reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-expanded'
method='v7_00679'  # original policy RNG namespace for the entire DeepSeek population replay
files=[source/f'{part}.py' for part in ['presolve','dispatch']]
h.LOCKED_CODES[method]=tuple(f.read_text() for f in files)
def run(tier,path,bound):
    if all(scale.out_path(work,tier,path.name,method,seed).exists() for seed in h.ARRIVAL_SEEDS):
        return
    if tier=='max':
        from static.src.evolve_v7.evaluator import PresolveCache,code_digest,instance_fingerprint
        h.set_worker_solver()
        inst=scale.instance(path)
        code,dispatch=h.LOCKED_CODES[method]
        cache=PresolveCache(study/tier/'presolve_cache')
        if cache._path_for((code_digest(code),instance_fingerprint(inst))).exists():
            pre=cache.get_or_compute(code,inst)
            assert pre.ok
            build=lambda: h.make_dispatcher(dispatch,inst,pre.artifact)
            scale.evaluate_policy(work,tier,path,bound,method,h.ARRIVAL_SEEDS,build,pre.elapsed_sec)
            return
    scale.run_task(work,tier,path,bound,method,h.ARRIVAL_SEEDS)
def main():
    assert json.loads((source/'result.json').read_text())['id']==453
    (work/'results').mkdir(exist_ok=True)
    panels={'basic':{p.name:p for p in h.PANELS['basic']},**{t:scale.paths_for(t) for t in scale.TIERS}}
    bounds={'basic':{r['instance']:r['cost'] for r in json.load(open(archive/'replay/dlp_bounds.json')) if r['panel']=='basic'}}
    bounds.update({t:scale.bounds_for(t,panels[t]) for t in scale.TIERS})
    for t,paths in panels.items():
        proto=json.load(open(study/t/'protocol.json'))
        assert tuple(proto['arrival_seeds'])==tuple(h.ARRIVAL_SEEDS)
        assert proto['policy_seed_names']['deepseek_astra']==method
        for n,p in paths.items():
            assert all(h.sha(p/f)==v for f,v in proto['instances'][n].items())
    with ProcessPoolExecutor(max_workers=15) as pool:
        fut=[pool.submit(run,t,p,bounds[t][n]) for t,paths in panels.items() for n,p in paths.items()]
        for i,f in enumerate(as_completed(fut),1):
            f.result()
            print(i,'/15',flush=True)
    rows=[]
    for t,paths in panels.items():
        prior={(r['instance'],int(r['seed'])):r for r in csv.DictReader(open(study/t/'seed_results.csv')) if r['series']=='deepseek_astra' and r['code_key']=='9836affc8bd78dc8057c6758e433b8407979059aae7a3bd6f13b3d636d89efb7'}
        assert len(prior)==50,len(prior)
        for n,p in paths.items():
            for seed in h.ARRIVAL_SEEDS:
                row=json.load(open(scale.out_path(work,t,n,method,seed)))
                assert row['status']=='ok',row
                x=prior[(n,seed)]
                assert float(x['cost'])==row['total_cost'] and float(x['dlp'])==row['dlp_cost'] and int(x['arrivals'])==row['arrivals']
                assert math.isclose(row['online_ms_per_order'],1000*row['online_dispatch_s']/row['arrivals'])
                row['algorithm_id']='deepseek_astra_00453'
                if t=='max':
                    row['source']='dispatch_replay_archived_presolve'
                    for field in ['offline_presolve_s','offline_total_s','elapsed_wall_s']:
                        row[field]=''
                rows.append(row)
        print(t,*[statistics.fmean(r[k] for r in rows if r['panel']==t) for k in ['total_cost','regret_vs_dlp','online_ms_per_order']])
    with open(work/'seed_results.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    (work/'protocol.json').write_text(json.dumps(dict(files={str(p.relative_to(repo)):h.sha(p) for p in files},seeds=h.ARRIVAL_SEEDS,policy_rng=method,selection='DeepSeek + Astra-high g005 branch, best training cost at termination (g018)',matched_trials=len(rows)),indent=2)+'\n')
if __name__=='__main__':
    main()
