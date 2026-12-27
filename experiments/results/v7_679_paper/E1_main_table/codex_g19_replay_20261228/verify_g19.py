"""Verify a fresh replay from the AlphaFulfill root and save the three means."""
from pathlib import Path
from statistics import fmean
import csv, hashlib, json, math, subprocess

work=Path(__file__).resolve().parent
archive=work.parent
root=archive.parents[3]
study=root/'experiments/02-design/LLM_expert_loop/reverse_astra_deepseek-001/analysis/cross-model-study/population-test-regret-expanded'
agent=root/'experiments/01-capability/E-autonomous-agent-baseline/codex-context-minimal-patience3-001'
def read(p):
    return json.loads(p.read_text())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))
audit=read(agent/'exploration/stopping_audit.json')
eid=audit['selected_evaluation_id']
policy=agent/'exploration/evaluations'/eid/'policy.py'
assert sha(policy)==sha(agent/'final/policy.py')==audit['policy_sha256']
train=[read(p) for p in agent.glob('exploration/evaluations/*/result.json')]
assert len(train)==54 and all(t['status']=='completed' and t['seed']==111 and len(t['inputs'])==20 for t in train)
assert min(train,key=lambda t:(t['mean_cost'],t['elapsed_seconds']))['evaluation_id']==eid
assert audit['stopping_generations']==[20,21,22]
seeds=read(archive/'replay/recorded_protocol.json')['seeds']
protocol=read(archive/'replay/scale120_600_protocol.json')
assert seeds==protocol['arrival_seeds'] and len(set(seeds))==10
assert sha(root/'static/src/base_algorithm/jasin_sinha/simulator.py')==protocol['simulator_sha256']
summary=[]; panels={}
all_rows=rows(work/'seed_results.csv')
assert len(all_rows)==150
for tier in ('basic','high','max'):
    panels[tier]=[f'{tier}_{i:03d}' for i in range(81,86)]
    expected={(n,str(s)) for n in panels[tier] for s in seeds}
    prior={(x['instance'],x['seed']):x for x in rows(study/tier/'seed_results.csv') if x['series']=='codex' and x['candidate_id']==eid}
    assert set(prior)==expected
    rr=[x for x in all_rows if x['panel']==tier]
    for r in rr:
        pair=r['instance'],r['arrival_seed']
        expected.remove(pair)
        assert r['status']=='ok' and r['algorithm_id']=='codex_minimal'
        for new,old in [('total_cost','cost'),('dlp_cost','dlp'),('arrivals','arrivals'),('units','units')]:
            assert float(r[new])==float(prior[pair][old]), (pair,new,r[new],prior[pair][old])
        if tier!='basic':
            assert float(r['dlp_cost'])==protocol['bounds'][tier][pair[0]]
        assert float(r['regret_vs_dlp'])==float(r['total_cost'])/float(r['dlp_cost'])
        assert math.isclose(float(r['online_ms_per_order']),1000*float(r['online_dispatch_s'])/int(r['arrivals']),rel_tol=1e-12)
    assert not expected
    stats=[fmean(float(r[k]) for r in rr) for k in ['total_cost','regret_vs_dlp','online_ms_per_order']]
    summary.append(['codex_minimal',tier,len(rr),*stats,work.name])
    print(tier,len(rr),stats)
with (work/'summary.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('algorithm_id,panel,n_ok,mean_cost,mean_regret_vs_dlp,mean_dispatch_ms_per_order,source'.split(','))
    w.writerows(summary)
meta=dict(source_repository_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
    policy=str(policy.relative_to(root)),policy_sha256=sha(policy),selection='minimum mean Basic training cost, tie broken by elapsed time',
    stopping_generations=audit['stopping_generations'],panels=panels,arrival_seeds=seeds,policy_rng_id='codex_minimal',
    n_trajectories=len(all_rows),seed_result_file_sha256=sha(work/'seed_results.csv'),
    source_protocol_files={str(p.relative_to(root)):sha(p) for p in [archive/'replay'/name for name in ['recorded_protocol.json','dlp_bounds.json','scale120_600_protocol.json','run_scale_refresh.py','run_benchmark.py']]},
    timing='Mean across 50 trials of wall milliseconds spent in dispatch divided by arrivals, including online optimization. Up to 70 processes, one solver thread each.',
    evaluation_command='python replay_g19.py /path/to/AlphaFulfill /path/to/fresh-output',
    validation='All 150 costs, DLP values, arrivals and units matched the archived batch-19 population replay.')
(work/'protocol.json').write_text(json.dumps(meta,indent=2)+'\n')
