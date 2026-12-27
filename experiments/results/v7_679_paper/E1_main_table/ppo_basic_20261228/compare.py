"""Compare checkpoints selected at each fixed budget on identical replay trials."""
from pathlib import Path
import csv
import hashlib
import json
import statistics
import sys

ppo = Path(__file__).resolve().parent
hdpo = ppo.parent / 'hdpo_basic_20261228'
extended = ppo.parent / 'hdpo_duration_20261228'

def read(path):
    return json.loads(path.read_text())

def load(run,folder,count):
    sel = read(folder/'selection.json')
    assert len(sel['scores']) == count
    winner = min(sel['scores'],key=lambda r: statistics.fmean(r['costs']))
    for row in sel['scores']:
        assert len(row['costs']) == 20
        assert row['mean_cost']==statistics.fmean(row['costs'])
        assert row['sha256']==hashlib.sha256((run/row['checkpoint']).read_bytes()).hexdigest()
    assert winner['sha256']==sel['sha256']==read(folder/'evaluation.json')['sha256']
    print(run.name,folder.name,winner['checkpoint'],winner['mean_cost'])
    with (folder/'seed_results.csv').open() as f:
        records=list(csv.DictReader(f))
    trials={(r['panel'],r['instance'],int(r['arrival_seed'])):r for r in records}
    assert len(trials)==len(records)==150
    for s in range(2):
        assert read(run/f'seed{s}/config.json')['instances']==read(hdpo/'seed0/config.json')['instances']
    for r in trials.values():
        assert r['status']=='ok'
        assert float(r['total_cost'])/float(r['dlp_cost'])==float(r['regret_vs_dlp'])
        assert abs(float(r['online_dispatch_s'])*1000/int(r['arrivals'])-float(r['online_ms_per_order']))<1e-10
    return trials

def compare(budget):
    h = hdpo if budget=='10m' else extended
    n = 20 if budget=='10m' else 40
    hr=load(h,h if h==hdpo else h/'20m',n)
    pr=load(ppo,ppo/budget,n)
    assert pr.keys()==hr.keys()
    for k in pr:
        for field in ('arrivals','units','dlp_cost'):
            assert float(pr[k][field])==float(hr[k][field])
    out=[]
    for tier in ('basic','high','max'):
        keys=[k for k in pr if k[0]==tier]
        assert len(keys)==50
        row={'tier':tier}
        for m,rs in [('hdpo',hr),('ppo',pr)]:
            for metric in ['regret_vs_dlp','online_ms_per_order']:
                row[m+'_'+metric]=statistics.fmean(float(rs[k][metric]) for k in keys)
        d=[float(pr[k]['regret_vs_dlp'])-float(hr[k]['regret_vs_dlp']) for k in keys]
        row['ppo_minus_hdpo']=statistics.fmean(d)
        row['ppo_wins']=sum(x<0 for x in d)
        row['ties']=sum(x==0 for x in d)
        row['ppo_wins_by_instance']=sum(statistics.fmean(x for k,x in zip(keys,d) if k[1]==instance)<0
                                         for instance in set(k[1] for k in keys))
        print(row)
        out.append(row)
    with (ppo/budget/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=out[0],lineterminator='\n')
        w.writeheader()
        w.writerows(out)

if __name__=='__main__':
    compare(sys.argv[1])
