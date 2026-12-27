"""Independent checks against the paired operating results in the paper."""
from pathlib import Path
import csv, json, math, hashlib, statistics
root = Path(__file__).resolve().parent
repo = root.parents[4]
def read(path):
    return json.loads(path.read_text())
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def index(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    out = {(r['panel'],r['instance'],r['arrival_seed']): r for r in rows}
    assert len(out)==len(rows)==150
    return out
evolve = read(root/'discovery.json')
for s in range(2):
    cfg = read(root/f'seed{s}/config.json')
    assert len(cfg['instances'])==20
    for r in evolve['panels']['train']['instances']:
        assert cfg['instances'][r['name']]=={'meta.json':r['meta_sha256'],'arrays.npz':r['arrays_sha256']}
        for file,sha in cfg['instances'][r['name']].items():
            assert digest(repo/'static/data/instances/basic_20'/r['name']/file)==sha
    assert evolve['eval_seeds']==[111]
selection = read(root/'selection.json')
assert len(selection['scores'])==20
winner = min(selection['scores'],key=lambda r:statistics.fmean(r['costs']))
assert winner['sha256']==digest(root/winner['checkpoint'])==read(root/'evaluation.json')['sha256']
assert all(len(x['costs'])==20 for x in selection['scores'])
print('selected',winner['checkpoint'],winner['mean_cost'])
rows=index(root/'seed_results.csv')
reference={}
for file,tiers in [('main_table_appended_seed_results.csv',('basic',)),
                   ('scale120_600_operating_seed_results.csv',('high','max'))]:
    with (root.parent/'raw'/file).open() as f:
        for r in csv.DictReader(f):
            if r['algorithm_id']=='astra_00513' and r['panel'] in tiers:
                reference[r['panel'],r['instance'],r['arrival_seed']]=r
assert rows.keys()==reference.keys()
for key,r in rows.items():
    assert r['status']=='ok'
    for field in ['dlp_cost','arrivals','units']:
        assert float(r[field])==float(reference[key][field]), (key,field)
    assert math.isclose(float(r['regret_vs_dlp']),float(r['total_cost'])/float(r['dlp_cost']),rel_tol=1e-12)
    assert math.isclose(float(r['online_ms_per_order']),1000*float(r['online_dispatch_s'])/int(r['arrivals']),rel_tol=1e-12)
for tier,vals in read(root/'summary.json').items():
    sub=[r for k,r in rows.items() if k[0]==tier]
    assert len(sub)==50
    for k,v in vals.items():
        assert v==statistics.fmean(float(r[k]) for r in sub)
    print(tier,vals)
