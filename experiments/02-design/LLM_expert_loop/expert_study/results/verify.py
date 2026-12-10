"""对最后导出的表做独立交叉核查，失败立即报错。只读，不运行候选算法。"""
import csv, hashlib, json, math, re
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean
out=Path(__file__).resolve().parent
base=out.parents[1]
tree=base/'analysis/human_branch_tree'
def rows(path):
    with path.open() as f:return list(csv.DictReader(f))
def table(name):return rows(out/(name+'.csv'))
def codes_key(codes):
    return hashlib.sha256(json.dumps(codes,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
@lru_cache(maxsize=512)
def read(path):return (base/path).read_text()
def checkclose(x,y):assert math.isclose(float(x),float(y),rel_tol=1e-11,abs_tol=1e-7),(x,y)
def method(w,a):return 'human' if a=='H' else ('astra' if a=='A' else 'hint')+f'_g{int(w):03}'
ev=table('mutation_evidence');tags=table('tag_register');gen=table('generation_calls')
assert len({r['row_key'] for r in ev})==len(ev)==1470
assert len({r['child_key'] for r in ev})==1470
by_key={r['row_key']:r for r in ev}
sets={(str(w),a) for w in (5,11,15) for a in 'HAI'}
assert {(r['window'],r['arm']) for r in ev}==sets
bline=table('baseline')
for w,n in [('5',10),('11',12),('15',10)]:
    groups=[{(b['target'],b['presolve'],b['dispatch'],b['code_key'],b['mean_cost']) for b in bline if b['window']==w and b['arm']==a} for a in 'HAI']
    assert groups[0]==groups[1]==groups[2] and len(groups[0])==n
lookup={(t['window'],t['arm'],t['exposure'],t['tag'],int(t['target'])):t for t in tags}
assert len(lookup)==len(tags)==58
obs=defaultdict(set)
for r in rows(tree/'tests.csv'):
    obs[r['code_key']].add((r['instance'],r['seed'],float(r['cost'])))
panel={(f'basic_{n:03}',str(seed)) for n in range(81,86) for seed in [111,222]}
counts=Counter();tested=Counter()
for r in ev:
    p=base/r['source'];par=base/r['parent_source']
    parent_codes={s:read(par/(s+'.py')) for s in ('presolve','dispatch')}
    cc={s:read(p/(s+'.py')) if p.is_dir() else parent_codes[s] if s=='presolve' else read(p) for s in ('presolve','dispatch')}
    assert codes_key(parent_codes)==r['parent_key'] and codes_key(cc)==r['child_key'],r['row_key']
    if r['paired']=='10':
        pair=[]
        for who in ('parent','child'):
            o=obs[r[who+'_key']]
            assert len(o)==10 and {(i,s) for i,s,c in o}==panel
            vals=[v for i,s,v in sorted(o)]
            checkclose(mean(vals),r[who+'_test']);pair.append(vals)
        diffs=[x-y for x,y in zip(*pair)]
        for x,y in zip(diffs,json.loads(r['pair_deltas'])):checkclose(x,y)
        checkclose(mean(diffs),r['test_delta']);checkclose(100*mean(diffs)/mean(pair[0]),r['test_pct'])
        assert sum(x>1e-8 for x in diffs)==int(r['improved'])
    else:assert not r['test_delta'] and r['pair_deltas']=='[]'
    if r['train_delta']:checkclose(float(r['parent_train'])-float(r['child_train']),r['train_delta'])
    for tag,n in json.loads(r['targets']).items():
        ex='18' if r['arm']=='H' and r['generation']=='19' else r['window']
        k=r['window'],r['arm'],ex,tag,n
        assert any(lookup[k]['instruction'].strip() in read(p) for p in r['prompt_paths'].split('|')),r['row_key']
        counts[k]+=1;tested[k]+=r['paired']=='10'
    if r.get('evidence_score') in ('1','2','3'):
        assert float(r['test_pct'])>=.01 and r['active_tags']
for k,t in lookup.items():
    assert counts[k]==int(t['attempt_children']) and tested[k]==int(t['paired'])
    assert sum(json.loads(t['scores']).values())==counts[k]+len([x for x in t['calls_without_child'].split('|') if x])
assert sum(r['paired']=='10' for r in ev if r['active_tags'] and r['generation']!='19')==88
assert sum(r['paired']=='10' for r in ev if r['active_tags'] and r['generation']=='19')==8
assert {int(r['child']) for r in ev if r['manual_closure']}=={679,691,699,717}
assert {int(t['target']) for t in tags if t['exposure']=='18' and t['tag']=='human_worst_cost_box_fee'}=={435,319,652,577,487,626,515}
assert {int(t['target']) for t in tags if t['exposure']=='18' and t['tag']=='human_simplify_runtime'}=={435,319,652,577,600,487,626,667,515}
cand=rows(tree/'candidates.csv')
for r in table('window_results'):
    pop=[t for t in cand if t['method']==method(r['window'],r['arm']) and t['generation']==r['generation']]
    eligible=[t for t in pop if t['mean_cost']]
    assert len(pop)==int(r['population']) and len(eligible)==int(r['tested_population'])
    checkclose(min(float(t['mean_cost']) for t in eligible),r['cost'])
    assert any(t['candidate_id']==r['winner'] and t['code_key']==r['code_key'] and float(t['mean_cost'])==float(r['cost']) for t in eligible)
    for k in filter(None,r['evidence'].split('|')):assert by_key[k]['child'] in r['lineage'].split('|')
d=table('directions');ov=table('overlap')
assert len(ov)==36
for o in ov:
    groups={}
    for a in 'HAI':
        group={z[o['level']] for z in d if z['window']==o['window'] and z['arm']==a and by_key[z['row_key']]['generation']!='19' and int(z.get('evidence_ceiling') or 0)>=int(o['min_score']) and float(by_key[z['row_key']]['test_pct'] or 0)>=float(o['threshold_pct'])}
        assert group==set(filter(None,o[a].split('|')))
        groups[a]=group
    for a,b in ('HA','HI','AI'):
        union=groups[a]|groups[b];inter=groups[a]&groups[b]
        assert len(union)==int(o[a+b+'_union']) and len(inter)==int(o[a+b+'_intersection'])
        if union:checkclose(len(inter)/len(union),o[a+b+'_J'])
        else:assert o[a+b+'_J']=='NA'
for filename in ('report.md','codebook.md'):
    for target in re.findall(r'\]\(([^)]+)\)',(out/filename).read_text()):
        assert (out/target).exists(),target
print('通过：三处共同起点、九条路径、逐行双阶段源码及指令、完整配对、58个目标暴露、g019边界、全部赢家与36组交集。')
