"""从封存文件重建研究窗；只写本脚本所在目录。Python 标准库。"""
import csv, hashlib, json, math, re
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean
OUT=Path(__file__).resolve().parent
BASE=OUT.parents[1]
TREE=BASE/'analysis/human_branch_tree'
H=next((BASE/'sessions').glob('*human-simplify'))
sources=set()
def read(p):
    sources.add(str(p.relative_to(BASE)))
    return p.read_text()
def J(p):return json.loads(read(p))
def table(p):return list(csv.DictReader(read(p).splitlines()))
def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def sha(x):return hashlib.sha256(x.encode()).hexdigest()
def packed(x):return json.dumps(x,ensure_ascii=False,sort_keys=True)
def rel(p):return str(p.relative_to(BASE))
def cat(x):return '|'.join(map(str,x))
def good(x):return isinstance(x,(int,float)) and math.isfinite(x)
panel={(f'basic_{i:03}',str(s)) for i in range(81,86) for s in (111,222)}
tests=defaultdict(dict)
for t in table(TREE/'tests.csv'):
    key=t['code_key'];pair=t['instance'],t['seed'];v=float(t['cost'])
    assert tests[key].get(pair,v)==v
    tests[key][pair]=v
def avg(k):return mean(tests[k].values()) if tests[k].keys()==panel else None
cand=table(TREE/'candidates.csv');curves=table(TREE/'generation_best_cost.csv')
members={(x['method'],x['generation']):x['candidate_ids'] for x in J(TREE/'population_membership.json')}
reg=[];rows=[];wins=[];settings=[];baseline=[];calls=[];active_traits=[]
stages=('presolve','dispatch')
for w,end in [(5,11),(11,15),(15,19)]:
 for arm,method in [('H','human'),('A',f'astra_g{w:03}'),('I',f'hint_g{w:03}')]:
    name=f'human-{"hint-" if arm=="I" else ""}astra-high-001-g{w:03}'
    run=H if arm=='H' else BASE/'runs'/name
    rd=BASE/'sessions'/name/'rounds'/f'g{w:05}'
    inds={};codes={};keys={}; costs={}
    for p in (run/'individuals').glob('*/result.json'):
        x=J(p);n=x['id'];inds[n]=x;r=x['result'] or {}
        codes[n]={s:x.get(s+'_code') or r.get(s+'_code') or '' for s in stages}
        keys[n]=sha(packed(codes[n]));costs[n]=r.get('cost_real')
    def ip(n):return run/'individuals'/f'{n:05}'
    def path(n):
        seq=[n]
        while inds[n].get('parent_ids'):
            pp=inds[n]['parent_ids'];assert len(pp)==1
            n=pp[0];assert n not in seq;seq.append(n)
        return seq
    def tagrows(g,tag,ids,source,version):
        for n in ids:
            reg.append(dict(window=w,arm=arm,exposure=g,tag=tag['id'],version=version,target=n,scope=tag['scope'],instruction=tag['instruction'],source=rel(source)))
    current=members[method,w]
    for n in current:
        ref=next(r for r in cand if r['method']=='human' and int(r['generation'])==w and int(r['candidate_id'])==n)
        assert keys[n]==ref['code_key'] and abs(avg(keys[n])-float(ref['mean_cost']))<1e-7
        baseline.append(dict(window=w,arm=arm,target=n,**{s:sha(codes[n][s]) for s in stages},code_key=keys[n],mean_cost=avg(keys[n])))
    assert set(current)==set(members['human',w])
    if arm=='H':
        for g in ([w,18] if w==15 else [w]):
            for n in members[method,g]:
                p=ip(n)/'human_tags.json'
                if not p.exists():continue
                for t in J(p)['tags']:
                    if (g,t['id']) in [(5,'human_alg2_shadow_cap_decode_scale'),(11,'human_guided_268_rate_horizon_decode'),(15,'human_simplify_runtime'),(18,'human_worst_cost_box_fee')] or (g==18 and ('simplify round 2' in t.get('source','') or any(e['event']=='refreshed' and 'simplify round 2' in e.get('by','') for e in t.get('history',[])))):
                        tagrows(g,t,[n],p,'刷新' if g==18 and t['id']=='human_simplify_runtime' else '新发')
    else:
        fb=J(rd/'feedback.json');rec=J(rd/'receipt.json');assert rec['committed'] and sha(read(rd/'feedback.json'))==rec['feedback_sha256']
        events=[json.loads(l) for l in read(run/'events.jsonl').splitlines()]
        ev=next(e['payload'] for e in events if e['type']=='human_review' and e['payload']['generation']==w)
        for t in fb['tags']:
            for n in t['candidate_ids']:
                assert any(s['id']==t['id'] and s['instruction']==t['instruction'] for s in ev['tag_updates'][str(n)])
            tagrows(w,t,t['candidate_ids'],rd/'feedback.json','新发')
        for action in fb.get('tag_actions',[]):
            t=dict(action,id=action['tag_id'])
            for n in t['candidate_ids']:
                assert any(v['id']==t['id'] and v['instruction']==t['instruction'] for v in ev['tag_updates'][str(n)])
            tagrows(w,t,t['candidate_ids'],rd/'feedback.json','修改继承指令')
        for n,ts in ev['tag_updates'].items():
            for t in ts:
                active_traits.append(dict(window=w,arm=arm,target=n,tag=t['id'],status=t['status'],source=t['source'],instruction=t['instruction']))
        fork=J(run/'review_fork.json')
        for e in events:
            v=e['payload']
            if e['type']=='expert_mutation_schedule' and w<v['iteration']<=end or e['type']=='scheduled_phase_applied' and v['generation']==w:
                settings.append(dict(window=w,arm=arm,event=e['type'],details=packed(v)))
    local=[r for r in reg if (r['window'],r['arm'])==(w,arm)]
    verdict={}; recs={}
    for g in range(w,end+1):
        p=run/f'consistency/gen_{g:03}.json'
        if not p.exists():continue
        ck=J(p);settings.append(dict(window=w,arm=arm,event=f'checker:g{g}',details=packed([ck['checker_model'],len(ck['records']),sum(not r['parse_ok'] for r in ck['records'])])))
        for r in ck['records']:
            n=r['individual_id'];recs[g,n]=r
            for t in r.get('human_tag_verdicts',[]):
                verdict[g,n,t['tag_id']]=t
    archive={};byhash=defaultdict(list)
    for p in (run/'llm_raw').glob('*/meta.json'):
        m=J(p);g=m.get('iteration',-1)
        if not w<g<=end:continue
        c=m['call_id'];phase=m['phase']
        if not ('mutate' in phase or 'adapt' in phase):continue
        prompt=read(p.parent/'prompt.txt');tags=re.findall(r'^- ([\w-]+) \[(?:both|presolve|dispatch),[^\]]+\]:',prompt,re.M)
        extr=run/'extracted'/(p.parent.name+'_00.py')
        if extr.exists():byhash[g,phase.split('_')[0],sha(read(extr).strip())].append(c)
        archive[c]=dict(prompt=rel(p.parent/'prompt.txt'),generation=g,phase=phase,tags=tags,auto='CONSISTENCY-FIX REQUESTS (automated checker)' in prompt,children=[],expert=m.get('expert_directed',''),extracted=extr.exists())
    saved=[(n,x,False) for n,x in sorted(inds.items())]
    # Two historical resumes reused IDs. Restore the six earlier evaluations only
    # from the earlier prompt, extracted dispatch and contemporaneous eval log.
    recover={5:{387:307,388:308},15:{799:668,800:669,801:670,802:671}}.get(w,{}) if arm=='H' else {}
    log=read(run/'evolve.log')
    if arm=='H':
        batches=re.findall(r'=== v7 generation (\d+)/\d+ ===\n[^\n]*?batch: ([^\n]+)',log)
        for g,detail in batches:
            if w<int(g)<=end:settings.append(dict(window=w,arm=arm,event='historical_batch:g'+g,details=detail))
    for c,n in recover.items():
        a=archive[c];g=a['generation'];prompt=read(BASE/a['prompt']);pp=[j for j in members[method,g-1] if codes[j]['dispatch'].strip() in prompt and codes[j]['presolve'].strip() in prompt]
        assert len(pp)==1
        parent=pp[0];code_path=run/'extracted'/(Path(a['prompt']).parent.name+'_00.py')
        cost,usage=re.search(r'eval #'+str(n)+r' attempt=0 cost=([0-9,.]+) usage=(True|False)',log).groups()
        saved.append((n,dict(generation=g,parent_ids=pp,origin='dispatch_mutate:历史日志恢复',result=dict(cost_real=float(cost.replace(',','')),usage_passed=usage=='True')),code_path))
    for n,x,recovered in saved:
        g=x['generation']
        if not w<g<=end:continue
        parent=x['parent_ids'][0]; lineage=[n]+path(parent); pid=parent
        child_codes=dict(presolve=codes[parent]['presolve'],dispatch=read(recovered)) if recovered else codes[n]
        k,pk=sha(packed(child_codes)),keys[pid]
        cc={};tagids=set();auto=False
        for s in stages:
            ids=byhash[g,s,sha(child_codes[s].strip())]
            provenance=x.get('source_call_ids_by_code',{}).get(s,[])
            ids=[i for i in ids if i in provenance] if provenance and set(ids)&set(provenance) else ids
            if child_codes[s]==codes[pid][s] and not (s=='dispatch' or 'dispatch' not in x['origin']):ids=[]
            cc[s]=ids
            for c in ids:
                a=archive[c];a['children'].append(n);tagids.update(a['tags']);auto|=a['auto']
        labels=[];stopped=[];targetmap={}
        for t in local:
            id=t['tag'];target=t['target'];ex=t['exposure']
            if ex>=g or (arm=='H' and w==15 and g==19 and ex==15) or target not in lineage[1:]:continue
            if next((i for i in lineage[1:] if inds[i]['generation']<=ex),None)!=target:continue
            # A target that was already a descendant of another reviewed member gets its own exposure.
            if any(j in lineage[1:lineage.index(target)] for j in [u['target'] for u in local if u['tag']==id and u['exposure']==ex]):continue
            ancestors=lineage[1:lineage.index(target)+1]
            resolved=any(v.get('deactivate') for (cg,cn,ct),v in verdict.items() if ct==id and cn in ancestors and ex<cg<g and (cn==pid or cg<inds[lineage[lineage.index(cn)-1]]['generation']))
            if resolved:stopped.append(id)
            elif id in tagids:labels.append(id);targetmap[id]=target
        test,p_test=avg(k),avg(pk);dc=p_test-test if test is not None and p_test is not None else None
        tc,pc=x['result'].get('cost_real'),costs[pid];dt=pc-tc if good(pc) and good(tc) else None
        diffs=[tests[pk][q]-tests[k][q] for q in sorted(panel)] if dc is not None else []
        rr=x['result'] or {}; pr=inds[pid]['result'] or {}
        checks={str(cg):{tag:verdict[cg,n,tag] for tag in tagids if (cg,n,tag) in verdict} for cg in range(g,end+1) if (cg,n) in recs}
        for cg in range(g,end+1):
            if (cg,n) in recs and not recs[cg,n]['parse_ok']:checks[str(cg)]['error']=recs[cg,n].get('error') or 'parse failure'
        row=dict(row_key=f'{w:03}-{arm}-{g:03}-{n}',window=w,arm=arm,generation=g,child=n,parent=pid,lineage=cat(lineage),origin=x['origin'],parent_key=pk,child_key=k,changed=cat(s for s in stages if child_codes[s]!=codes[pid][s]),calls_P=cat(cc['presolve']),calls_D=cat(cc['dispatch']),prompt_tags=cat(sorted(tagids)),active_tags=cat(sorted(set(labels))),targets=packed(targetmap),already_resolved=cat(sorted(set(stopped))),auto_guidance=auto,survived=n in members.get((method,g),[]),checker=packed(checks),parent_train=pc,child_train=tc,train_delta=dt,train_pct=100*dt/pc if dt is not None else None,parent_test=p_test,child_test=test,test_delta=dc,test_pct=100*dc/p_test if dc is not None else None,paired=len(diffs),improved=sum(d>1e-8 for d in diffs) if diffs else None,pair_deltas=packed(diffs),target_test_delta=packed({t:avg(keys[i])-test for t,i in targetmap.items() if test is not None and avg(keys[i]) is not None}),usage=rr.get('usage_passed'),error=rr.get('error'),P_sec=rr.get('presolve_time_sec'),D_sec=rr.get('dispatch_time_sec'),parent_P_sec=pr.get('presolve_time_sec'),parent_D_sec=pr.get('dispatch_time_sec'),source=rel(ip(n)),parent_source=rel(ip(pid)),prompt_paths=cat(archive[c]['prompt'] for vals in cc.values() for c in vals))
        if recovered:row['source']=rel(recovered);row['archive_note']='历史ID复用；P取父体，D取提取文件；训练日志保留两位小数'
        row['target_train_delta']=packed({t:costs[i]-tc for t,i in targetmap.items() if good(tc) and good(costs[i])})
        row['source_run_metadata']=x.get('source_run') or x.get('review_metadata',{}).get('source_run','')
        row['source_id_metadata']=x.get('source_id') or x.get('review_metadata',{}).get('source_id','')
        row['archived_source_calls']=packed(x.get('source_call_ids_by_code',{}))
        row['manual_closure']=''
        if arm=='H' and g==19 and (ip(n)/'human_tags.json').exists():
            row['manual_closure']=cat(t['id'] for t in J(ip(n)/'human_tags.json')['tags'] if t.get('deactivated_by')=='human')
        rows.append(row)
    for c,a in sorted(archive.items()):
        g=a['generation'];prompt=read(BASE/a['prompt']);parent_ids=set()
        for r in rows:
            if (r['window'],r['arm'],r['generation'])==(w,arm,g) and c in [int(v) for v in (r['calls_P']+'|'+r['calls_D']).split('|') if v]:
                parent_ids.add(r['parent'])
        if not parent_ids:
            if 'adapt' in a['phase']:
                parent_ids={r['parent'] for r in rows if (r['window'],r['arm'],r['generation'])==(w,arm,g) and r['calls_P'] and codes[r['child']]['presolve'].strip() in prompt}
            else:
                parent_ids={i for i in members[method,g-1] if codes[i]['dispatch'].strip() in prompt and codes[i]['presolve'].strip() in prompt}
        a['parent_candidates']=cat(sorted(parent_ids))
        a['target_candidates']=packed({t['tag']:sorted({anc for i in parent_ids for anc in [next((j for j in path(i) if inds[j]['generation']<=t['exposure']),None)] if anc==t['target']}) for t in local if t['tag'] in a['tags'] and t['target'] in [next((j for j in path(i) if inds[j]['generation']<=t['exposure']),None) for i in parent_ids] and t['exposure']<g and not (arm=='H' and g==19 and t['exposure']==15)})
        rules=prompt.partition('# V7 Hard Rule List')[2]
        a['rules_hash']=sha(re.split(r'\n(?:HUMAN-ON-THE-LOOP SUGGESTIONS|CONSISTENCY-FIX REQUESTS|PRESOLVE CONTRACT|DISPATCH CONTRACT)',rules,maxsplit=1)[0].strip())
        a['call_outcome']='有子体' if a['children'] else '有提取代码但无可对齐子体' if a['extracted'] else '未提取可执行代码'
        calls.append(dict(window=w,arm=arm,call=c,**{**a,'tags':cat(a['tags']),'children':cat(sorted(set(a['children']))) }))
    best0=None
    for g in range(w,end+1):
        v=next(r for r in curves if r['method']==method and int(r['generation'])==g);i=int(v['best_candidate_id']);v1=float(v['best_mean_cost']);best0=best0 or v1
        eligible=[(avg(keys[z]),z) for z in members[method,g] if avg(keys[z]) is not None]
        assert abs(min(eligible)[0]-v1)<1e-7 and abs(avg(keys[i])-v1)<1e-7
        lin=path(i);wins.append(dict(window=w,arm=arm,generation=g,exposure='起点' if g==w else ('g018再次介入' if arm=='H' else '无新介入') if g==19 else '主比较',winner=i,cost=v1,baseline_delta=best0-v1,baseline_pct=100*(best0-v1)/best0,code_key=keys[i],lineage=cat(lin),evidence=cat(r['row_key'] for r in rows if r['window']==w and r['arm']==arm and r['child'] in lin and r['generation']==inds[r['child']]['generation']),population=len(members[method,g]),tested_population=len(eligible),tied_winners=cat(z for val,z in eligible if val==min(eligible)[0])))
write('exposure_snapshot.csv',active_traits);write('baseline.csv',baseline);write('mutation_evidence.csv',rows);write('generation_calls.csv',calls)
write('tag_register.csv',reg);write('window_results.csv',wins);write('settings.csv',settings)
(OUT/'source_files.txt').write_text('\n'.join(sorted(sources))+'\n')
